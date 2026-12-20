"""Verify that a portable pilot starts at the existing repository admission boundary."""

import json
import os
from pathlib import Path

import pytest

from scripts import dsh_run_request as bridge
from src.mod_agent.domain import csharp_repository_backend as repository
from tests.unit.test_csharp_repository_backend import _profile
from tests.unit.test_csharp_repository_product_entry import repository_workspace as repository_workspace


def _arguments(source, sdk, output):
    return ["--repo", str(source), "--dotnet", str(sdk), "--project", "Library/Library.csproj",
            "--test-project", "tests/Tests.csproj", "--nuget-config", "nuget.config",
            "--edit", "Library/Arithmetic.cs", "--artifact", "Library/bin/Release/net7.0/Library.dll",
            "--output", str(output)]


def test_prepared_repository_has_a_narrow_scope_at_the_original_task_entry(repository_workspace):
    from scripts.prepare_repository_pilot import main

    profile, source = _profile(repository_workspace, target_framework="net7.0")
    output = repository_workspace / "pilot"
    assert main([*_arguments(source, profile.data["dotnet_ref"]["path"], output), "--allow-build"]) == 0
    execution = output / "execution.json"
    _, parsed = bridge.validate_product_profile(execution_config=str(execution), description="explain", allow_goal_selection=True)
    assert Path(parsed.target_project) == source
    assert parsed.local_ollama and parsed.defer_approval and not parsed.allow_source_disclosure
    actual = repository.CSharpRepositoryProfile.load(parsed.repository_profile).data
    assert actual["dotnet_ref"] == profile.data["dotnet_ref"]
    assert actual["allowed_edit_paths"] == ["Library/Arithmetic.cs"]
    assert actual["test_report"] == {"path": "checks.trx", "format": "trx"}
    assert actual["nuget_config_path"] == "nuget.config"

    opened = bridge.OpenTaskRun(bridge._file_ref(execution), "Repair the arithmetic method.").bind()
    route = opened.business_argv
    assert route[-1] == "Repair the arithmetic method."
    assert json.loads(route[route.index("--task-agent-edit-paths") + 1]) == ["Library/Arithmetic.cs"]
    assert "--allow-build" in route and "--defer-approval" in route
    assert not any(key.startswith("--api-key") for key in route)


def test_public_test_and_observation_budget_survive_normal_pilot_generation(repository_workspace):
    from scripts.prepare_repository_pilot import main

    profile, source = _profile(repository_workspace, target_framework="net7.0")
    output = repository_workspace / "registered"
    assert main([*_arguments(source, profile.data["dotnet_ref"]["path"], output),
                 "--allow-build", "--reproduction-test", "Tests.Public.UserSymptom",
                 "--reproduction-name", "Observe public behavior", "--observation-bytes", "131072"]) == 0
    registered = repository.CSharpRepositoryProfile.load(output/"repository-profile.json").data
    assert registered["public_reproduction"]["test"] == "Tests.Public.UserSymptom"
    assert registered["test_command"][-2:] == ["--filter", "FullyQualifiedName=Tests.Public.UserSymptom"]
    assert json.loads((output/"worker.json").read_bytes())["policy"]["max_observation_bytes"] == 131072


def test_pilot_preserves_a_read_only_explanation_profile(repository_workspace):
    from scripts.prepare_repository_pilot import main

    profile, source = _profile(repository_workspace, target_framework="net7.0")
    output = repository_workspace / "pilot"
    assert main(_arguments(source, profile.data["dotnet_ref"]["path"], output)) == 0
    execution = str(output / "execution.json")
    question = "Explain what the arithmetic method returns."
    selected = bridge.prepare_new_task(execution_config=execution, description=question, delivery_goal="explain")
    assert "--allow-build" not in bridge.build_product_argv(execution_config=selected, description=question)

    request = "Repair the arithmetic method."
    with pytest.raises(ValueError, match="--allow-build"):
        bridge.prepare_new_task(execution_config=execution, description=request, delivery_goal="repair")


@pytest.mark.parametrize("reference", ["../../External.csproj", "$(OutsideProject)"])
def test_pilot_rejects_unverifiable_project_references_before_writing_config(repository_workspace, capsys, reference):
    from scripts.prepare_repository_pilot import main

    profile, source = _profile(repository_workspace, target_framework="net7.0")
    project = source / "tests/Tests.csproj"
    project.write_text(project.read_text(encoding="utf-8").replace("../Library/Library.csproj", reference),
                       encoding="utf-8")
    output = repository_workspace / "pilot"
    assert main(_arguments(source, profile.data["dotnet_ref"]["path"], output)) == 2
    assert reference in capsys.readouterr().err and not output.exists()


@pytest.mark.skipif(os.environ.get("REPOFORGE_REAL_CSHARP_BACKEND_TEST") != "1",
                    reason="Opt-in package-free isolated SDK check, with no model.")
def test_generated_pilot_can_run_the_native_isolated_sdk_check(repository_workspace):
    from scripts.prepare_repository_pilot import main

    profile, source = _profile(repository_workspace, real=True, target_framework="net7.0")
    path = source / "Library/Arithmetic.cs"
    original = path.read_bytes()
    (source / "Library/.editorconfig").write_text("root = true\n[*.cs]\ndotnet_diagnostic.CA1822.severity = warning\n", encoding="utf-8")
    (source / "Library/StyleExample.cs").write_text("public class StyleExample { public int GetNumber() => 1; }", encoding="utf-8")
    output = repository_workspace / "pilot"
    assert main([*_arguments(source, profile.data["dotnet_ref"]["path"], output), "--allow-build",
                 "--static-analysis", "--report-format", "json_assertions"]) == 0
    config = output / "execution.json"
    bound = bridge.OpenTaskRun(bridge._file_ref(config), "Repair the arithmetic method.").bind()
    _, options = bridge._configuration_arguments(bound.execution_config_ref["path"])
    compiled = repository.CSharpRepositoryProfile.load(options["--repository-profile"])
    workspace = output / "runs" / "sdk-check"
    isolated = workspace / "isolated"
    repository._copy_repository_source(source, isolated)
    backend = repository.CSharpRepositoryBackend(profile_ref=compiled.reference, source_root=isolated,
        workspace_root=workspace, output_root=workspace / "build-records")
    (isolated / "Library/Arithmetic.cs").write_bytes(original.replace(b"=> value;", b"=> value * 2;"))

    result = backend.run_build_test(isolated, "generated-pilot", "local_developer_verification")

    assert result["status"] == "passed", {
        "status": result["status"], "observations": result["observations"],
        "build_stdout": Path(result["build_result"].stdout_path).read_text(encoding="utf-8"),
        "build_stderr": Path(result["build_result"].stderr_path).read_text(encoding="utf-8"),
    }
    assert result["checks"][0]["actual"] == 6
    assert "CA1822" in Path(result["build_result"].stdout_path).read_text(encoding="utf-8")
    assert path.read_bytes() == original
