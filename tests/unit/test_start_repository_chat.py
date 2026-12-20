"""Verify launch policy and persistent home setup without running a provider."""
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from scripts import dsh_run_request
from scripts import start_repository_chat as launcher
from tests.unit import test_dsh_run_request as run_request_tests
from tests.unit.test_dsh_run_request import execution_config as execution_config


@pytest.fixture
def starter(tmp_path, execution_config):
    run_request_tests._repository_config(execution_config)

    def options(argv):
        argv[argv.index("--ollama-model") + 1] = "repo-chat-model:test"
        return [*argv, "--technical-executor", "task_agent", "--task-agent-protocol", "v2"]

    run_request_tests._arguments(execution_config, options)
    package = tmp_path / "dsh"
    (package / "lib").mkdir(parents=True)
    (package / "package.json").write_text(json.dumps({"name": "@deepseek-ai/dsh", "version": "0.1.2-rc.1"}), encoding="utf-8")
    (package / "lib" / "bin.js").write_text("", encoding="utf-8")
    node = tmp_path / "node"
    node.touch()
    return {"execution_config": execution_config, "dsh_package": package, "home": tmp_path / "repository-home",
            "node": node, "no_open": True, "port": 4101}


@pytest.fixture
def launched(monkeypatch):
    operations = []

    def run(arguments, **kwargs):
        if arguments[-1] == "--version":
            return CompletedProcess(arguments, 0, stdout="v24.21.0\n")
        operations.append((arguments, kwargs))
        return CompletedProcess(arguments, 0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    return operations


def test_launch_uses_configured_workspace_model_and_only_loopback(starter, launched, monkeypatch):
    monkeypatch.setenv("DSH_HOME", "existing unrelated home")
    assert launcher.start(**starter) == 0
    [(argv, kwargs)] = launched
    assert argv[-5:] == ["--host", "127.0.0.1", "--port", "4101", "--no-open"]
    target = dsh_run_request._configuration_arguments(str(starter["execution_config"]))[1]["--target-project"]
    assert kwargs["cwd"] == Path(target).resolve()
    assert kwargs["env"]["DSH_HOME"] == str(starter["home"])
    assert kwargs["env"]["DSH_TELEMETRY_MODE"] == "OFF"

    patch = json.loads(Path(argv[argv.index("--patch") + 1]).read_text(encoding="utf-8"))
    assert next(row for row in patch if row.get("id") == "agent-default-model")["config"] == {
        "provider": "repoforge-backend", "model": "repo-chat-model:test"}
    plugins = next(row["insert"] for row in patch if "insert" in row)
    plugin = next(row for row in plugins if row["id"] == "repoforge-agent")["config"]
    assert plugin["executionConfigPath"] == str(starter["execution_config"])
    assert plugin["repositoryOnly"] is True and plugin["ordinaryMessages"] is True
    assert "featureId" not in plugin and "artifactStoreRoot" not in plugin
    preset = starter["home"] / ".agent-presets" / "repository-chat" / "preset.yml"
    assert preset.read_text(encoding="utf-8").startswith("name: RepoForge Agent\n")


def test_background_chat_uses_the_same_native_jsonl_root_with_external_event_compatibility(starter, launched):
    assert launcher.start(**starter,background_service_url="http://127.0.0.1:8080",background_profile="fixture") == 0
    patch = json.loads((starter["home"]/"repoforge.patch.json").read_bytes())
    assert any(e.get("id") == "session-persistence-jsonl" and e["disabled"] for e in patch)
    plugin, = [e for group in patch for e in group.get("insert", []) if e["id"] == "repoforge-session-persistence"]
    assert Path(plugin["config"]["root"]) == starter["home"]/"sessions"


def test_restart_preserves_native_session_files_and_bound_home(starter, launched):
    assert launcher.start(**starter) == 0
    session = starter["home"] / "sessions" / "native-session.jsonl.zstd"
    session.parent.mkdir()
    session.write_bytes(b"native session fixture")
    preset = starter["home"] / ".agent-presets" / launcher.PRESET / "preset.yml"
    preset.write_bytes(preset.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert launcher.start(**{**starter, "no_open": False}) == 0
    assert session.read_bytes() == b"native session fixture"
    assert launched[0][1]["env"]["DSH_HOME"] == launched[1][1]["env"]["DSH_HOME"]
    assert "--no-open" not in launched[1][0]

    other = starter["execution_config"].with_name("other-execution.json")
    other.write_bytes(starter["execution_config"].read_bytes())
    with pytest.raises(ValueError, match="bound to a different execution configuration"):
        launcher.start(**{**starter, "execution_config": other})
    assert len(launched) == 2
    preset.write_bytes(preset.read_bytes() + b"changed: true\n")
    with pytest.raises(ValueError, match="preset.*changed"):
        launcher.start(**starter)


def test_launcher_does_not_claim_an_unidentified_existing_home(starter, launched):
    home = starter["home"]
    home.mkdir()
    existing = home / "original-settings"
    existing.write_bytes(b"user managed")
    with pytest.raises(ValueError, match="Choose an empty directory"):
        launcher.start(**starter)
    assert not launched and existing.read_bytes() == b"user managed"
    assert list(home.iterdir()) == [existing]


@pytest.mark.parametrize("managed", ["repoforge.patch.json", ".agent-presets/repository-chat/preset.yml"])
def test_restart_checks_resolved_managed_paths_before_start(starter, launched, monkeypatch, managed):
    assert launcher.start(**starter) == 0
    entry = starter["home"] / managed
    real_resolve = Path.resolve
    def resolve(path, *args, **kwargs):
        if path == entry:
            return starter["home"].parent / "other-home" / path.name
        return real_resolve(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", resolve)
    with pytest.raises(ValueError, match="outside this DSH home"):
        launcher.start(**starter)
    assert len(launched) == 1


def test_same_home_rejects_another_live_host_and_allows_a_later_restart(starter, launched, monkeypatch):
    start_host = launcher.subprocess.run
    attempted = False

    def overlapping_launch(arguments, **kwargs):
        nonlocal attempted
        if arguments[-1] != "--version" and not attempted:
            attempted = True
            with pytest.raises(ValueError, match="already in use by a RepoForge host"):
                launcher.start(**{**starter, "port": starter["port"] + 1})
        return start_host(arguments, **kwargs)

    monkeypatch.setattr(launcher.subprocess, "run", overlapping_launch)
    assert launcher.start(**starter) == 0
    assert launcher.start(**starter) == 0
    assert len(launched) == 2
