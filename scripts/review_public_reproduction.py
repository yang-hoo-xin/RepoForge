"""Read an evaluator-run public reproduction on the exact delivered candidate."""

from pathlib import Path

from scripts import dsh_run_request as bridge
from scripts.dsh_repository_review import _document, _require
from src.mod_agent.domain.csharp_repository_backend import (
    _snapshot,
    _test_build_outputs,
    expected_test_build_command,
    validate_candidate_report_v2,
)
from src.mod_agent.domain.public_reproduction import _collect_reports
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.task_agent_execution import _read
from src.mod_agent.task_agent_v2_state import _no_links


def evaluator_observation(*, root, dispatch, dispatch_ref, verdict_ref, profile, state, files):
    public = root / "public"
    path = public / "result.json"
    _no_links(path)
    if not path.exists():
        return None
    source, run = public / "s", public / "reproduction"
    result_ref = bridge._file_ref(path)
    value = _document(result_ref, path)
    selected = read_bound_json(dispatch["native_execution_ref"])
    check = state.load(selected["check_ref"])
    _require(
        check["candidate_ref"] == state.current_candidate_ref
        and check["candidate_source_id"] == dispatch["candidate_source_id"]
    )
    validate_candidate_report_v2(
        check["report"], context=_read(check["request_ref"], state.store_root), require_pass=True
    )
    keys = (
        "run_id",
        "candidate_ref",
        "candidate_source_id",
        "native_execution_ref",
        "execution_config_ref",
        "registration_ref",
        "judge_preflight_ref",
        "source_manifest_sha256",
    )
    data = profile.data
    registered = data["public_reproduction"]
    _require(
        value["schema"] == "repository-public-review-observation.v1"
        and all(value[k] == dispatch[k] for k in keys)
        and value["profile_ref"] == profile.reference
        and value["registration"] == registered
        and registered.get("kind") == "dotnet_console"
        and value["dispatch_ref"] == dispatch_ref
        and value["independent_result_ref"] == verdict_ref
        and type(value["model_calls"]) is int
        and value["model_calls"] == 0
        and value["sdk_scope"] == "external_public_reproduction"
    )
    backend = Path(selected["worker_binding"]["factory_ref"]["path"])
    _require(bridge._file_ref(backend) == selected["worker_binding"]["factory_ref"])
    _require(
        value["runner_identity"]
        == {
            "kind": "registered_dotnet_console",
            "profile_ref": profile.reference,
            "repository_backend": selected["expected_verification_identity"],
            "reproduction_owner_sha256": bridge._file_ref(
                backend.with_name("public_reproduction.py")
            )["sha256"],
            "process_owner_sha256": bridge._file_ref(
                backend.parents[2] / "service_layer" / "execute.py"
            )["sha256"],
        }
    )
    proof = _document(value["source_ref"], public / "source.json")
    _no_links(source)
    actual = {row["path"]: row["sha256"] for row in _snapshot(source)}
    _require(
        actual == files
        and proof["dispatch_ref"] == dispatch_ref
        and proof["candidate_source_id"] == dispatch["candidate_source_id"]
        and canonical_hash(actual)
        == proof["source_snapshot_sha256"]
        == value["source_before_snapshot_sha256"]
        == value["source_after_snapshot_sha256"]
    )
    observation = value["observation"]
    _require(
        observation["status"] == "observed"
        and observation["command_started"] is True
        and observation["application_exit_code"] == 0
    )
    # 为什么要有它：公开运行使用无私有用例的候选副本，核对实际 SDK 指令、捕获程序集及每份注册报告才能归因给验收方。
    cache = profile.task_work_root(public)
    config = cache / "n.config"
    _no_links(config)
    _require(config.read_bytes() == (source / data["nuget_config_path"]).read_bytes())
    targets, capture = run / "output.targets", run / "outputs.txt"
    _no_links(targets)
    _no_links(capture)
    project = {**data, "test_project_path": registered["project_path"]}
    assemblies = [
        row["artifact_ref"]
        for row in _test_build_outputs(project, source, targets, capture)["outputs"]
        if Path(row["target_path"]).name == registered["assembly_name"] + ".dll"
    ]
    _require(assemblies == [observation["assembly_ref"]])
    assembly = Path(assemblies[0]["path"])
    _no_links(assembly)
    executable, output = data["dotnet_ref"]["path"], run / "artifacts"
    props = [f"-p:{k}={v}" for k, v in sorted(data.get("build_properties", {}).items())]
    commands = {
        "restore": [
            executable,
            "restore",
            str(source / registered["project_path"]),
            "--configfile",
            str(config),
            "--packages",
            str(cache / "p"),
            *props,
            "-m:1",
        ],
        "build": list(expected_test_build_command(project, source, targets, capture)),
        "operation": [
            executable,
            str(assembly),
            *[str(output) if a == "{artifacts_dir}" else a for a in registered["arguments"]],
        ],
    }
    for name, argv in commands.items():
        process = _document(observation["process_refs"][name], run / name / "process.json")
        _require(
            process["status"] == "exited"
            and process["started"] is True
            and process["exit_code"] == 0
            and process["argv"] == argv
            and Path(process["cwd"]) == source
        )
    _no_links(output)
    reports = _collect_reports(output, registered)
    _require(reports == observation["reports"])
    count = len(reports)
    return {
        "status": "observed",
        "origin": "acceptance_public_reproduction",
        "run_id": dispatch["run_id"],
        "source_revision_ref": dispatch["candidate_ref"],
        "operation": registered["operation"],
        "command_started": True,
        "registered_report_checks_passed": count == len(registered["reports"])
        and all(row["format_matches"] and row["measurement_present"] for row in reports),
        "result": f"Generated {count} report{'s' if count != 1 else ''}.",
        "reports": reports,
        "receipt_ref": result_ref,
    }
