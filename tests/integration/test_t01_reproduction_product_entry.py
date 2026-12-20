"""Run public T01 reproduction over two revisions through the normal task entry."""

import hashlib
import json
import os
import re
from pathlib import Path

import httpx
import pytest

from scripts import dsh_run_request as task_entry
from src.mod_agent.domain.full_project_compilation import _ref
from src.mod_agent.model_qualification import read_bound_json
from src.mod_agent.task_agent_v2_state import load_v2_artifact

TARGET = "src/BenchmarkDotNet/Configs/ImmutableConfigBuilder.cs"
REQUEST = "Reproduce exporting a benchmark to both GitHub and Atlassian Markdown, fix the issue, and verify it."
MODEL = "qwen3:4b-instruct"
EXPECTED_FORMATS = [{"atlassian_markdown"}, {"github_markdown", "atlassian_markdown"}]


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _reference_edit(reference_patch, source_lines):
    patch = reference_patch.read_text(encoding="utf-8")
    assert patch.count("diff --git ") == 1 and f"+++ b/{TARGET}\n" in patch
    hunks = list(re.finditer(r"^@@ -(\d+),(\d+) \+\d+,\d+ @@[^\n]*\n(.*?)(?=^@@|\Z)", patch, re.M | re.S))
    assert hunks, "The evaluation fixture must contain the pinned exporter change."
    first = int(hunks[0][1]) - 1
    cursor = first
    replacement = []
    for hunk in hunks:
        start, size = int(hunk[1]) - 1, int(hunk[2])
        rows = hunk[3].splitlines()
        original = [line[1:] for line in rows if line.startswith((" ", "-"))]
        assert source_lines[start:start + size] == original
        replacement.extend(source_lines[cursor:start])
        replacement.extend(line[1:] for line in rows if line.startswith((" ", "+")))
        cursor = start + size
    return first, cursor, replacement


def _model_state(payload):
    return next(
        json.loads(row["content"])["current_task_state"]
        for row in reversed(payload["messages"])
        if row["role"] == "user" and '"current_task_state"' in row["content"]
    )


def _last_observation(payload):
    row = next(row for row in reversed(payload["messages"]) if row["role"] == "tool")
    output = json.loads(row["content"])
    return output.get("value", output)


@pytest.mark.integration
@pytest.mark.parametrize("surface", ["legacy", "intent-v2"])
def test_t01_two_reports_after_candidate(monkeypatch, surface):
    bundle = os.environ.get("REPOFORGE_T01_ACCEPTANCE_BUNDLE")
    if not bundle:
        pytest.skip("Select the SDK, isolated T01 source, profile, and reference fixture with REPOFORGE_T01_ACCEPTANCE_BUNDLE.")
    fixture = json.loads(Path(bundle).read_bytes())
    source = Path(fixture["source_root"]).resolve(strict=True)
    profile = Path(fixture["profile_path"]).resolve(strict=True)
    destination = Path(fixture["evidence_root"]).resolve() / surface
    destination.mkdir(parents=True, exist_ok=False)
    reference = Path(fixture["reference_patch"]).resolve(strict=True)
    source_bytes = (source / TARGET).read_bytes()
    source_lines = source_bytes.decode("utf-8").splitlines()
    start, end, replacement = _reference_edit(reference, source_lines)
    original = source_lines[start:end]
    line_ending = "\r\n" if b"\r\n" in source_bytes else "\n"
    candidate_lines = source_lines[:start] + replacement + source_lines[end:]
    candidate_bytes = line_ending.join(candidate_lines).encode() + line_ending.encode()
    candidate_sha256 = hashlib.sha256(candidate_bytes).hexdigest()
    assert candidate_sha256 == fixture["reference_target_sha256"]
    source_before = _ref(source / TARGET)
    assert source_before["sha256"] == fixture["baseline_target_sha256"]
    count = 0
    candidate = None
    revisions = []
    observations = []
    modern = surface == "intent-v2"

    def transport(_transport, request):
        nonlocal count, candidate
        if request.method == "GET":
            payload = {"version": "controlled-t01"} if request.url.path == "/api/version" else {"models": [
                {"name": MODEL, "model": MODEL, "digest": "1" * 64,
                 "details": {"context_length": 65536}, "capabilities": ["completion", "tools"]},
            ]}
            return httpx.Response(200, request=request, json=payload)
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content)
        count += 1
        _save(destination / f"request-{count}.json", payload)
        current = _model_state(payload)
        revision = current["current_revision_ref"]
        tools = {row["function"]["name"]: row["function"]["parameters"] for row in payload["tools"]}
        assert "repro" in tools["Run"]["properties"]["target"]["enum"]
        assert not {"revision", "version", "command", "arguments", "budget"} & tools["Run"]["properties"].keys()
        assert str(reference) not in json.dumps(payload)
        last = _last_observation(payload) if count > 1 else None

        if count in {1, 4}:
            if count == 4:
                candidate = revision
            revisions.append(revision)
            name, args = "Run", {"target": "repro"}
        elif count == 2:
            observations.append(last)
            name = "Read" if modern else "source_read"
            args = {"path": TARGET, "start_line": start + 1, "line_count": len(original)}
        elif count == 3:
            visible = [line.removeprefix(f"{number}:") for number, line in
                       enumerate(last["text"].splitlines(), start=start + 1)]
            assert visible == original
            # 为什么要有它：参考修复只提供给受控决策端。候选仍以实际读取和正常编辑工具形成。
            if modern:
                name, args = "Edit", {"path": TARGET, "start_line": start + 1, "end_line": end,
                                      "text": "\n".join(replacement) + "\n"}
            else:
                name, args = "candidate_submit", {"edits": [{"source_view_ref": last["source_view_ref"],
                    "line_range": {"start_line": start + 1, "line_count": len(original)},
                    "after_text": "\n".join(replacement) + "\n"}]}
        elif count == 5:
            observations.append(last)
            name, args = ("Check", {}) if modern else ("candidate_check", {"candidate_ref": revision})
        else:
            assert count == 6 and revision == candidate
            assert last["status"] == "passed", last
            name, args = ("RequestReview", {}) if modern else (
                "finish", {"candidate_ref": revision, "check_ref": last["check_ref"]},
            )
        assert name in tools
        response = {"model": MODEL, "done": True, "done_reason": "stop", "prompt_eval_count": 10,
            "eval_count": 20, "message": {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": name, "arguments": args}},
            ]}}
        _save(destination / f"response-{count}.json", response)
        return httpx.Response(200, request=request, json=response)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    worker = destination / "worker.json"
    _save(worker, {"schema_version": "patch_worker_configuration_v1", "enable_recovery_loop": False,
                   "behavior_evaluator": None, "tool_surface": surface,
                   "policy": {"model_call_budget_policy": "task_total_only", "max_total_model_turns": 6}})
    config = destination / "execution.json"
    _save(config, {"arguments": [
        "--target-project", str(source), "--repository-profile", str(profile),
        "--workspace-root", str(destination / "runs"),
        "--settings", str(Path("config/settings.yaml").resolve()),
        "--local-ollama", "--ollama-model", MODEL, "--ollama-context-window", "65536",
        "--model-call-budget-policy", "task_total_only", "--task-model-call-limit", "6",
        "--constraint-policy", "source_priority_v1", "--technical-executor", "task_agent",
        "--task-agent-protocol", "v2", "--source-retrieval", "rg_live", "--defer-approval",
        "--confirm-isolated-write", "--allow-build", "--patch-worker-config", str(worker),
    ]})
    result = task_entry.execute_task_run(task_entry.OpenTaskRun(_ref(config), REQUEST))
    assert isinstance(result, task_entry.TaskRunCompleted), result
    _save(destination / "entry-result.json", vars(result))
    assert result.status == "awaiting_delivery", result
    assert _ref(source / TARGET) == source_before
    assert count == 6 and len(set(revisions)) == 2

    manifest = read_bound_json(result.evidence_bundle_ref)
    terminal = read_bound_json(manifest["terminal_record"])
    execution = read_bound_json(terminal["task_agent_outcome"]["execution_ref"])
    reproduction_calls = [record for record in execution["completed_tool_records"] if record["name"] == "Run"]
    assert len(reproduction_calls) == 2
    for record in reproduction_calls:
        assert read_bound_json(record["arguments_ref"]) == {"target": "repro"}
    _save(destination / "reproduction-calls.json", reproduction_calls)
    _save(destination / "next-request-observations.json", observations)
    store = Path(terminal["task_agent_outcome"]["execution_ref"]["path"]).parents[1]
    proofs = []
    for observed, revision, formats, target_sha in zip(
        observations, revisions, EXPECTED_FORMATS, [source_before["sha256"], candidate_sha256], strict=True,
    ):
        assert observed["version_ref"] == revision
        assert observed["command_started"] is True
        assert observed["report_count"] == len(formats)
        assert {report["format"] for report in observed["reports"]} == formats
        assert all(report["format_matches"] and report["measurement_present"] for report in observed["reports"])
        receipt = load_v2_artifact(store, observed["result_ref"])
        evidence = receipt["observations"]
        assert evidence["source_revision_ref"] == revision and evidence["application_exit_code"] == 0
        logs = load_v2_artifact(store, evidence["logs_ref"])
        dispatch = load_v2_artifact(store, logs["dispatch_ref"])
        assert dispatch["request"]["source_revision_ref"] == revision
        assert _ref(Path(dispatch["source_root"]) / TARGET)["sha256"] == target_sha
        for report in evidence["reports"]:
            assert _ref(Path(report["artifact_ref"]["path"])) == report["artifact_ref"]
        proofs.append({"receipt_ref": observed["result_ref"], "dispatch_ref": logs["dispatch_ref"],
                       "source_target_sha256": target_sha, "execution": evidence})
    assert proofs[0]["dispatch_ref"] != proofs[1]["dispatch_ref"]
    _save(destination / "reproduction-proofs.json", proofs)
