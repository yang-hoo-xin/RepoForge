"""Import a checked parent candidate without changing the original checkout or budget."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryProfile
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.task_agent_v2_state import TaskAgentV2State, _no_links


def _require(condition):
    if not condition:
        raise ValueError("REPOSITORY_REVISION_BINDING_CHANGED")


def _original(state, reference):
    new_run = state.store_root.parent
    reference_path = new_run.parent / ".dsh-inputs" / new_run.name / "revision.json"
    _require(Path(reference["path"]) == reference_path)
    _no_links(reference_path)
    data = read_bound_json(reference)
    _require(
        data["schema"] == "repository-requested-revision.v1"
        and data["new_run_id"] == new_run.name
        and data["new_request_id"] == state.contract["task_id"]
        and data["profile_ref"] == state.contract["execution_profile_ref"]
        and data["new_intent_sha256"]
        == sha256(state.contract["task_requirements"]["original_request"].encode()).hexdigest()
    )
    parent = new_run.parent / data["parent_run_id"]
    _require(
        parent.parent == new_run.parent
        and parent != new_run
        and Path(data["parent_native_result_ref"]["path"]) == parent / "run_result.json"
        and Path(data["parent_native_execution_ref"]["path"]).is_relative_to(parent / "a")
    )
    native = read_bound_json(data["parent_native_execution_ref"])
    result = read_bound_json(data["parent_native_result_ref"])["task_agent_outcome"]
    _require(
        result["execution_ref"] == data["parent_native_execution_ref"]
        and native["run_id"] == data["parent_run_id"]
        and result["candidate_ref"] == native["candidate_ref"] == data["parent_candidate_ref"]
        and result["task_contract_ref"]
        == native["task_contract_ref"]
        == data["parent_contract_ref"]
        and native["status"] == "blocked"
        and native["check_ref"] == data["public_check_ref"]
    )
    previous = TaskAgentV2State(parent / "a", data["parent_contract_ref"])
    candidate = previous.validate_candidate(data["parent_candidate_ref"])
    _require(
        candidate["candidate_source_id"] == data["parent_candidate_source_id"]
        and candidate["baseline_manifest_ref"] == data["parent_baseline_ref"]
        and previous.contract["execution_profile_ref"] == state.contract["execution_profile_ref"]
        and previous.contract["allowed_edit_paths"] == state.contract["allowed_edit_paths"]
    )
    before = state.load(state.contract["baseline_manifest_ref"])
    _require(previous.load(data["parent_baseline_ref"])["files"] == before["files"])
    return data, previous


def import_revision(state, reference):
    data, previous = _original(state, reference)
    base = state.load(state.contract["baseline_manifest_ref"])
    original = CSharpRepositoryProfile(data["profile_ref"]).bind_initial_source(base["source_root"])
    _require(canonical_hash(original) == data["source_manifest_sha256"])
    source = data["parent_candidate_ref"]
    chain = []
    while source != data["parent_baseline_ref"]:
        document = previous.validate_candidate(source)
        chain.append(document)
        source = document["parent_revision_ref"]
    # 为什么要有它：按原件重建候选，原始仓库仍是比较基线，导入操作不归在新模型名下。
    for index, document in enumerate(reversed(chain)):
        parent = state.current_revision_ref
        edits = []
        for change in document["changes"]:
            path, before = change["path"], change["before_text"]
            prior_view = previous.load(change["source_view_ref"])
            offset = prior_view["text"].index(before)
            view = state.read_source(parent, path, offset_chars=offset, limit_chars=len(before))
            edits.append(
                {
                    "path": path,
                    "source_view_ref": view["source_view_ref"],
                    "before_text": before,
                    "after_text": change["after_text"],
                }
            )
        state.submit(
            parent,
            edits,
            operation_id=f"import-parent-{index}",
            model_origin={"origin": "reviewed_parent_import", "revision_ref": reference},
        )
    validate_imported_revision(state, reference, state.current_candidate_ref)
    return state.current_candidate_ref


def validate_imported_revision(state, reference, selected):
    data, previous = _original(state, reference)
    candidate = state.validate_candidate(selected)
    _require(
        candidate["model_origin"] == {"origin": "reviewed_parent_import", "revision_ref": reference}
        and state.materialize(selected) == previous.materialize(data["parent_candidate_ref"])
    )
    return data, previous


def imported_submission(state, selected):
    """Identify the original model submission for a candidate imported by the host."""
    from src.mod_agent.task_agent_execution import _admitted_response, _read
    from src.mod_agent.task_agent_v2_tools import validate_origin_request

    seen = set()
    while (
        state.validate_candidate(selected)["model_origin"].get("origin") == "reviewed_parent_import"
    ):
        _require(state.contract_ref not in seen)
        seen.add(state.contract_ref)
        data, state = validate_imported_revision(state, state.contract["revision_ref"], selected)
        selected = data["parent_candidate_ref"]
    _require(bool(seen))
    native = read_bound_json(data["parent_native_execution_ref"])
    document = state.validate_candidate(selected)
    origin = document["model_origin"]
    rows = [
        row
        for row in native["completed_tool_records"]
        if row["name"] == "candidate_submit"
        and all(row.get(key) == origin[key] for key in ("call_id", "response_ref", "arguments_ref"))
    ]
    _require(len(rows) == 1)
    row = rows[0]

    def read(ref):
        return _read(ref, state.store_root)

    args, response, output = (
        read(row[key]) for key in ("arguments_ref", "response_ref", "result_ref")
    )
    _admitted_response(response, native["model_profile"])
    validate_origin_request(
        row, native["provider_turns"], reader=read, tool_surface=state.contract.get("tool_surface")
    )
    call = read(native["loop_result_ref"])["call_records"][row["call_id"]]
    _require(
        call["status"] == "completed"
        and call["name"] == "candidate_submit"
        and call["arguments_sha256"] == canonical_hash(args)
        and call["result"]["output"] == output
        and output["execution"] == "executed"
        and output["value"]["candidate_ref"] == selected
        and output["value"]["candidate_source_id"] == document["candidate_source_id"]
        and [item for item in response["tool_calls"] if item["call_id"] == row["call_id"]]
        == [{"name": "candidate_submit", "call_id": row["call_id"], "arguments": args}]
    )
    return {
        "run_id": native["run_id"],
        "candidate_ref": selected,
        "candidate_source_id": document["candidate_source_id"],
        "call_id": row["call_id"],
        "response_ref": row["response_ref"],
        "tool_result_ref": row["result_ref"],
    }
