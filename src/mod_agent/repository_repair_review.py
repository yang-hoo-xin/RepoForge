"""Expose the native repair candidate and its observed public checks for review."""
from pathlib import Path

from src.mod_agent.execution.patch_apply import _build_unified_diff
from src.mod_agent.maintainer_review import describe_candidate
from src.mod_agent.task_agent_execution import _read, _ref
from src.mod_agent.task_agent_v2_reproduction_evidence import repair_observations
from src.mod_agent.task_agent_v2_state import TaskAgentV2State


def candidate_diff(state, reference, candidate, baseline):
    root = Path(baseline["source_root"])
    before = {root / p: baseline["files"][p]["text"].encode("utf-8") for p in candidate["files"]}
    after = {root / p: text.encode("utf-8") for p, text in candidate["files"].items()}
    diff = _build_unified_diff(root=root, original_by_target=before, staged=after)
    document = {"baseline_ref": state.contract["baseline_manifest_ref"], "candidate_ref": reference, "unified_diff": diff}
    return diff, _ref(state.store_root / state.save("review-diff", document))


def create_repair_review(outcome, *, store_root, run_root):
    if not outcome.candidate_ref or not outcome.execution_ref or outcome.unknown_effects:
        return None
    store_root, run_root = Path(store_root), Path(run_root)

    def read(reference):
        return _read(reference, store_root)

    try:
        execution = read(outcome.execution_ref)
        if (Path(execution["workspace_root"]).resolve() != run_root.resolve()
                or execution["run_id"] != run_root.name
                or any(execution.get(key) != value for key, value in outcome.to_dict().items() if key != "execution_ref")):
            return None
        state = TaskAgentV2State(store_root, outcome.task_contract_ref)
        if state.current_candidate_ref != outcome.candidate_ref or state.contract.get("delivery_goal") == "explain":
            return None
        candidate = state.validate_candidate(outcome.candidate_ref)
        baseline = state.load(state.contract["baseline_manifest_ref"])
        diff, diff_ref = candidate_diff(state, outcome.candidate_ref, candidate, baseline)
        previous = []
        parent = candidate["parent_revision_ref"]
        while parent != state.contract["baseline_manifest_ref"]:
            ancestor = state.validate_candidate(parent)
            _, ref = candidate_diff(state, parent, ancestor, baseline)
            previous.append({"candidate_ref": parent, "candidate_source_id": ancestor["candidate_source_id"], "diff_ref": ref})
            parent = ancestor["parent_revision_ref"]
        check_status = "not_observed"
        if outcome.check_ref:
            check = state.load(outcome.check_ref)
            if (check.get("candidate_ref") == outcome.candidate_ref
                    and check.get("candidate_source_id") == candidate["candidate_source_id"]):
                check_status = check["report"]["status"]
            else:
                check_status = "unconfirmed"
        return {"schema": "repository-repair-review.v1", "run_id": execution["run_id"],
            "baseline_ref": state.contract["baseline_manifest_ref"], "candidate_ref": outcome.candidate_ref,
            "candidate_source_id": candidate["candidate_source_id"], "native_execution_ref": outcome.execution_ref,
            "maintainer": describe_candidate(state, candidate),
            "unified_diff": diff if len(diff.encode("utf-8")) <= 16384 else None,
            "diff_ref": diff_ref, "public_check_status": check_status, "check_ref": outcome.check_ref,
            "previous_candidates": previous,
            "reports": repair_observations(state, execution, run_root=run_root, reader=read)}
    except (KeyError, TypeError, OSError, ValueError):
        return None
