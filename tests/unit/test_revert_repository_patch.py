from pathlib import Path
import json

import pytest

from scripts.revert_repository_patch import revert
from src.mod_agent.task_agent_v2_delivery import apply_v2_delivery
from src.mod_agent.model_qualification import canonical_hash
from tests.unit.test_task_agent_v2_delivery import approve, delivery_case as delivery_case


def test_revert_binds_approved_diff_and_keeps_the_original_delivery(delivery_case):
    store, _, _, prepared = delivery_case
    applied = apply_v2_delivery(
        artifact_store_root=store,
        displayed_binding=prepared["displayed_binding"],
        human_semantic_decision=approve(prepared),
    )
    args = (store, applied["receipt_ref"], "one-revert")
    preview = revert(*args)
    approval = {
        "decision": "approve",
        "reviewer": "fixture",
        "binding_hash": preview["binding_hash"],
    }
    with pytest.raises(ValueError, match="APPROVAL"):
        revert(*args, approval={**approval, "binding_hash": "wrong"})
    result = revert(*args, approval=approval)
    assert result["status"] == "reverted_in_isolation" and not result["original_checkout_written"]
    assert Path(result["restored_source_root"]) != Path(applied["applied_source_root"])
    assert revert(*args, approval=approval)["replayed"]
    key = canonical_hash({"kind": "isolated_revert", "operation_id": "one-revert"})
    receipt_index = Path(store) / "v2/delivery-operations" / (key + ".result.json")
    receipt_index.unlink()
    recovered = revert(*args, approval=approval)
    assert recovered["replayed"] and recovered["receipt_ref"] == result["receipt_ref"]
    receipt_index.write_text(json.dumps({"receipt_ref": applied["receipt_ref"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="REVERT_RECEIPT_CHANGED"):
        revert(*args, approval=approval)
