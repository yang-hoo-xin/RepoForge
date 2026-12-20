"""Prepare or apply an inverse patch in a fresh isolated copy of a validated delivery."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from src.mod_agent.artifacts import ArtifactStore
from src.mod_agent.model_qualification import canonical_hash
from src.mod_agent.reviewed_patch_continuation import _COPY_IGNORED
from src.mod_agent.task_agent_v2_delivery import _operation, _snapshot, _validate_applied_receipt
from src.mod_agent.task_agent_v2_state import _no_links, save_v2_artifact


def _publish(path, value):
    _no_links(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            if json.loads(path.read_bytes()) != value:
                raise ValueError("REVERT_RECEIPT_CHANGED") from None
    finally:
        Path(tmp).unlink(missing_ok=True)


def revert(artifact_store_root, apply_ref, operation_id, *, approval=None):
    if not operation_id or len(operation_id) > 160:
        raise ValueError("INVALID_REVERT_OPERATION")
    store = ArtifactStore(artifact_store_root)
    applied, checkpoint, handoff, current = _validate_applied_receipt(store, apply_ref)
    destination = current.parent / ("reverted-" + canonical_hash(operation_id)[:24])
    _no_links(destination)
    binding = {
        "apply_ref": apply_ref,
        "candidate_ref": applied["candidate_ref"],
        "diff_hash": checkpoint["diff_hash"],
        "current_snapshot": canonical_hash(applied["applied_source_snapshot"]),
        "baseline_snapshot": canonical_hash(checkpoint["source_snapshot"]),
        "destination": str(destination),
        "operation_id": operation_id,
        "allowed_effects": ["create_reverted_isolated_copy"],
    }
    if approval is None:
        return {
            "status": "ready",
            "binding": binding,
            "binding_hash": canonical_hash(binding),
            "paths": [change["display_file"] for change in handoff.changes],
        }
    if (
        set(approval) != {"binding_hash", "reviewer", "decision"}
        or approval["decision"] != "approve"
        or approval["binding_hash"] != canonical_hash(binding)
        or not isinstance(approval["reviewer"], str)
        or not approval["reviewer"].strip()
    ):
        raise ValueError("REVERT_APPROVAL_DOES_NOT_MATCH_PREVIEW")
    args = {"binding": binding, "approval": approval}
    key = canonical_hash({"kind": "isolated_revert", "operation_id": operation_id})
    folder = Path(store.root) / "v2/delivery-operations"
    marker = folder / (key + ".prepared.json")
    _no_links(marker)
    receipt = {
        "schema": "task-agent-delivery-receipt.v2",
        "status": "reverted_in_isolation",
        "binding": binding,
        "approval": approval,
        "restored_source_root": str(destination),
        "original_checkout_written": False,
    }

    def confirm():
        if (
            json.loads(marker.read_bytes()) != binding
            or _snapshot(destination) != checkpoint["source_snapshot"]
        ):
            raise ValueError("REVERTED_COPY_CHANGED")
        ref = save_v2_artifact(store.root, "delivery-receipt", receipt)
        _publish(folder / (key + ".result.json"), {"receipt_ref": ref})
        return ref

    try:
        _, _, replay = _operation(store.root, "isolated_revert", operation_id, args, reserve=False)
    except ValueError as error:
        # 为什么要有它：相同意图、已记录的发布前校验与当前精确后像同时成立时可补回执，不再执行撤销。
        if str(error) != "V2_DELIVERY_OPERATION_INFLIGHT_REQUIRES_RECONCILIATION" or not (
            marker.is_file() and destination.is_dir()
        ):
            raise
        return {**receipt, "receipt_ref": confirm(), "replayed": True}
    if replay is not None:
        if replay != {**receipt, "receipt_ref": confirm(), "replayed": True}:
            raise ValueError("REVERT_RECEIPT_CHANGED")
        return replay
    # 为什么要有它：逆补丁在新副本中完整校验后发布，已审阅的修改及原仓库仍可用于复查。
    if destination.exists():
        raise ValueError("REVERT_DESTINATION_EXISTS")
    _, _, concurrent = _operation(store.root, "isolated_revert", operation_id, args)
    if concurrent:
        if concurrent != {**receipt, "receipt_ref": confirm(), "replayed": True}:
            raise ValueError("REVERT_RECEIPT_CHANGED")
        return concurrent
    with tempfile.TemporaryDirectory(prefix=".repoforge-revert-", dir=current.parent) as temp:
        copy = Path(temp) / "source"
        shutil.copytree(current, copy, ignore=shutil.ignore_patterns(*_COPY_IGNORED))
        if _snapshot(copy) != applied["applied_source_snapshot"]:
            raise ValueError("REVERT_SOURCE_CHANGED")
        for change in handoff.changes:
            path = copy / change["display_file"]
            _no_links(path)
            before = change["patch"]["before"].encode("utf-8")
            if (
                not path.resolve(strict=True).is_relative_to(copy.resolve())
                or path.read_bytes() != change["patch"]["after"].encode("utf-8")
                or hashlib.sha256(before).hexdigest() != change["baseline_file_sha256"]
            ):
                raise ValueError("REVERT_PREIMAGE_CHANGED")
            path.write_bytes(before)
        if (
            _snapshot(copy) != checkpoint["source_snapshot"]
            or _snapshot(current) != applied["applied_source_snapshot"]
        ):
            raise ValueError("REVERT_POSTIMAGE_CHANGED")
        _publish(marker, binding)
        copy.rename(destination)
    return {**receipt, "receipt_ref": confirm(), "replayed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-store-root", required=True)
    parser.add_argument("--apply-ref", required=True)
    parser.add_argument("--operation-id", required=True)
    parser.add_argument(
        "--approval", type=Path, help="Reviewer's approval of the preview binding hash"
    )
    opts = vars(parser.parse_args())
    if opts["approval"]:
        opts["approval"] = json.loads(opts["approval"].read_text(encoding="utf-8-sig"))
    print(json.dumps(revert(**opts), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
