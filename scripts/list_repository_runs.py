"""Filter saved RepoForge runs without opening a new conversation or invoking a model."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from scripts import dsh_run_request as bridge
from scripts.dsh_repository_review import _document
from src.mod_agent.task_agent_v2_state import _no_links


def conversation_runs(workspace, conversation_id):
    selected = set()
    for receipt in (workspace / ".dsh-routing").glob("route_*/conversation_receipt.json"):
        _no_links(receipt)
        refs = bridge.read_json_object(receipt)
        request = _document(refs["request_ref"], receipt.parent / "request.json")
        if request.get("conversation_id") != conversation_id:
            continue
        route = _document(refs["result_ref"], receipt.parent / "result.json")
        if (
            route.get("conversation_id") == conversation_id
            and route.get("route_id") == receipt.parent.name
            and route.get("request_ref") == refs["request_ref"]
            and route.get("product_execution_started") is True
            and route.get("preview_only") is False
        ):
            selected.add(route["product_result"]["run_id"])
    return selected


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError("Supply a timestamp with a UTC offset")
    return parsed


def list_matching(
    execution_config, *, repository=None, conversation_id=None, status=None, since=None, until=None
):
    if since and until and since > until:
        raise ValueError("Start time must be at or before end time")
    _, options = bridge._configuration_arguments(execution_config)
    workspace = Path(options["--workspace-root"]).resolve()
    run_ids = conversation_runs(workspace, conversation_id) if conversation_id else None
    result = bridge.list_runs(execution_config=execution_config)
    records = []
    for row in result["records"]:
        if (status and row["status"] != status) or (
            run_ids is not None and row["run_id"] not in run_ids
        ):
            continue
        record = bridge.inspect_run(execution_config=execution_config, run_id=row["run_id"])
        manifest = record.get("manifest") or {}
        target, started = manifest.get("target_source"), manifest.get("started_at")
        if repository and (not target or Path(target).resolve() != Path(repository).resolve()):
            continue
        if since or until:
            if not started:
                continue
            try:
                actual = timestamp(started)
            except (TypeError, AttributeError, ValueError):
                continue
            if (since and actual < since) or (until and actual > until):
                continue
        records.append({**row, "repository": target, "started_at": started})
    return {**result, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-config", required=True)
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--conversation-id")
    parser.add_argument("--status")
    parser.add_argument("--since", type=timestamp)
    parser.add_argument("--until", type=timestamp)
    print(json.dumps(list_matching(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
