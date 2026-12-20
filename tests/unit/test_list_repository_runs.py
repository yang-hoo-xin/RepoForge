import json

import pytest

from scripts.list_repository_runs import list_matching, timestamp
from src.mod_agent.planning.clarification_state import reference
from tests.unit.test_dsh_run_request import _record_run, execution_config as execution_config


def test_filter_history_by_saved_conversation_time_status_and_repository(execution_config):
    repo = execution_config.parent / "Example"
    config = str(execution_config)
    for name in ("first", "second"):
        _record_run(
            execution_config,
            run_id=name,
            manifest={
                "run_id": name,
                "started_at": "2026-11-30T12:00:00Z",
                "target_source": str(repo),
                "status": "pending",
            },
            result={"run_id": name, "status": "blocked"},
        )
    root = execution_config.parent / "runs/.dsh-routing/route_abc"
    root.mkdir(parents=True)
    request = root / "request.json"
    request.write_text(json.dumps({"conversation_id": "chat"}), encoding="utf-8")
    result = root / "result.json"
    result.write_text(
        json.dumps(
            {
                "conversation_id": "chat",
                "route_id": root.name,
                "request_ref": reference(request),
                "product_execution_started": True,
                "preview_only": False,
                "product_result": {"run_id": "first"},
            }
        ),
        encoding="utf-8",
    )
    (root / "conversation_receipt.json").write_text(
        json.dumps({"request_ref": reference(request), "result_ref": reference(result)}),
        encoding="utf-8",
    )
    matching = list_matching(
        config,
        repository=repo,
        conversation_id="chat",
        status="blocked",
        since=timestamp("2026-11-30T20:00:00+08:00"),
    )
    assert [r["run_id"] for r in matching["records"]] == ["first"] and matching[
        "model_calls_performed"
    ] == 0
    for filters in (
        {"status": "passed"},
        {"repository": repo.parent},
        {"conversation_id": "other"},
        {"until": timestamp("2026-11-30T11:00:00Z")},
    ):
        assert not list_matching(config, **filters)["records"]
    result.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        list_matching(config, conversation_id="chat")
