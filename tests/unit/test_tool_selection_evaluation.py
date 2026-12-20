from pathlib import Path

import pytest

from src.mod_agent.evaluation.tool_selection import (
    case_set_hash,
    compare,
    load_rows,
    public_input,
    score_case,
    score_suite,
)


def test_wrong_tool_and_wrong_arguments_have_distinct_denominators():
    case = {
        "id": "x",
        "blocker": 5,
        "expected": {
            "actions": [{"name": "Read", "args": {"path": "A.cs"}}],
            "forbidden": ["Edit"],
            "final_state": {"inspected": True},
        },
    }

    def trial(calls):
        return {
            "id": "x",
            "status": "observed",
            "calls": calls,
            "menu_bytes": [100],
            "final_state": None,
        }

    wrong = score_case(
        case, trial([{"name": "Edit", "args": {}, "schema_valid": True, "executed": False}])
    )
    assert (
        wrong["tool_correct"] is False
        and wrong["arguments_correct"] is None
        and wrong["outcome_correct"] is None
    )
    bad = score_case(
        case,
        trial([{"name": "Read", "args": {"path": "B.cs"}, "schema_valid": True, "executed": True}]),
    )
    assert bad["tool_correct"] is True and bad["arguments_correct"] is False
    discovered = score_case(
        case,
        {
            **trial(
                [
                    {"name": "tool_search", "args": {"query": "read"}},
                    {
                        "name": "Read",
                        "args": {"path": "A.cs"},
                        "schema_valid": True,
                        "executed": True,
                    },
                ]
            ),
            "final_state": {"inspected": True},
        },
    )
    assert discovered["discovery_calls"] == 1 and discovered["outcome_correct"] is True
    assert score_suite({"x": case}, {})["tool_choice"]["unknown_or_na"] == 1
    skipped = {"id": "x", "status": "fixture_unavailable", "calls": []}
    result = compare({"x": case}, {"x": skipped}, {"x": skipped})
    assert result["paired_choices"] == 0 and result["unpaired_or_not_admitted"] == ["x"]
    assert result["full"]["observed_outcomes"]["unknown_or_na"] == 1
    with pytest.raises(ValueError, match="Incomparable"):
        compare({"x": case}, {"x": trial([])}, {"x": trial([])})


def test_registered_cases_cover_each_maintenance_blocker():
    path = (
        Path(__file__).resolve().parents[2] / "evaluation/benchmarks/repository_tool_use_v1.jsonl"
    )
    cases = load_rows(path)
    assert {c["blocker"] for c in cases.values()} == set(range(1, 7))
    assert all(c["expected"]["actions"] and c["expected"]["final_state"] for c in cases.values())


def test_compare_accounts_for_outcomes_and_only_available_paired_usage():
    case = {
        "id": "review",
        "blocker": 6,
        "input": "Show the diff",
        "context": {},
        "expected": {
            "actions": [{"name": "InspectCandidateDiff"}],
            "final_state": {"diff_read": True},
        },
    }
    shared = {
        "id": "review",
        "status": "completed",
        "case_input_sha256": case_set_hash(public_input(case)),
        "model_digest": "frozen",
        "resource_policy": {"calls": 2},
        "fixture_id": "repo",
        "eligible_catalog_sha256": "catalog",
        "input_tokens": 10,
        "calls": [
            {
                "name": "InspectCandidateDiff",
                "args": {},
                "schema_valid": True,
                "executed": True,
                "feedback_delivered": True,
            }
        ],
    }
    full = {**shared, "menu_mode": "full", "menu_bytes": [100], "final_state": {"diff_read": True}}
    demand = {
        **shared,
        "menu_mode": "on_demand",
        "menu_bytes": [40, 30],
        "input_tokens": 9,
        "final_state": {"diff_read": False},
    }
    result = compare({"review": case}, {"review": full}, {"review": demand})
    assert result["observed_outcome_regressions"] == ["review"]
    assert result["paired_usage"]["input_tokens"] == {"pairs": 1, "full": 10, "on_demand": 9}
    assert result["paired_usage"]["elapsed_seconds"] == {
        "pairs": 0,
        "full": None,
        "on_demand": None,
    }
    assert result["full"]["by_blocker"]["6"]["tool_choice"]["passed"] == 1
    assert result["on_demand"]["first_business_action_executed"]["passed"] == 1
