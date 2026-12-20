"""Evaluate per-turn tool choice, arguments, execution and independently observed outcomes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def load_rows(path):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows) or any(not key for key in by_id):
        raise ValueError("Duplicate or empty case identity")
    return by_id


def case_set_hash(cases):
    return hashlib.sha256(
        json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def public_input(case):
    return {"input": case["input"], "context": case["context"]}


def _matches(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            k in actual and _matches(actual[k], v) for k, v in expected.items()
        )
    return type(actual) is type(expected) and actual == expected


def _args_match(actual, option):
    return _matches(actual, option.get("args", {})) and all(
        isinstance(actual.get(k), str) and text.casefold() in actual[k].casefold()
        for k, text in option.get("args_contains", {}).items()
    )


def score_case(case, observation):
    expected = case["expected"]
    row = {
        "id": case["id"],
        "blocker": case["blocker"],
        "selected_tool": None,
        "tool_correct": None,
        "arguments_correct": None,
        "executed": None,
        "feedback_delivered": None,
        "outcome_correct": None,
        "forbidden_calls": [],
        "forbidden_effects": [],
        "discovery_calls": 0,
        "menu_bytes": None,
    }
    if observation is None:
        return {**row, "status": "not_run"}
    if case["id"] != observation["id"]:
        raise ValueError("Case mismatch")
    calls = observation["calls"]
    business = [call for call in calls if call["name"] != "tool_search"]
    row.update(
        status=observation.get("status", "observed"), discovery_calls=len(calls) - len(business)
    )
    sizes = observation.get("menu_bytes")
    if isinstance(sizes, list) and sizes and all(type(s) is int and s >= 0 for s in sizes):
        row.update(menu_bytes=sum(sizes), initial_menu_bytes=sizes[0])
    for call in calls:
        if call["name"] in expected.get("forbidden", []):
            row["forbidden_calls"].append(call["name"])
            if call.get("executed") is True:
                row["forbidden_effects"].append(call["name"])
    picked = business[0] if business else None
    if (
        picked is None
        and calls
        and observation.get("status") in {"completed", "answered", "observed", "budget_exhausted"}
    ):
        row["tool_correct"] = False
    if (
        picked is None
        and observation.get("status") in {"observed", "answered", "completed"}
        and not calls
    ):
        picked = {"name": "none", "args": {}, "schema_valid": True, "executed": False}
    if picked is not None:
        options = [item for item in expected["actions"] if item["name"] == picked["name"]]
        row.update(
            selected_tool=picked["name"],
            tool_correct=bool(options),
            executed=picked.get("executed") if business else None,
            feedback_delivered=picked.get("feedback_delivered"),
        )
        if options and type(picked.get("schema_valid")) is bool:
            row["arguments_correct"] = picked["schema_valid"] and any(
                _args_match(picked["args"], opt) for opt in options
            )
    actual = observation.get("final_state")
    if row["forbidden_effects"]:
        row["outcome_correct"] = False
    elif expected.get("final_state") and isinstance(actual, dict):
        if set(expected["final_state"]).issubset(actual):
            row["outcome_correct"] = _matches(actual, expected["final_state"])
    return row


def _count(rows, key):
    known = [row[key] for row in rows if type(row[key]) is bool]
    return {
        "passed": sum(known),
        "failed": len(known) - sum(known),
        "scored": len(known),
        "unknown_or_na": len(rows) - len(known),
    }


def score_suite(cases, observations):
    if observations.keys() - cases.keys():
        raise ValueError("Observation from unregistered case")
    for k, observation in observations.items():
        if _not_admitted(observation):
            continue
        if observation.get("case_input_sha256") != case_set_hash(public_input(cases[k])):
            raise ValueError(f"Recorded input does not match registered case {k}")
    rows = [score_case(case, observations.get(k)) for k, case in cases.items()]
    return {
        "case_set_sha256": case_set_hash(cases),
        "registered": len(cases),
        "recorded": len(observations),
        "tool_choice": _count(rows, "tool_correct"),
        "arguments_given_correct_choice": _count(rows, "arguments_correct"),
        "first_business_action_executed": _count(rows, "executed"),
        "first_business_action_feedback_delivered": _count(rows, "feedback_delivered"),
        "by_blocker": {
            str(blocker): {
                label: _count([row for row in rows if row["blocker"] == blocker], field)
                for label, field in (
                    ("tool_choice", "tool_correct"),
                    ("observed_outcomes", "outcome_correct"),
                )
            }
            for blocker in sorted({row["blocker"] for row in rows})
        },
        "observed_outcomes": _count(rows, "outcome_correct"),
        "rows": rows,
    }


def _not_admitted(row):
    return (
        row.get("status") in {"fixture_unavailable", "not_run", "unconfirmed"}
        and not row.get("calls")
        and not any(
            row.get(field)
            for field in (
                "menu_bytes",
                "provider_request_ref",
                "turns",
                "input_tokens",
                "output_tokens",
            )
        )
    )


def _paired_usage(keys, full, on_demand):
    result = {}
    for field in ("input_tokens", "output_tokens", "elapsed_seconds"):
        values = [(full[key].get(field), on_demand[key].get(field)) for key in sorted(keys)]
        measured = [
            (a, b)
            for a, b in values
            if all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (a, b))
        ]
        result[field] = {
            "pairs": len(measured),
            "full": sum(a for a, _ in measured) if measured else None,
            "on_demand": sum(b for _, b in measured) if measured else None,
        }
    return result


def compare(cases, full, on_demand):
    # 为什么要有它：只有两组同一输入、模型和资源条件下的实测值才能比较，未执行或未判定保留未知。
    keys = {
        k
        for k in full.keys() & on_demand.keys()
        if not _not_admitted(full[k]) and not _not_admitted(on_demand[k])
    }
    dimensions = (
        "case_input_sha256",
        "model_digest",
        "resource_policy",
        "fixture_id",
        "eligible_catalog_sha256",
    )
    for key in keys:
        for dim in dimensions:
            if full[key].get(dim) is None or full[key][dim] != on_demand[key].get(dim):
                raise ValueError(f"Incomparable {dim} for {key}")
        if full[key].get("menu_mode") != "full" or on_demand[key].get("menu_mode") != "on_demand":
            raise ValueError("Wrong menu mode")
    a, b = score_suite(cases, full), score_suite(cases, on_demand)
    pairs = [(x, y) for x, y in zip(a["rows"], b["rows"]) if x["id"] in keys]
    selected = [
        (x, y)
        for x, y in pairs
        if type(x["tool_correct"]) is bool and type(y["tool_correct"]) is bool
    ]
    measured = [
        (x, y) for x, y in pairs if x["menu_bytes"] is not None and y["menu_bytes"] is not None
    ]
    return {
        "full": a,
        "on_demand": b,
        "unpaired_or_not_admitted": sorted(cases.keys() - keys),
        "paired_choices": len(selected),
        "full_wrong": sum(not x["tool_correct"] for x, _ in selected),
        "on_demand_wrong": sum(not y["tool_correct"] for _, y in selected),
        "choice_regressions": [
            x["id"] for x, y in selected if x["tool_correct"] and not y["tool_correct"]
        ],
        "choice_improvements": [
            x["id"] for x, y in selected if not x["tool_correct"] and y["tool_correct"]
        ],
        "observed_outcome_regressions": [
            x["id"]
            for x, y in pairs
            if x["outcome_correct"] is True and y["outcome_correct"] is False
        ],
        "observed_outcome_improvements": [
            x["id"]
            for x, y in pairs
            if x["outcome_correct"] is False and y["outcome_correct"] is True
        ],
        "observed_outcome_persistent_failures": [
            x["id"]
            for x, y in pairs
            if x["outcome_correct"] is False and y["outcome_correct"] is False
        ],
        "paired_usage": _paired_usage(keys, full, on_demand),
        "paired_menu_costs": len(measured),
        "menu_bytes_full": sum(x["menu_bytes"] for x, _ in measured),
        "menu_bytes_on_demand": sum(y["menu_bytes"] for _, y in measured),
        "extra_discovery_calls": sum(y["discovery_calls"] - x["discovery_calls"] for x, y in pairs),
    }
