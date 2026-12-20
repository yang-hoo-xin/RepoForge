"""Read one registered repository attempt and report observed costs and human interventions."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from scripts import dsh_run_request as bridge
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.task_agent_execution import _read


TAKEOVER = {"specified_tool", "specified_file", "supplied_root_cause", "supplied_implementation"}
OTHER = {"clarified_behavior", "review", "environment_repair", "evaluator_rerun"}


def solver_costs(native, store):
    requests, responses, results = {}, {}, {}
    attempted = set()
    for turn in native["provider_turns"]:
        reservation = turn["reservation_id"]
        if turn.get("provider_request_ref"):
            wire = _read(turn["provider_request_ref"], store)
            if not isinstance(wire, dict) or turn["provider_request_ref"]["sha256"] != turn.get("provider_request_sha256"):
                raise ValueError("Provider payload identity differs from the recorded request")
            if turn.get("provider_request_capture_boundary") == "loopback_httpx_request_event":
                attempted.add(reservation)
        if turn.get("status") != "responded" or not turn.get("response_ref"):
            continue
        response = _read(turn["response_ref"], store)
        dispatch = _read(turn["dispatch_ref"], store)
        attempted.add(reservation)
        if (dispatch["reservation_id"] != reservation or dispatch["request_ref"] != turn["request_ref"]
                or dispatch["turn"] != turn["turn"]):
            raise ValueError("Dispatch differs from the recorded solver turn")
        prior = requests.setdefault(reservation, turn["response_ref"])
        if prior != turn["response_ref"]:
            raise ValueError("Conflicting model response for the same reservation")
        responses[reservation] = (response, turn.get("usage_available") is True)
    for row in native["completed_tool_records"]:
        value = _read(row["result_ref"], store)
        event = row["event"]
        if event.get("call_id") != row["call_id"] or event.get("output_sha256") != canonical_hash(value):
            raise ValueError("Tool receipt differs from recorded output")
        if row.get("execution_receipt_ref"):
            receipt = _read(row["execution_receipt_ref"], store)
            if (receipt.get("output") != value.get("value")
                    or any(receipt["origin"].get(k) != row.get(k) for k in ("turn", "call_id", "name", "request_ref", "response_ref"))):
                raise ValueError("Tool execution origin changed")
        outcome = value.get("execution")
        status = ("executed" if outcome == "executed" else "rejected" if
                  outcome == "not_executed" or value.get("status") == "rejected_not_executed" else "unknown")
        key = (row["turn"], row["call_id"])
        if results.setdefault(key, status) != status:
            raise ValueError("Conflicting effect for one tool call")
    calls = {}
    for turn in native["provider_turns"]:
        reservation = turn.get("reservation_id")
        if reservation not in responses:
            continue
        for call in responses[reservation][0].get("tool_calls", []):
            ident = call["call_id"]
            value = (call["name"], call["arguments"], results.get((turn["turn"], ident), "unknown"))
            if ident in calls and calls[ident][:2] != value[:2]:
                raise ValueError("Tool call identity reused with conflicting arguments")
            if ident not in calls or calls[ident][2] == "unknown":
                calls[ident] = value
    counts = Counter(value[2] for value in calls.values())
    usage, known_usage = {}, {}
    for key in ("input_tokens", "output_tokens"):
        values = [(r.get("usage") or {}).get(key) if available else None for r, available in responses.values()]
        known_usage[key] = sum(x for x in values if type(x) is int and x >= 0)
        usage[key] = (known_usage[key] if values and len(attempted) == len(responses)
                      and all(type(x) is int and x >= 0 for x in values) else None)
    timing = None
    if native.get("timing_observation_ref"):
        observation = _read(native["timing_observation_ref"], store)
        if observation.get("event") == "native_execution_return" and observation.get("clock_basis") == "same_process_monotonic":
            timing = observation.get("duration_ms")
    return {
        "solver_transport_attempts_verified": len(attempted),
        "solver_responses_observed": len(responses),
        "reservations_without_verified_response": len({t["reservation_id"] for t in native["provider_turns"]} - requests.keys()),
        "solver_return_duration_ms": timing,
        "delegation_to_review_elapsed_ms": None,
        "tool_calls_observed": len(calls),
        "tool_effects": {k: counts[k] for k in ("executed", "rejected", "unknown")},
        "solver_usage": usage,
        "responded_usage_known_subtotal": known_usage,
        "operator_active_seconds": None,
        "gpu_seconds": None,
        "monetary_cost": None,
    }


def measure(registration_ref):
    selection = read_bound_json(registration_ref)
    if selection["scope"] not in {"seen_engineering_replay", "formal", "controlled_diagnostic"}:
        raise ValueError("Unknown trial scope")
    source = selection["execution_config_ref"]
    read_bound_json(source)
    inspection = bridge.inspect_run(execution_config=source["path"], run_id=selection["run_id"])
    if inspection["status"] != "recorded" or inspection["result"] is None:
        raise ValueError("Selected run has no terminal record")
    run = Path(inspection["run_root"])
    result = inspection["result"]
    output = {k: selection[k] for k in ("case_id", "version", "attempt_id", "scope", "run_id")}
    if selection["scope"] == "formal":
        suite = read_bound_json(selection["frozen_suite_ref"])
        if (suite.get("schema") != "maintainer-delegation-suite.v1" or selection["version"] != suite["version"]
                or selection["case_id"] not in suite["case_ids"] or not suite["product_commit"]):
            raise ValueError("Case or product version outside the frozen suite")
    output.update(schema="maintainer-attempt-measurement.v1", registration_ref=registration_ref,
                  native_result_ref=bridge._file_ref(run/"run_result.json"), product_status=result["status"],
                  formal_denominator_eligible=selection["scope"] == "formal", candidate_ref=None,
                  independent_status="not_measured", reviewable=None, reviewer_decision=None,
                  human_takeover_count=None, human_interventions=[], costs=None)
    reference = result.get("task_agent_execution_ref")
    if reference:
        native = _read(reference, run/"a")
        if native["run_id"] != selection["run_id"] or native["candidate_ref"] != result["task_agent_outcome"]["candidate_ref"]:
            raise ValueError("Wrong native execution")
        output.update(candidate_ref=native["candidate_ref"], native_execution_ref=reference,
                      costs=solver_costs(native, run/"a"))
    # 为什么要有它：零接手须由覆盖整次尝试的真实记录确认，缺观察保留未知，不能推断为自主交付。
    if selection.get("intervention_audit"):
        audit = read_bound_json(selection["intervention_audit"])
        if audit["run_id"] != output["run_id"] or audit["native_result_ref"] != output["native_result_ref"]:
            raise ValueError("Interventions do not belong to this attempt")
        ids = set()
        for event in audit["events"]:
            kinds = set(event["types"])
            if not event["id"] or event["id"] in ids or not kinds or kinds - (TAKEOVER | OTHER):
                raise ValueError("Invalid or duplicate intervention event")
            source_doc = read_bound_json(event["source_ref"])
            if source_doc.get(event["field"]) != event["text"] or not event["text"]:
                raise ValueError("Human statement not present in its registered source")
            ids.add(event["id"])
            output["human_interventions"].append({**event, "technical": bool(kinds & TAKEOVER)})
        output["observed_technical_interventions"] = sum(e["technical"] for e in output["human_interventions"])
        if audit.get("complete") is True:
            output["human_takeover_count"] = output["observed_technical_interventions"]
    if selection.get("review_ref") and reference:
        report = read_bound_json(selection["review_ref"])
        card = report["review"]
        if (report.get("read_only") is not True or card["native_execution_ref"] != reference
                or card["run_id"] != output["run_id"] or card["candidate_ref"] != output["candidate_ref"]):
            raise ValueError("Review belongs to another candidate")
        output["independent_status"] = report["independent"]["status"]
        output["public_check_status"] = card["public_check_status"]
        if selection.get("native_chat_ref"):
            chat = read_bound_json(selection["native_chat_ref"])
            event = chat["review"]
            if (chat["status"] != "observed" or chat["sessionId"] != selection["session_id"]
                    or event["command"]["name"] != "repo"
                    or event["command"]["commandId"] != event["result"]["commandId"]
                    or f"补丁审阅 · {card['run_id']}" not in event["result"]["text"]
                    or card["candidate_ref"] not in event["result"]["text"]):
                raise ValueError("Native chat does not show this candidate")
            output["reviewable"] = True
            output["review_event_ref"] = selection["native_chat_ref"]
            if selection.get("delegation_chat_ref"):
                start = read_bound_json(selection["delegation_chat_ref"])
                if start["sessionId"] != chat["sessionId"]:
                    raise ValueError("Timer spans different sessions")
                turn, = [item for item in start["turns"] if item["command"]["commandId"] == selection["delegation_command_id"]]
                if card["run_id"] not in turn["result"]["text"] and turn.get("route", {}).get("runId") != card["run_id"]:
                    raise ValueError("Delegation command belongs to another task")
                elapsed = datetime.fromisoformat(event["finishedAt"].replace("Z","+00:00")) - datetime.fromisoformat(
                    turn["submittedAt"].replace("Z","+00:00"))
                if elapsed.total_seconds() < 0:
                    raise ValueError("Invalid delegation timing order")
                output["costs"]["delegation_to_review_elapsed_ms"] = int(elapsed.total_seconds()*1000)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(measure({"path":str(args.registration.resolve(strict=True)), "sha256":args.sha256}),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
