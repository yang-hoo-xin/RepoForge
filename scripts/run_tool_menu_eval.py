"""Compare production full and discovered menus with a local model on a frozen public fixture."""

import argparse
import json
import re
import time
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from src.libs.llm.agent_turn import AgentToolExchange, AgentToolResult, OllamaChatAgentAdapter
from src.mod_agent.evaluation.tool_menu_fixture import execute_readonly, fixture, put, request_for
from src.mod_agent.evaluation.tool_postconditions import (
    derive_postconditions,
    record_host_rejections,
)
from src.mod_agent.evaluation.tool_selection import case_set_hash, public_input
from src.mod_agent.intent_tools import IntentToolError, decode_call, eligible_tools
from src.mod_agent.intent_view import project_request
from src.mod_agent.model_qualification import canonical_hash
from src.mod_agent.task_agent_loop import TaskActionInputError


def public_cases(path):
    """Allowlist model input fields; the model never sees grading data."""
    seen = set()
    for line in path.read_text("utf-8-sig").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", case["id"]) or case["id"] in seen:
            raise ValueError("Unsafe or duplicate case ID")
        seen.add(case["id"])
        yield {
            "id": case["id"],
            "input": case["input"],
            "context": {key: case["context"][key] for key in ("state", "facts", "goal")},
        }


def run_arm(case, session, mode, args, root, digest, deadline):
    request = request_for(session, case, mode)
    eligible = [asdict(t) for t in eligible_tools(request)]
    resource = {
        "temperature": 0.0,
        "seed": 0,
        "max_calls": args.max_calls,
        "num_ctx": args.context,
        "max_output_tokens": args.max_tokens,
        "per_arm_seconds": args.timeout,
    }
    row = {
        "id": case["id"],
        "menu_mode": mode,
        "calls": [],
        "menu_bytes": [],
        "input_tokens": None,
        "output_tokens": None,
        "case_input_sha256": case_set_hash(public_input(case)),
        "fixture_id": session.state.contract_ref,
        "eligible_catalog_sha256": canonical_hash(eligible),
        "resource_policy": resource,
        "model_digest": digest,
        "final_state": None,
        "turns": [],
        "status": "not_run",
    }
    output = root / mode / case["id"]
    put(output / "eligible.json", eligible)
    start = time.monotonic()
    due = min(start + args.timeout, deadline)
    try:
        if args.prepare_only:
            row["status"] = "prepared"
            put(output / "initial-menu.json", [asdict(t) for t in project_request(request).tools])
            return row
        for turn in range(1, args.max_calls + 1):
            if time.monotonic() >= due:
                row["status"] = "deadline"
                break
            wire = project_request(request)

            def send(url, payload, headers):
                orig = put(output / f"request-{turn}.json", payload)
                size = len(
                    json.dumps(
                        payload.get("tools", []), ensure_ascii=False, separators=(",", ":")
                    ).encode()
                )
                row["menu_bytes"].append(size)
                row["turns"].append(
                    {"turn": turn, "request": orig, "visible_tools": [t.name for t in wire.tools]}
                )
                timeout = due - time.monotonic()
                if timeout <= 0:
                    raise TimeoutError("Trial deadline reached before dispatch")
                with httpx.Client(timeout=timeout, trust_env=False) as client:
                    response = client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                row["turns"][-1]["response"] = put(output / f"response-{turn}.json", data)
                if row["calls"] and row["calls"][-1]["name"] == "tool_search":
                    row["calls"][-1]["feedback_delivered"] = True
                for src, dest in (
                    ("prompt_eval_count", "input_tokens"),
                    ("eval_count", "output_tokens"),
                ):
                    row["turns"][-1][dest] = data.get(src)
                    values = [t.get(dest) for t in row["turns"]]
                    row[dest] = sum(values) if all(type(v) is int for v in values) else None
                return data

            adapter = OllamaChatAgentAdapter(
                base_url=args.base_url,
                model=args.model,
                max_output_tokens=args.max_tokens,
                context_window=args.context,
                seed=0,
                request_sender=send,
            )
            response = adapter.complete_turn(wire)
            if not response.tool_calls:
                row["status"] = "answered"
                break
            results = []
            for choice in response.tool_calls:
                attempt = {
                    "name": choice.name,
                    "args": choice.arguments,
                    "executed": False,
                    "feedback_delivered": False,
                }
                row["calls"].append(attempt)
                try:
                    canonical = decode_call(choice, request)
                    attempt["schema_valid"] = True
                except IntentToolError as error:
                    attempt.update(schema_valid=False, reason=str(error))
                    row["status"] = "rejected"
                    continue
                if len(response.tool_calls) > 1:
                    attempt["reason"] = "selection trial expects a single next action"
                    row["status"] = "multiple_selected"
                    continue
                try:
                    data = execute_readonly(session, request, canonical, choice.name, turn, output)
                except TaskActionInputError as error:
                    attempt.update(host_rejection=str(error), reason=list(error.argument_errors))
                    row["status"] = "observed"
                    continue
                if data is None:
                    attempt["reason"] = (
                        "selected only; SDK, network service and writes disabled by trial"
                    )
                else:
                    attempt.update(executed=True, result=data)
                    if data.get("status") == "unavailable":
                        attempt["executed"] = False
                    results.append(
                        AgentToolResult(
                            choice.call_id, canonical.name, {"execution": "executed", "value": data}
                        )
                    )
                row["status"] = "observed"
            if len(results) != 1 or results[0].name != "tool_search":
                break
            if turn == args.max_calls:
                row["status"] = "budget_exhausted"
            history = request.historical_tool_exchanges
            if request.tool_results:
                history = (
                    *history,
                    AgentToolExchange(
                        request.tool_results, request.provider_state, len(request.messages)
                    ),
                )
            request = replace(
                request,
                tool_results=tuple(results),
                provider_state=response.provider_state,
                historical_tool_exchanges=history,
                tool_result_insert_index=len(request.messages),
            )
        return row
    except (ValueError, KeyError, RuntimeError, OSError, httpx.HTTPError) as error:
        row.update(status="unconfirmed", error=f"{type(error).__name__}: {error}")
        return row
    finally:
        row["elapsed_seconds"] = round(time.monotonic() - start, 3)
        record_host_rejections(row)
        revision = session.state.current_revision_ref
        row["final_state"] = derive_postconditions(
            row, case["input"], session.state.materialize(revision), revision
        )


def model_digest(args):
    # The adapter enforces the same local origin for model calls. Check it before the metadata call as well.
    adapter = OllamaChatAgentAdapter(
        base_url=args.base_url, model=args.model, max_output_tokens=args.max_tokens
    )
    with httpx.Client(timeout=10, trust_env=False) as client:
        tags = client.get(adapter.base_url + "/api/tags")
        tags.raise_for_status()
    return next(row["digest"] for row in tags.json()["models"] if row["name"] == args.model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-calls", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--wall-seconds", type=int, default=1200)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(args.timeout, args.wall_seconds, args.max_tokens, args.max_calls) <= 0:
        parser.error("positive time and model budgets required")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cases = list(public_cases(args.cases))
    put(root / "public.json", cases)
    digest = None if args.prepare_only else model_digest(args)
    deadline = time.monotonic() + args.wall_seconds
    for i, case in enumerate(cases):
        modes = ("on_demand", "full") if i % 2 else ("full", "on_demand")
        try:
            session = fixture(root / "fixture", case)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            for mode in modes:
                with (root / f"{mode}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "id": case["id"],
                                "menu_mode": mode,
                                "status": "fixture_unavailable",
                                "calls": [],
                                "final_state": None,
                                "error": str(error),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            continue
        for mode in modes:
            row = run_arm(case, session, mode, args, root, digest, deadline)
            with (root / f"{mode}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(case["id"], mode, row["status"], row["elapsed_seconds"], flush=True)
    if not args.prepare_only and model_digest(args) != digest:
        raise ValueError("Model changed during comparison")


if __name__ == "__main__":
    main()
