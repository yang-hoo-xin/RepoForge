"""Recompute outcome fields from retained fixture calls without contacting a model or running a tool."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from scripts.run_tool_menu_eval import public_cases
from src.mod_agent.evaluation.tool_postconditions import (
    derive_postconditions,
    record_host_rejections,
)
from src.mod_agent.evaluation.tool_selection import case_set_hash, public_input
from src.mod_agent.model_qualification import canonical_hash, read_bound_json
from src.mod_agent.task_agent_v2_state import TaskAgentV2State


def rescore(root, records, output, cases_file):
    cases = {c["id"]: c for c in public_cases(cases_file)}
    output.mkdir(exist_ok=False, parents=True)
    for mode in ("full", "on_demand"):
        archive = records / f"{mode}.jsonl"
        source = root / archive.name
        data = source.read_bytes()
        if archive.read_bytes() != data:
            raise ValueError("Retained arm differs from first archived result")
        with (output / archive.name).open("x", encoding="utf-8") as out:
            for line_number, line in enumerate(data.splitlines(), 1):
                row = json.loads(line)
                case = cases[row["id"]]
                if row["case_input_sha256"] != case_set_hash(public_input(case)):
                    raise ValueError("User input changed since original run")
                eligible = json.loads((root / mode / case["id"] / "eligible.json").read_bytes())
                if canonical_hash(eligible) != row["eligible_catalog_sha256"]:
                    raise ValueError("Original authorized tool catalog changed")
                for turn in row["turns"]:
                    request = read_bound_json(turn["request"])
                    response = read_bound_json(turn["response"])
                    if request["model"] != response["model"]:
                        raise ValueError("Model identity mismatch")
                state = TaskAgentV2State(root / "fixture" / case["id"], row["fixture_id"])
                revision = state.current_revision_ref
                original = read_bound_json(row["turns"][0]["request"])
                heads = [
                    json.loads(m["content"])["current_task_state"]
                    for m in original["messages"]
                    if m["role"] == "user" and m["content"].startswith('{"current_task_state":')
                ]
                if len(heads) != 1 or heads[0]["current_revision_ref"] != revision:
                    raise ValueError("Fixture revision does not match the original request")
                observation = derive_postconditions(
                    row, case["input"], state.materialize(revision), revision
                )
                record_host_rejections(row)
                row.update(
                    final_state=observation,
                    offline_derivation={
                        "original_path": str(archive.resolve()),
                        "original_sha256": sha256(data).hexdigest(),
                        "line_number": line_number,
                        "original_row_sha256": sha256(line).hexdigest(),
                        "fixture_revision": revision,
                        "new_model_calls": 0,
                        "new_tool_executions": 0,
                    },
                )
                out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    rescore(args.run_root, args.records, args.output, args.cases)
