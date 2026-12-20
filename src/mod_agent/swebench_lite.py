"""Import a Python issue snapshot and hand a RepoForge candidate to SWE-bench Lite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .task_agent_v2_state import SOURCE_READ_MAX_LIMIT, TaskAgentV2State


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="swebench_action", required=True)
    prepare = commands.add_parser("prepare", help="Open a Lite issue at its local Git commit.")
    prepare.add_argument("--instance", required=True, type=Path, help="One dataset row as JSON.")
    prepare.add_argument("--repository", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path, help="A new snapshot directory.")
    prepare.add_argument("--split", choices=("test", "dev"), default="test")

    solve = commands.add_parser("solve", help="Let a local model repair one prepared public Python snapshot.")
    solve.add_argument("--snapshot", required=True, type=Path)
    solve.add_argument("--contract-ref", required=True)
    solve.add_argument("--editable-files", required=True, type=Path, help="JSON list of permitted production Python files.")
    solve.add_argument("--output", required=True, type=Path, help="Fresh solver evidence directory.")
    solve.add_argument("--public-check", type=Path, help="Registered offline Docker check (image ID and public argv).")
    solve.add_argument("--prove-repair", action="store_true",
                       help="Allow a model-authored behavior test in the registered offline image. "
                            "Require failure on the original and success on the patch before handoff. "
                            "All executions share the six-run public budget.")
    solve.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    solve.add_argument("--model", default="qwen3:4b-instruct")
    solve.add_argument("--model-digest", required=True, help="Expected local Ollama manifest digest.")
    solve.add_argument("--max-calls", type=int, default=36)
    solve.add_argument("--wall-seconds", type=int, default=1800)
    solve.add_argument("--observation-bytes", type=int, default=131072)

    review = commands.add_parser("review", help="Read patch, public check and independent results without resuming the solver.")
    review.add_argument("--outcome", required=True, type=Path, help="A completed solver's outcome.json.")
    review.add_argument("--receipt", type=Path, help="Trusted evaluator receipt.json with its independent binding.")

    submit = commands.add_parser("submit", help="Submit exact text edits against a snapshot revision.")
    export = commands.add_parser("export", help="Export a validated candidate as official JSONL.")
    for command in (submit, export):
        command.add_argument("--snapshot", required=True, type=Path)
        command.add_argument("--contract-ref", required=True)
    submit.add_argument("--edits", required=True, type=Path, help="JSON array of path/before/after edits.")
    submit.add_argument("--parent", default="baseline", help="Baseline or the preceding candidate reference.")
    export.add_argument("--candidate-ref", required=True)
    export.add_argument("--model-name", required=True, help="Attribution label for the prediction.")
    export.add_argument("--output", required=True, type=Path, help="New .jsonl file.")


def submit_candidate(store: Path, contract_ref: str, parent: str, edits_file: Path) -> dict:
    state = TaskAgentV2State(store, contract_ref)
    if "swebench_instance" not in state.contract:
        raise ValueError("Expected a SWE-bench snapshot contract")
    edits = json.loads(edits_file.read_text(encoding="utf-8-sig"))
    if not isinstance(edits, list) or not edits:
        raise ValueError("Expected a nonempty JSON array of edits")
    files = state.materialize(parent)
    allowed = set(state.contract["allowed_edit_paths"])
    submitted = []
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"path", "before", "after"}:
            raise ValueError("Each edit requires path, before and after")
        path, before, after = edit["path"], edit["before"], edit["after"]
        if not isinstance(path, str) or path not in allowed:
            raise ValueError("Edit path is outside this snapshot's authorized Python files")
        if not isinstance(before, str) or not before or not isinstance(after, str):
            raise ValueError("Expected a nonempty before string and an after string")
        if len(before) > SOURCE_READ_MAX_LIMIT:
            raise ValueError(f"Use a smaller preimage (at most {SOURCE_READ_MAX_LIMIT} characters)")
        offset = files[path].find(before)
        if offset < 0:
            raise ValueError(f"Edit preimage missing from {path}")
        view = state.read_source(parent, path, offset_chars=offset, limit_chars=len(before))
        submitted.append({"path": path, "source_view_ref": view["source_view_ref"],
                          "before_text": before, "after_text": after})
    result = state.submit(parent, submitted, model_origin={"source": "supplied_edits"})
    return {key: result[key] for key in ("candidate_ref", "candidate_source_id")}


def run(args: argparse.Namespace) -> int:
    try:
        if args.swebench_action == "prepare":
            from .swebench_snapshot import prepare_snapshot

            result = prepare_snapshot(args.instance, args.repository, args.output, split=args.split)
        elif args.swebench_action == "solve":
            from .swebench_solver import solve_snapshot

            result = solve_snapshot(args)
        elif args.swebench_action == "review":
            from .swebench_review import review_outcome

            result = review_outcome(args.outcome, args.receipt)
        elif args.swebench_action == "submit":
            result = submit_candidate(args.snapshot / "store", args.contract_ref, args.parent, args.edits)
        else:
            from .swebench_prediction import export_prediction

            result = export_prediction(args.snapshot / "store", args.contract_ref, args.candidate_ref,
                                       args.model_name, args.output)
    except (ValueError, OSError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
