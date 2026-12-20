"""Read-only navigation over the Task Run's source, public checks and candidates."""
from __future__ import annotations

import fnmatch
import hashlib
import re
from difflib import unified_diff
from itertools import islice
from pathlib import Path

from jsonschema import Draft202012Validator

from src.libs.llm.agent_turn import AgentToolDefinition
from src.mod_agent.knowledge.symbol_indexer import SymbolIndexer
from src.mod_agent.task_agent_loop import PreparedTaskAction, TaskActionInputError, TaskAgentAction

_TEXT = {"type": "string", "minLength": 1, "maxLength": 256}
_SYMBOL = {**_TEXT, "pattern": r"^[A-Za-z_][A-Za-z0-9_]*$"}
_OFFSET = {"type": "integer", "minimum": 0, "maximum": 2147483647}
_NAVIGATION = {
    "FindDefinition": ("Find candidate C# or Python declarations of an identifier in this source snapshot.",
                       {"symbol": _SYMBOL, "offset": _OFFSET}, ["symbol"]),
    "FindReferences": ("Find whole-identifier occurrences in C# or Python source. Results require inspection to resolve overloads.",
                       {"symbol": _SYMBOL, "offset": _OFFSET}, ["symbol"]),
    "ListDirectory": ("List immediate children of a directory in this task's source snapshot; omit path for its root.",
                      {"path": _TEXT, "offset": _OFFSET}, []),
    "FindFiles": ("Find repository-relative snapshot paths by glob, e.g. *.cs.", {"pattern": _TEXT, "offset": _OFFSET}, ["pattern"]),
    "InspectCandidateDiff": ("Read the current isolated candidate's unified diff against its baseline.",
                             {"offset": _OFFSET}, []),
    "CompareReproOutputs": ("Compare observed public reproduction reports at baseline and current candidate.", {}, []),
    "ReadDiagnosticContext": ("Read the source around the first located error in the latest public compiler check.", {}, []),
}
NAMES = frozenset(_NAVIGATION)


def actions(session):
    result = []
    for name, (description, properties, required) in _NAVIGATION.items():
        if session.is_explanation and name in {"InspectCandidateDiff", "ReadDiagnosticContext", "CompareReproOutputs"}:
            continue
        schema = {"type": "object", "additionalProperties": False, "properties": properties, "required": required}
        def prepare(args, schema=schema, name=name):
            error = next(Draft202012Validator(schema).iter_errors(args), None)
            if error:
                raise TaskActionInputError((f"{error.json_path}: {error.message}",))
            if name == "ListDirectory":
                _directory_prefix(args.get("path", ""))
            return PreparedTaskAction(dict(args), 1, session.request_version_identity())
        result.append(TaskAgentAction(AgentToolDefinition(name, description, schema), "source_read",
            prepare, lambda args, name=name: session._execute(name, args), True))
    return result


def _page(rows, offset, revision):
    page = list(islice(rows, offset, offset + 9))
    return {"version": revision, "matches": page[:8], "next_offset": offset + 8 if len(page) == 9 else None}


def _symbol_rows(name, symbol, files):
    token = re.compile(rf"(?<!\w){re.escape(symbol)}(?!\w)")
    index = SymbolIndexer()
    for path, source in sorted(files.items()):
        if not path.endswith((".cs", ".py")) or symbol not in source:
            continue
        if name == "FindReferences":
            for number, line in enumerate(source.splitlines(), 1):
                if token.search(line):
                    yield {"path": path, "line": number, "text": line.strip()[:180], "kind": "identifier_occurrence"}
        else:
            declarations = index.extract(source_id="target", source_path=Path(path), relative_path=path,
                content=source, content_hash=hashlib.sha256(source.encode()).hexdigest())
            for row in declarations:
                if row.name == symbol:
                    yield {"path": path, "line": row.start_line, "kind": row.kind, "signature": row.signature[:180]}


def _directory_prefix(path):
    if path in {".", "/"}:
        return ""
    if path and ("\\" in path or ":" in path or any(part in ("", ".", "..") for part in path.split("/"))):
        raise TaskActionInputError(("Use a repository-relative directory; omit it for the root.",))
    return path + "/" if path else ""


def _directory(path, files):
    prefix = _directory_prefix(path)
    children = set()
    for file in files:
        if file.startswith(prefix):
            first, separator, _ = file[len(prefix):].partition("/")
            children.add((prefix + first, "directory" if separator else "file"))
    return ({"path": entry, "kind": kind} for entry, kind in sorted(children))


def compare_reports(pair):
    result = {"status": "incomplete"}
    for slot, observation in pair.items():
        reports = observation.get("reports")
        result[slot] = {"status": observation["status"], "version": observation.get("source_revision_ref"),
                        "reports": [{"name": r["name"], "format": r["format"], "sha256": r["artifact_ref"]["sha256"]}
                                    for r in reports] if isinstance(reports, list) else None}
    if (pair["before"].get("operation") == pair["after"].get("operation")
            and all(v["status"] == "observed" and isinstance(v.get("reports"), list) for v in pair.values())):
        def index(slot):
            return {(r["name"], r["format"]): r["sha256"] for r in result[slot]["reports"]}
        before, after = index("before"), index("after")
        result.update(status="compared", operation=pair["before"]["operation"],
            added=sorted(k[0] for k in after.keys() - before.keys()),
            removed=sorted(k[0] for k in before.keys() - after.keys()),
            changed_bytes=sorted(k[0] for k in before.keys() & after.keys() if before[k] != after[k]))
    return result


def execute(session, name, args):
    state = session.state
    if state.contract.get("tool_menu_mode") not in {"full", "on_demand"} or state.contract.get("source_disclosure_ref"):
        raise TaskActionInputError(("Repository navigation is unavailable for this task.",))
    revision = state.current_revision_ref
    files = state.materialize(revision)
    offset = args.get("offset", 0)
    if name in {"FindDefinition", "FindReferences"}:
        return _page(_symbol_rows(name, args["symbol"], files), offset, revision)
    if name == "FindFiles":
        rows = ({"path": path} for path in sorted(files) if fnmatch.fnmatchcase(path, args["pattern"]))
        return _page(rows, offset, revision)
    if name == "ListDirectory":
        return _page(_directory(args.get("path", ""), files), offset, revision)
    if not state.current_candidate_ref or session.is_explanation:
        return {"status": "no_current_candidate"}
    if name == "InspectCandidateDiff":
        before = state.load(state.contract["baseline_manifest_ref"])["files"]
        candidate = state.validate_candidate(revision)
        rows = (line for path, body in sorted(candidate["files"].items()) for line in unified_diff(
            before[path]["text"].splitlines(), body.splitlines(), "a/" + path, "b/" + path, lineterm=""))
        lines = list(islice(rows, offset, offset + 17))
        return {"version": revision, "diff_lines": [line[:320] for line in lines[:16]],
                "lines_clipped": any(len(line) > 320 for line in lines[:16]),
                "next_offset": offset + 16 if len(lines) == 17 else None}
    if name == "CompareReproOutputs":
        from src.mod_agent.task_agent_execution import _read
        from src.mod_agent.task_agent_v2_reproduction_evidence import repair_observations
        history = session._explanation_history()
        current = {"candidate_ref": revision, "provider_turns": history["turns"], "completed_tool_records": history["calls"]}
        pair = repair_observations(state, current, run_root=session.owner.workspace_root,
                                   reader=lambda ref: _read(ref, state.store_root))
        return compare_reports(pair)
    if name == "ReadDiagnosticContext" and session.current_check:
        from src.mod_agent.public_failure_feedback import compiler_failure_feedback
        check = state.load(session.current_check)
        if check["candidate_ref"] == revision and check in session.public_checks:
            feedback = compiler_failure_feedback(check["report"]["verification_ref"])
            if feedback:
                diagnostic = feedback["observations"][0]["observed"]["diagnostics"][0]
                path = diagnostic.get("file")
                if path in files and diagnostic.get("line"):
                    start = max(1, diagnostic["line"] - 3)
                    from src.mod_agent.task_agent_execution import _read
                    details_ref = None
                    for call in reversed(session.actual_calls):
                        if call["name"] != "candidate_check" or not call.get("execution_receipt_ref"):
                            continue
                        output = _read(call["execution_receipt_ref"], state.store_root)["output"]
                        if output.get("check_ref") == session.current_check and output.get("feedback_ref"):
                            session._feedback_record(output["feedback_ref"])
                            details_ref = output["feedback_ref"]
                            break
                    return {"version": revision, "check": session.current_check, "diagnostic": diagnostic,
                            "path": path, "start_line": start,
                            "details_ref": details_ref,
                            "lines": [line[:300] for line in files[path].splitlines()[start-1:start+6]]}
    return {"status": "no_located_compiler_error", "version": revision}
