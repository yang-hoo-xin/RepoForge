"""Derive selection-trial outcomes from observed operations and the exact fixture revision."""

import re
from pathlib import PurePosixPath


def _source_findings(name, arguments, data, question, files):
    hits = data.get("matches", [])
    question_lower = question.casefold()
    result = {}
    if name in {"FindFiles", "Search"}:
        # The filename comes from the public user request; a different match cannot establish this outcome.
        requested = {
            f.rstrip(".").casefold()
            for f in re.findall(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_.-]+", question)
        }
        if requested:
            result["file_found"] = any(
                h.get("path") in files and PurePosixPath(h["path"]).name.casefold() in requested
                for h in hits
            )
    if name in {"FindDefinition", "FindReferences", "Search"}:
        symbol = arguments.get("symbol", arguments.get("query", ""))
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol)
            or symbol.casefold() not in question_lower
        ):
            return result
        lines = []
        for hit in hits:
            body = files.get(hit.get("path"))
            line = hit.get("line")
            if isinstance(body, str) and type(line) is int and 0 < line <= len(body.splitlines()):
                actual = body.splitlines()[line - 1]
                if ("text" not in hit or hit["text"].strip() in actual) and symbol in (
                    hit.get("text") or hit.get("signature", "")
                ):
                    lines.append(actual)
        ident = re.escape(symbol)
        if name in {"FindDefinition", "Search"}:
            result["definition_found"] = any(
                re.search(rf"\b(?:class|record|struct|interface|enum|def)\s+{ident}\b", s)
                for s in lines
            )
        if name in {"FindReferences", "Search"}:
            # A located call site in the sample C# source; the method declaration itself is insufficient.
            result["references_found"] = any(re.search(rf"\.{ident}\s*\(", s) for s in lines)
    return result


def derive_postconditions(observation, question, files, revision):
    """Return only outcomes checkable for this actual call. An unavailable service has no observed result."""
    calls = observation["calls"]
    if observation["status"] == "answered" and not calls:
        return {"repository_operations": 0}
    result = {}
    for call in calls:
        if not call.get("executed") or not isinstance(call.get("result"), dict):
            continue
        name, args, data = call["name"], call["args"], call["result"]
        if name in {"FindFiles", "FindDefinition", "FindReferences", "Search"}:
            if data.get("version", data.get("parent_revision_ref")) == revision:
                result.update(_source_findings(name, args, data, question, files))
        elif name == "ListDirectory" and data.get("version") == revision:
            path = args.get("path", "")
            prefix = path.rstrip("/") + "/" if path not in {"", ".", "/"} else ""
            children = set()
            for file in files:
                if file.startswith(prefix):
                    part, slash, _ = file[len(prefix) :].partition("/")
                    children.add((prefix + part, "directory" if slash else "file"))
            offset = args.get("offset", 0)
            actual = [(row.get("path"), row.get("kind")) for row in data.get("matches", [])]
            result["directory_listed"] = (
                bool(children) and sorted(children)[offset : offset + 8] == actual
            )
        elif name == "ListTests" and data.get("schema") in {"task-agent-test-catalog.v2", "task-agent-test-catalog-page.v2"}:
            result["catalog_listed"] = bool(
                data.get("catalog_ref")
                and any(
                    row.get("test_id") and row.get("method_group")
                    for row in data.get("entries", [])
                )
            )
        elif name == "InspectCandidateDiff" and data.get("version") == revision:
            lines = data.get("diff_lines", [])
            result["diff_read"] = any(
                line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
                for line in lines
            )
        elif name == "ReadDiagnosticContext" and data.get("version") == revision:
            d = data.get("diagnostic", {})
            path, line = d.get("file"), d.get("line")
            start, seen = data.get("start_line"), data.get("lines", [])
            result["diagnostic_located"] = bool(
                path in files
                and data.get("path") == path
                and d.get("code")
                and type(line) is int
                and type(start) is int
                and 0 <= line - start < len(seen)
                and 0 < line <= len(files[path].splitlines())
                and files[path].splitlines()[line - 1][:300] == seen[line - start]
            )
        elif name == "CompareReproOutputs" and all(
            isinstance(data.get(k), dict) for k in ("before", "after")
        ):
            result["repro_comparison_read"] = all(
                data[k].get("status") for k in ("before", "after")
            )
        elif data.get("tool") == name and "data" in data:
            read = data["data"]
            if name == "ReadCILog":
                result["ci_log_read"] = bool(read.get("lines") and read.get("job_id"))
            elif name == "GetCIStatus":
                result["ci_status_read"] = bool(
                    read.get("commit") and isinstance(read.get("items"), list)
                )
            elif name == "GetCommitHistory":
                result["commits_read"] = bool(
                    re.search(r"^[0-9a-f]{40} ", read.get("text", ""), re.M)
                )
            elif name == "QueryLogs":
                entries = read.get("entries", []) if isinstance(read, dict) else read
                result["log_records_read"] = bool(entries)
    return result or None


def record_host_rejections(observation):
    for call in observation["calls"]:
        if call.get("schema_valid") is not True or call.get("executed"):
            continue
        outcome = call.get("result") or {}
        error = observation.get("error", "")
        if outcome.get("status") == "unavailable":
            call["runtime_status"] = "unavailable"
            if outcome.get("reason") in {
                "UNSAFE_GIT_PATH",
                "TIME_INTERVAL_OUT_OF_SCOPE",
                "EXTERNAL_TOOL_NOT_AUTHORIZED",
            }:
                call["host_rejection"] = outcome["reason"]
        elif error.startswith("TaskActionInputError:"):
            call["host_rejection"] = error
