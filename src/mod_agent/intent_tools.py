"""Translate an intent-oriented tool menu into the existing, version-bound task actions."""

import re
from collections.abc import Mapping
from copy import deepcopy

from jsonschema import Draft202012Validator

from src.libs.llm.agent_turn import AgentToolCall, AgentToolDefinition
from src.mod_agent.model_qualification import canonical_hash
from src.mod_agent.task_agent_v2_explanation_guidance import (
    SOURCE_CAUSE_SUBMISSION,
    GUIDANCE_BY_VERSION,
)


class IntentToolError(ValueError):
    """Reject a public request before any internal tool action executes."""


TEXT = {"type": "string", "minLength": 1}
POS = {"type": "integer", "minimum": 1}
OFFSET = {"type": "integer", "minimum": 0}
IDENTICAL_SINGLE_EDIT = "identical_single_edit_v1"
CONTIGUOUS_READS = "contiguous_read_windows_v1"


def _object(properties, required=()):
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(required),
    }


def _state(request):
    states = [
        m.content["current_task_state"]
        for m in request.messages
        if m.role == "user" and isinstance(m.content, dict) and "current_task_state" in m.content
    ]
    if len(states) != 1 or states[0].get("origin") != "execution_host":
        return {}
    return states[0]


def _results(request):
    yield from request.tool_results
    for exchange in request.historical_tool_exchanges:
        yield from exchange.tool_results


def uses_read_path_citations(request):
    return _state(request).get("explanation_citations") == "read_paths_v1"


def uses_read_window_citations(request):
    return _state(request).get("explanation_citations") == "read_windows_v2"


def explanation_guidance(request):
    return GUIDANCE_BY_VERSION.get(_state(request).get("explanation_guidance"), "")


def _citation_paths(request):
    paths = {}
    for view in _current_views(request):
        path, window = view.get("path"), view.get("read_window")
        if not isinstance(path, str) or not path or not isinstance(window, dict):
            continue
        start, end = window.get("offset"), window.get("end")
        if type(start) is int and type(end) is int and 0 <= start < end:
            paths.setdefault(path, set()).add(view["source_view_ref"])
    return paths


def _explanation_file_choices(request):
    paths = _citation_paths(request)
    choices = {path: sorted(references) for path, references in paths.items()}
    windows = {}
    for view in _current_views(request):
        path, ref = view.get("path"), view["source_view_ref"]
        window = view.get("line_window") or {}
        start, end = window.get("start_line"), window.get("end_line")
        if not isinstance(path, str) or ref not in paths.get(path, ()) or type(start) is not int or type(end) is not int:
            continue
        bounds = view["read_window"]
        windows.setdefault(f"{path}:{start}-{end}", {})[ref] = (bounds["offset"], bounds["end"])
    # 为什么要有它：同一文件可有多页。单页选项能避开整文件引用超过窗口上限的情况，并保留观察的实际边界。
    for label, references in windows.items():
        if len(references) == 1:
            choices[label] = list(references)
        else:
            for ref, (start, end) in sorted(references.items()):
                choices[f"{label}@{start}-{end}"] = [ref]
    return choices


def _explanation_choices_message(request, limit):
    selected, remaining = [], 850
    for label, references in sorted(_explanation_file_choices(request).items()):
        size = len(label.encode("utf-8")) + 2
        if len(references) <= limit and size <= remaining:
            selected.append(label)
            remaining -= size
            if len(selected) == 8:
                break
    if not selected:
        return "No eligible current Read selections are visible. Read the relevant source first."
    return ("Use files with current Read paths or a precise window label. Current choices include: "
            + ", ".join(selected) + ". Run reports are attached by the host, not entered as files.")


def _detail_refs(request):
    refs = {}
    state = _state(request)
    contract = state.get("task_contract_ref")
    for message in request.messages:
        content = message.content
        if (
            not contract
            or message.role != "user"
            or not isinstance(content, dict)
            or content.get("task_contract_ref") != contract
        ):
            continue
        # 为什么要有它：导航目录由宿主在任务消息中提供，读取目录不会增加实际可修改范围。
        for field in ("edit_scope", "source_inventory"):
            navigation = content.get(field)
            if isinstance(navigation, dict) and isinstance(navigation.get("catalog_ref"), str):
                refs[navigation["catalog_ref"]] = "history_read"
    history = (state.get("history_projection") or {}).get("history_ref")
    if isinstance(history, str):
        refs[history] = "history_read"
    for row in _results(request):
        if (
            row.name == "candidate_check"
            and isinstance(row.output, dict)
            and row.output.get("execution") == "executed"
        ):
            v = row.output.get("value", {})
            feedback = v.get("feedback_ref") if isinstance(v, dict) else None
            if isinstance(feedback, str):
                refs[feedback] = "check_feedback_read"
    return refs


def _run_choices(request, available):
    caps = _state(request).get("experiment_capabilities") or {}
    choices = []
    if "Run" in available:
        choices.append("repro")
    if (caps.get("registered_tests") or {}).get("status") == "configured":
        if "test_catalog" in available:
            choices.append("discover_tests")
        if "experiment_run" in available:
            choices.append("tests")
    if "experiment_run" in available and (caps.get("probe_execution") or {}).get("status") in {
        "available",
        "qualification_required",
    }:
        choices.append("probe")
    return choices


def _baseline_tools(request):
    available = {t.name: t for t in request.tools}
    output = []

    def add(name, description, fields, required=(), **extra):
        output.append(AgentToolDefinition(name, description, {**_object(fields, required), **extra}))

    if "source_search" in available:
        props = available["source_search"].parameters["properties"]
        add(
            "Search",
            "Find code on the current revision. Supply a query; repeat it with the returned cursor for more.",
            {
                "query": TEXT,
                "prefix": TEXT,
                "root": deepcopy(props.get("root_id", TEXT)),
                "version": TEXT,
                "cursor": TEXT,
            },
            ["query"],
        )
    if "source_read" in available or "candidate_read" in available:
        read = available.get("source_read") or available["candidate_read"]
        add(
            "Read",
            "Read the current file. Line numbers are absolute. Supply version only for historical reads. "
            "Use line coordinates or character coordinates, never both.",
            {
                "path": TEXT,
                "start_line": POS,
                "line_count": POS,
                "offset_chars": OFFSET,
                "limit_chars": {"type": "integer", "minimum": 1, "maximum": 8000},
                "root": deepcopy(read.parameters["properties"].get("root_id", TEXT)),
                "version": TEXT,
            },
            ["path"],
        )
    edit = available.get("candidate_submit")
    if edit and "line_range" in edit.parameters["properties"].get("edits", {}).get("items", {}).get(
        "properties", {}
    ):
        fields = {"path": TEXT, "start_line": POS, "end_line": POS, "text": {"type": "string"}}
        add(
            "Edit",
            "Replace the inclusive start_line through end_line in one current file you already read. "
            "text is the exact replacement, without display line numbers. Supply changes for an atomic batch. "
            "A saved candidate still requires checking." + (
                " The selected lines may span adjacent complete Read windows on the same version."
                if _state(request).get("edit_read_coverage") == CONTIGUOUS_READS else ""),
            {**fields, "changes": {"type": "array", "minItems": 1, "items": _object(fields, fields)}},
            oneOf=[
                {"required": list(fields), "not": {"required": ["changes"]}},
                {"required": ["changes"], "maxProperties": 1},
            ],
        )
    choices = _run_choices(request, available)
    if choices:
        fields = {"target": {"type": "string", "enum": choices}}
        if "tests" in choices:
            fields.update(
                catalog=TEXT, tests={"type": "array", "items": TEXT, "minItems": 1, "uniqueItems": True}
            )
        if "probe" in choices:
            fields["probe"] = TEXT
        allow_notes = _state(request).get("registered_run_notes") is True
        if "tests" in choices or "probe" in choices or allow_notes:
            fields.update(why=TEXT, expect=TEXT)
        description = ""
        if any(target in choices for target in ("discover_tests", "tests", "probe")):
            description += "Discover tests or execute selected tests/probe. "
            description += "For tests provide catalog, tests, why, expect; for probe provide probe, why, expect. "
        if "repro" in choices:
            instruction = "For target=repro, target is sufficient. " if allow_notes else "For target=repro, supply only target. "
            description = instruction + available["Run"].description + " " + description
        add(
            "Run",
            description + "An exploratory result does not grant acceptance.",
            fields,
            ["target"],
        )
    if "candidate_check" in available:
        add("Check", "Run the formal public acceptance checks on the current candidate.", {})
    if "finish" in available:
        add(
            "RequestReview",
            "Hand off the current candidate with its passing current checks; approval remains separate.",
            {},
        )
    explanation = available.get("submit_explanation")
    if explanation is not None:
        fields = {key: deepcopy(explanation.parameters["properties"][key]) for key in ("answer", "evidence_refs")}
        required = explanation.parameters["required"]
        description = "Submit the final answer with source_view_ref values shown by Read."
        if uses_read_path_citations(request):
            description = ("Submit your final answer. In evidence_refs select the file paths you actually used from Read. "
                           "The host attaches the observed lines and the verified Run result automatically.")
            paths = sorted(_citation_paths(request))
            if paths:
                refs = fields["evidence_refs"]
                refs["items"] = {"anyOf": [{"type": "string", "enum": paths}, refs["items"]]}
        if uses_read_window_citations(request):
            files = fields.pop("evidence_refs")
            choices = sorted(label for label, refs in _explanation_file_choices(request).items()
                             if len(refs) <= files["maxItems"])
            files["items"] = ({"type": "string", "enum": choices}
                              if choices and len(choices) <= 32 and sum(len(label.encode("utf-8")) for label in choices) <= 2400
                              else deepcopy(TEXT))
            fields["files"] = files
            required = ["answer", "files"]
            description = ("Submit your final answer in answer and cite current Read file paths or exact window labels in files. "
                           "Never use internal reference IDs or a report as a file. The host attaches observed Run results.")
        if explanation_guidance(request):
            description += SOURCE_CAUSE_SUBMISSION
        add("SubmitExplanation", description, fields, required)
    if _detail_refs(request) and ("check_feedback_read" in available or "history_read" in available):
        add(
            "Details",
            "Read a public feedback or history reference already returned by this task.",
            {"ref": TEXT, "offset": OFFSET, "limit": {"type": "integer", "minimum": 1, "maximum": 8000}},
            ["ref"],
        )
    if "test_catalog" in available and "discover_tests" in choices:
        catalog_schema = available["test_catalog"].parameters
        page_fields = {key: deepcopy(schema) for key, schema in catalog_schema["properties"].items()
                       if key in {"catalog_ref", "query", "offset"}}
        add(
            "ListTests",
            "List test groups registered by the last public check; this never executes tests."
            + (" To search method names or continue a page, use its catalog_ref, optional query and offset." if page_fields else ""),
            page_fields,
            **({"dependentRequired": catalog_schema["dependentRequired"]} if page_fields else {}),
        )
    if "probe_submit" in available and "probe" in choices:
        files = deepcopy(available["probe_submit"].parameters["properties"]["files"])
        add(
            "PrepareProbe",
            "Save temporary C# files for an exploratory console program; Run executes it separately.",
            {"files": files, "why": TEXT, "expect": TEXT},
            ["files", "why", "expect"],
        )
    if "binding_add" in available and any(_current_views(request)):
        add(
            "SelectFiles",
            "Register one already authorized and observed file without editing it. Edit ordinarily binds its own target.",
            {"path": TEXT, "why": TEXT, "expect": TEXT},
            ["path", "why", "expect"],
        )
    if "plan_update" in available:
        add(
            "Plan",
            "Record your working plan and hypotheses for continuation; this grants no authority.",
            {"plan": {"type": "object"}},
            ["plan"],
        )
    return tuple(output)


def eligible_tools(request):
    from src.mod_agent.intent_catalog import MENU_MODES, catalog

    base = _baseline_tools(request)
    state = _state(request)
    if state.get("tool_menu_mode") in MENU_MODES:
        return catalog(base, request, state, _results(request))
    return base


def public_tools(request):
    from src.mod_agent.intent_catalog import MENU_MODES, visible_tools

    tools = eligible_tools(request)
    mode = _state(request).get("tool_menu_mode")
    return visible_tools(tools, _results(request), mode) if mode in MENU_MODES else tools


def _observed_request(request):
    def results(rows):
        return [{"name": v.name, "output": v.output} for v in rows]

    return {
        "tool_results": results(request.tool_results),
        "historical_tool_exchanges": [
            {"tool_results": results(x.tool_results)} for x in request.historical_tool_exchanges
        ],
    }


def _current_views(request):
    from src.mod_agent.task_agent_v2_tools import _observed_source_reads

    state = _state(request)
    if not state.get("task_contract_ref") or not state.get("current_revision_ref"):
        return
    for _, view in _observed_source_reads(_observed_request(request)):
        if (
            view.get("root_id") == "target"
            and view.get("text_scope") == "read_window"
            and view.get("schema") == "task-agent-source-view.v2"
            and view.get("contract_ref") == state["task_contract_ref"]
            and view.get("parent_revision_ref") == state["current_revision_ref"]
            and isinstance(view.get("file_sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", view["file_sha256"])
            and isinstance(view.get("source_view_ref"), str)
            and re.fullmatch(r"v2/source-view/[0-9a-f]{64}\.json", view["source_view_ref"])
        ):
            yield view


def _view(request, path, span=None):
    from src.mod_agent.task_agent_v2_tools import _retained_line_range

    state = _state(request)
    snapshot = _observed_request(request)
    choices = {}
    windows = set()
    for view in _current_views(request):
        if view.get("path") != path:
            continue
        ref = view["source_view_ref"]
        window = view.get("line_window") or {}
        if isinstance(window.get("start_line"), int) and isinstance(window.get("end_line"), int):
            windows.add((window["start_line"], window["end_line"]))
        proof = None
        if span is not None:
            proof = _retained_line_range(
                snapshot, state, {"path": path, "source_view_ref": ref, "line_range": span}
            )
            if not proof:
                continue
        # 为什么要有它：只从当次请求已展示的当前原文选凭据，避免跨版本、跨页或凭目录顺序猜选区。
        identity = (view.get("file_sha256"), proof["value"] if proof else None)
        choices[ref] = identity
    if not choices or len(set(choices.values())) != 1:
        position = ""
        if span:
            end = span["start_line"] + span["line_count"] - 1
            position = f"Requested {span['start_line']}..{end}. "
        observed = ""
        if windows:
            bounds = ", ".join(f"{a}..{b}" for a, b in sorted(windows)[:4])
            observed = f"Displayed windows on the current version: {bounds}. "
        remaining = (state.get("read_budget") or {}).get("remaining")
        recovery = (
            "No source reads remain. Use a valid already observed range or report this blocker."
            if remaining == 0
            else f"Read path={path!r} on the current revision; select complete lines from one unambiguous window."
        )
        raise IntentToolError(position + observed + recovery)
    return min(choices)


def _edit_from_reads(request, edit):
    path, start, end = edit["path"], edit["start_line"], edit["end_line"]
    if end < start:
        raise IntentToolError("end_line must be greater than or equal to start_line.")

    def part(first, last, replacement):
        span = {"start_line": first, "line_count": last - first + 1}
        return {"line_range": span, "source_view_ref": _view(request, path, span), "after_text": replacement}

    try:
        return [part(start, end, edit["text"])]
    except IntentToolError:
        if _state(request).get("edit_read_coverage") != CONTIGUOUS_READS:
            raise
        windows = []
        versions = set()
        for view in _current_views(request):
            if view.get("path") != path:
                continue
            window = view.get("line_window") or {}
            first, last = window.get("start_line"), window.get("end_line")
            if type(first) is int and type(last) is int:
                first += int(bool(window.get("start_column_chars")))
                last -= int(bool(window.get("ends_mid_line")))
                if first <= end and last >= start:
                    versions.add(view["file_sha256"])
                    windows.append((first, last))
        if len(versions) != 1:
            raise
        parts = []
        first = start
        while first <= end:
            last = max((b for a, b in windows if a <= first <= b), default=0)
            if last < first:
                raise
            last = min(last, end)
            parts.append(part(first, last, edit["text"] if first == start else ""))
            first = last + 1
        # 为什么要有它：先删除靠后的已读片段，再填入一次原样替换文本，所有前像仍由同一次原子提交逐段验证。
        return list(reversed(parts))


def _renamed(args, names):
    return {names.get(key, key): value for key, value in args.items()}


def _run(args, *, allow_notes, optional_experiment_notes=False):
    target = args["target"]
    if target in {"repro", "discover_tests"}:
        allowed = {"target", "why", "expect"} if allow_notes else {"target"}
        if set(args) - allowed:
            raise IntentToolError(f"Run target={target} accepts only {', '.join(sorted(allowed))}.")
        return (
            ("Run", {"target": "repro"})
            if target == "repro"
            else ("test_catalog", {"execute_discovery": True})
        )
    specific = {"catalog", "tests"} if target == "tests" else {"probe"}
    allowed = specific | {"target", "why", "expect"}
    required = specific | {"target"} if optional_experiment_notes else allowed
    if not required <= set(args) <= allowed:
        raise IntentToolError(
            f"Run target={target} requires {', '.join(sorted(required - {'target'}))}."
        )
    renamed = _renamed(
        {k: v for k, v in args.items() if k != "target"},
        {
            "catalog": "catalog_ref",
            "tests": "test_ids",
            "probe": "probe_artifact_ref",
            "why": "hypothesis",
            "expect": "expected_observation",
        },
    )
    return "experiment_run", {
        **renamed,
        "kind": "registered_test" if target == "tests" else "temporary_probe",
    }


def decode_call(call, request):
    from src.mod_agent.intent_catalog import PASSTHROUGH, RUN_BRANCHES

    names = {t.name: t for t in public_tools(request)}
    if call.name not in names:
        raise IntentToolError(f"Unavailable tool {call.name!r}. Choose a tool from this request.")
    if not isinstance(call.arguments, Mapping):
        raise IntentToolError("Tool arguments must be a JSON object.")
    args = deepcopy(dict(call.arguments))
    if (call.name == "Edit" and not _state(request).get("tool_menu_mode")
            and _state(request).get("edit_arguments") == IDENTICAL_SINGLE_EDIT
            and set(args) == {"changes", "path", "start_line", "end_line", "text"}
            and isinstance(args["changes"], list) and len(args["changes"]) == 1):
        # 为什么要有它：只在单项与外层四字段 JSON 完全一致时消除重复，冲突仍交原 schema 拒绝。
        single = {key: value for key, value in args.items() if key != "changes"}
        if canonical_hash(single) == canonical_hash(args["changes"][0]):
            args = single
    window_citations = call.name == "SubmitExplanation" and uses_read_window_citations(request)
    parameters = names[call.name].parameters
    compatibility = window_citations and "evidence_refs" in args and "files" not in args
    if compatibility:
        # 为什么要有它：既有程序化提交方式继续核对全部原引用，但新的模型菜单只公开 files。
        definition = next(tool for tool in request.tools if tool.name == "submit_explanation")
        fields = {key: deepcopy(definition.parameters["properties"][key]) for key in ("answer", "evidence_refs")}
        paths = sorted(_citation_paths(request))
        if paths:
            refs = fields["evidence_refs"]
            refs["items"] = {"anyOf": [{"type": "string", "enum": paths}, refs["items"]]}
        parameters = _object(fields, ["answer", "evidence_refs"])
    error = next(Draft202012Validator(parameters).iter_errors(args), None)
    if error:
        if error.validator == "oneOf" and call.name == "Edit":
            tip = "Use path, start_line, end_line, text; or supply changes alone."
        elif error.validator == "additionalProperties":
            tip = "Use only: " + ", ".join(error.schema["properties"])
        elif error.validator == "required":
            tip = "Missing: " + ", ".join(k for k in error.validator_value if k not in error.instance)
        elif window_citations:
            tip = "Expected an answer and eligible files or references within the current limit."
        else:
            tip = f"Expected {error.validator} {error.validator_value!r}."
        if window_citations:
            tip += " " + _explanation_choices_message(request, names[call.name].parameters["properties"]["files"]["maxItems"])
        raise IntentToolError(f"Invalid {call.name} arguments at {error.json_path}: {tip}")
    name = call.name
    if name == "Search":
        internal, args = (
            "source_search",
            _renamed(args, {"prefix": "path_prefix", "root": "root_id", "version": "parent_revision_ref"}),
        )
    elif name == "Read":
        if ({"start_line", "line_count"} & args.keys()) and ({"offset_chars", "limit_chars"} & args.keys()):
            raise IntentToolError("Read accepts either line coordinates or character coordinates.")
        present = {t.name for t in request.tools}
        internal = "source_read" if "source_read" in present else "candidate_read"
        args = _renamed(args, {"root": "root_id", "version": "parent_revision_ref"})
    elif name == "Edit":
        internal, edits = "candidate_submit", []
        for e in args.get("changes", [args]):
            edits.extend(_edit_from_reads(request, e))
        declared = next(t.parameters["properties"]["edits"] for t in request.tools if t.name == internal)
        if "maxItems" in declared and len(edits) > declared["maxItems"]:
            raise IntentToolError("The selection exceeds the declared number of edits per atomic submission.")
        args = {"edits": edits}
    elif name in RUN_BRANCHES:
        internal, args = _run({"target": RUN_BRANCHES[name][0], **args}, allow_notes=False,
            optional_experiment_notes="why" not in parameters["required"])
    elif name == "tool_search" or name in PASSTHROUGH:
        internal = name
    elif name == "Run":
        internal, args = _run(args, allow_notes=_state(request).get("registered_run_notes") is True)
    elif window_citations and not compatibility:
        internal, choices = "submit_explanation", _explanation_file_choices(request)
        citations = args.pop("files")
        limit = parameters["properties"]["files"]["maxItems"]
        for index, citation in enumerate(citations):
            if citation not in choices:
                raise IntentToolError(f"Invalid files[{index}]. " + _explanation_choices_message(request, limit))
        args["evidence_refs"] = list(dict.fromkeys(ref for citation in citations for ref in choices[citation]))
        if len(args["evidence_refs"]) > limit:
            raise IntentToolError(f"Select up to {limit} individual Read windows. " + _explanation_choices_message(request, limit))
    elif name == "SubmitExplanation" and (uses_read_path_citations(request) or compatibility):
        internal = "submit_explanation"
        paths = _citation_paths(request)
        visible = {ref for reads in paths.values() for ref in reads}
        references = []
        for index, citation in enumerate(args["evidence_refs"]):
            if citation in visible:
                references.append(citation)
            elif citation in paths:
                references.extend(sorted(paths[citation]))
            else:
                if compatibility:
                    limit = parameters["properties"]["evidence_refs"]["maxItems"]
                    raise IntentToolError(f"evidence_refs[{index}] did not match a current Read. "
                                          + _explanation_choices_message(request, limit))
                raise IntentToolError("Choose a current Read file path from evidence_refs. Run evidence is attached automatically.")
        args["evidence_refs"] = list(dict.fromkeys(references))
        limit = parameters["properties"]["evidence_refs"]["maxItems"]
        if len(args["evidence_refs"]) > limit:
            if compatibility:
                raise IntentToolError(f"Select up to {limit} individual Read windows. " + _explanation_choices_message(request, limit))
            raise IntentToolError(f"Select fewer files or cite up to {limit} individual source_view_ref values from Read.")
    elif name in {"Check", "RequestReview", "SubmitExplanation", "ListTests", "Plan"}:
        internal = {
            "Check": "candidate_check",
            "RequestReview": "finish",
            "SubmitExplanation": "submit_explanation",
            "ListTests": "test_catalog",
            "Plan": "plan_update",
        }[name]
    elif name == "PrepareProbe":
        internal, args = (
            "probe_submit",
            {
                "entrypoint_id": "csharp_console",
                "files": args["files"],
                "rationale": args["why"],
                "expected_observation": args["expect"],
            },
        )
    elif name == "SelectFiles":
        internal, args = (
            "binding_add",
            {
                "target_selector": args["path"],
                "source_view_ref": _view(request, args["path"]),
                "rationale": args["why"],
                "expected_validation": args["expect"],
            },
        )
    else:
        internal = _detail_refs(request).get(args["ref"])
        if internal not in {t.name for t in request.tools}:
            raise IntentToolError("Use a feedback or history reference actually returned in this task.")
        args = _renamed(args, {"ref": "feedback_ref" if internal == "check_feedback_read" else "history_ref"})
    return AgentToolCall(call.call_id, internal, args)
