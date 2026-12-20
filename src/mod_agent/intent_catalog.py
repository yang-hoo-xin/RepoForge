"""Per-request discovery over the actions already admitted by the execution host."""

import re
from copy import deepcopy
from dataclasses import asdict, replace

from src.libs.llm.agent_turn import AgentToolDefinition

MENU_MODES = ("full", "on_demand")
EXTERNAL_TOOL_NAMES = frozenset(
    """
    SearchIssues ReadIssue ReadPullRequest ReadPRDiff ReadReviewComments GetCIStatus ReadCILog
    ReadCIArtifact OpenDraftPR PostIssueUpdate GetCommitHistory BlameLines ListAlerts QueryLogs
    QueryMetrics GetDistributedTrace ReadRunbook LookupServiceOwner GetDeploymentHistory
    QueryReadOnlyDataset CreateIncident AttachIncidentEvidence
""".split()
)
NATIVE_EXTENSIONS = frozenset(
    """
    FindDefinition FindReferences ListDirectory FindFiles InspectCandidateDiff CompareReproOutputs
    ReadDiagnosticContext
""".split()
)
PASSTHROUGH = EXTERNAL_TOOL_NAMES | NATIVE_EXTENSIONS
CORE = {
    "Search",
    "Read",
    "Edit",
    "Check",
    "Details",
    "SubmitExplanation",
    "RequestReview",
    "tool_search",
}
RUN_BRANCHES = {
    "ReproduceIssue": (
        "repro",
        (),
        "Run the registered public reproduction on the current version. 复现当前问题。",
    ),
    "DiscoverTests": (
        "discover_tests",
        (),
        "Execute public test discovery and return a catalog. 运行测试发现，可能触发构建。",
    ),
    "RunSelectedTests": (
        "tests",
        ("catalog", "tests", "why", "expect"),
        "Execute selected registered tests from a returned catalog. 运行指定测试。",
    ),
    "RunProbe": (
        "probe",
        ("probe", "why", "expect"),
        "Execute an already prepared probe by its reference. 运行已准备的探针。",
    ),
}
SEARCH_PARAMETERS = {
    "type": "object",
    "additionalProperties": False,
    "required": ["query"],
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 160},
        "offset": {"type": "integer", "minimum": 0},
        "limit": {"type": "integer", "minimum": 1, "maximum": 5},
    },
}
SEARCH_DESCRIPTION = (
    "Find an authorized action by its purpose or English name, then call it from your next menu. "
    "Use this to discover capabilities for repository navigation, version control, pipelines or operations. "
    "This searches tool descriptions, not files or log contents. 找工具用 tool_search；搜仓库正文用 Search。"
)


def catalog(base, request, state, results):
    """Construct a complete catalog from this request. Hidden/unauthorized definitions are never search inputs."""
    capabilities = state.get("experiment_capabilities", {})
    observed = [
        (row.name, row.output["value"])
        for row in results
        if isinstance(row.output, dict)
        and row.output.get("execution") == "executed"
        and isinstance(row.output.get("value"), dict)
    ]
    has_catalog = any(
        n == "test_catalog" and v.get("selection_available") and v.get("catalog_ref")
        for n, v in observed
    )
    has_probe = any(
        n == "probe_submit"
        and v.get("probe_artifact_ref")
        and v.get("source_revision_ref") == state.get("current_revision_ref")
        for n, v in observed
    )
    result = []
    for tool in base:
        if tool.name == "Search":
            result.append(
                replace(
                    tool,
                    description=(
                        "Find a literal, symbol or filename inside the current repository snapshot. "
                        "Search does not read service logs, pipeline jobs or Git history. "
                        "For an operation not shown in the menu use tool_search to find the appropriate capability."
                    ),
                )
            )
        elif tool.name == "Run":
            properties = tool.parameters["properties"]
            experiment = next((t.parameters for t in request.tools if t.name == "experiment_run"), {})
            notes = {"hypothesis", "expected_observation"}
            optional_notes = notes <= experiment.get("properties", {}).keys() and notes.isdisjoint(experiment.get("required", []))
            for name, (target, required, description) in RUN_BRANCHES.items():
                if target not in properties["target"]["enum"]:
                    continue
                if (target == "tests" and not has_catalog) or (target == "probe" and not has_probe):
                    continue
                if target == "repro":
                    repro = capabilities.get("public_reproduction", {})
                    if repro.get("status") not in {"configured", "runnable"}:
                        continue
                    description += " Operation: " + str(
                        repro.get("operation", "registered public reproduction")
                    )
                schema = {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(required),
                    "properties": {key: deepcopy(properties[key]) for key in required},
                }
                if optional_notes and target in {"tests", "probe"}:
                    schema["required"] = [key for key in required if key not in {"why", "expect"}]
                    schema["properties"]["why"] = deepcopy(experiment["properties"]["hypothesis"])
                    schema["properties"]["expect"] = deepcopy(experiment["properties"]["expected_observation"])
                    description += " Optionally state why or what you expect."
                result.append(AgentToolDefinition(name, description, schema))
        elif tool.name == "Read":
            schema = deepcopy(tool.parameters)
            schema["not"] = {
                "allOf": [
                    {"anyOf": [{"required": [key]} for key in ("start_line", "line_count")]},
                    {"anyOf": [{"required": [key]} for key in ("offset_chars", "limit_chars")]},
                ]
            }
            result.append(replace(tool, parameters=schema))
        elif tool.name == "Edit":
            # 为什么要有它：新菜单明确单次编辑与批量编辑互斥；旧请求按自己的合同回放。
            schema = deepcopy(tool.parameters)
            fields = ["path", "start_line", "end_line", "text"]
            schema["oneOf"] = [
                {"required": fields, "not": {"required": ["changes"]}},
                {"required": ["changes"], "maxProperties": 1},
            ]
            result.append(replace(tool, parameters=schema))
        elif tool.name == "PrepareProbe":
            result.append(
                replace(
                    tool,
                    description=tool.description.replace("Run executes it", "RunProbe executes it"),
                )
            )
        else:
            result.append(tool)
    for tool in request.tools:
        if tool.name == "tool_search":
            result.append(
                AgentToolDefinition(tool.name, SEARCH_DESCRIPTION, deepcopy(SEARCH_PARAMETERS))
            )
        elif tool.name in PASSTHROUGH:
            if tool.name in {"InspectCandidateDiff", "CompareReproOutputs"} and not state.get(
                "current_candidate_ref"
            ):
                continue
            if tool.name == "ReadDiagnosticContext" and (
                not state.get("current_candidate_ref")
                or not state.get("current_check_ref")
                or state.get("current_check_status") != "behavior_failed"
            ):
                continue
            schema = deepcopy(tool.parameters)
            schema["properties"].pop("working_state", None)
            result.append(replace(tool, parameters=schema))
    return tuple(result)


def visible_tools(eligible, results, mode):
    if mode == "full":
        return eligible
    visible = set(CORE)
    for row in results:
        if (
            row.name == "tool_search"
            and isinstance(row.output, dict)
            and row.output.get("execution") == "executed"
        ):
            visible.update(tool["name"] for tool in row.output["value"]["tools"])
    # 为什么要有它：发现回执只提供名字；每次仍使用当前权限、当前版本的 schema 交集。
    return tuple(tool for tool in eligible if tool.name in visible)


def search_tools(eligible, query, *, offset=0, limit=3):
    words = re.findall(r"\w+", query.casefold())
    for phrase in re.findall(r"[\u3400-\u9fff]{3,}", query):
        words.extend(phrase[i : i + 2] for i in range(len(phrase) - 1))
    ranked = []
    for tool in eligible:
        if tool.name == "tool_search":
            continue
        name = tool.name.casefold()
        # Avoid ranking Search for the resources its scope notice explicitly excludes.
        description = (
            tool.description.split(".", 1)[0] if tool.name == "Search" else tool.description
        ).casefold()
        score = sum(
            (4 if word in name else 1) for word in words if word in name or word in description
        )
        if score or query.strip() == "*":
            ranked.append((score + 50 * (query.casefold().strip() == name), tool))
    ranked.sort(key=lambda item: (-item[0], item[1].name))
    page = [asdict(tool) for _, tool in ranked[offset : offset + limit]]
    return {
        "tools": page,
        "total_matches": len(ranked),
        "next_offset": offset + len(page) if offset + len(page) < len(ranked) else None,
    }


def discover_from_request(document, args):
    from src.mod_agent.intent_tools import eligible_tools
    from src.mod_agent.interrupted_patch_admission import retained_request_from_document

    request = retained_request_from_document(document, preserve_loop_state=True)
    return search_tools(eligible_tools(request), **args)
