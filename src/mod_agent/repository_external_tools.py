"""Host-configured repository and operations connectors for a local Task Agent."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from jsonschema import Draft202012Validator

from src.libs.llm.agent_turn import AgentToolDefinition
from src.mod_agent.model_qualification import read_bound_json
from src.mod_agent.task_agent_loop import PreparedTaskAction, TaskActionInputError, TaskAgentAction
from src.mod_agent.task_agent_v2_state import _no_links

_TEXT = {"type": "string", "minLength": 1, "maxLength": 240}
_NUMBER = {"type": "integer", "minimum": 1, "maximum": 2147483647}
_PAGE = {"type": "integer", "minimum": 1, "maximum": 100}
_BRANCH = re.compile(r"[\w./-]{1,180}")
_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SHA = re.compile(r"[0-9a-f]{40}")
_WRITE = {"OpenDraftPR", "PostIssueUpdate", "CreateIncident", "AttachIncidentEvidence"}
_DEADLINE = ContextVar("repository_external_deadline", default=None)

# The resource key determines which explicitly configured operations can enter a model request.
_TOOLS = {
    "SearchIssues": (
        "github",
        "Filter repository issues by label, then match title or body in the selected page.",
        {"query": _TEXT, "page": _PAGE, "label": _TEXT},
        ["query"],
    ),
    "ReadIssue": (
        "github",
        "Read an issue body and its source URL in the registered repository.",
        {"issue": _NUMBER},
        ["issue"],
    ),
    "ReadPullRequest": (
        "github",
        "Read a pull request and its current base and head commit.",
        {"pr": _NUMBER},
        ["pr"],
    ),
    "ReadPRDiff": (
        "github",
        "Read one page of changed files at an exact PR head. Use file and patch_page for a longer patch.",
        {"pr": _NUMBER, "head": _TEXT, "page": _PAGE, "file": _TEXT, "patch_page": _PAGE},
        ["pr", "head"],
    ),
    "ReadReviewComments": (
        "github",
        "Read located review threads, resolution state and comments at an exact PR head.",
        {"pr": _NUMBER, "head": _TEXT, "cursor": _TEXT},
        ["pr", "head"],
    ),
    "GetCIStatus": (
        "github",
        "List workflow run outcomes on the registered commit.",
        {"page": _PAGE},
        [],
    ),
    "ReadCILog": (
        "ci_logs",
        "Read a page of a registered CI job log around its first error.",
        {"id": _TEXT, "page": _PAGE},
        ["id"],
    ),
    "ReadCIArtifact": (
        "ci_artifacts",
        "Read a page of a registered CI result file with its job and commit identity.",
        {"id": _TEXT, "page": _PAGE},
        ["id"],
    ),
    "OpenDraftPR": (
        "approvals",
        "Publish the exact host-approved draft PR for the approved candidate.",
        {"approval": _TEXT},
        ["approval"],
    ),
    "PostIssueUpdate": (
        "approvals",
        "Publish an exact approved issue update once.",
        {"approval": _TEXT},
        ["approval"],
    ),
    "GetCommitHistory": (
        "git",
        "List recent commits. Optionally restrict to a file or directory, or find changed lines containing an exact identifier (text history).",
        {
            "path": _TEXT,
            "page": _PAGE,
            "symbol": {"type": "string", "pattern": "^[A-Za-z_][A-Za-z0-9_]{0,127}$"},
        },
        [],
    ),
    "BlameLines": (
        "git",
        "Locate commits that introduced the specified lines at the registered Git revision.",
        {
            "path": _TEXT,
            "start": _NUMBER,
            "count": {"type": "integer", "minimum": 1, "maximum": 40},
        },
        ["path", "start"],
    ),
    "ListAlerts": (
        "monitoring",
        "List firing/pending alerts for the registered service; optionally filter their start time.",
        {"severity": _TEXT, "start": _TEXT, "end": _TEXT},
        [],
    ),
    "QueryLogs": (
        "logs",
        "Read a page of matching registered service-log records in a UTC interval.",
        {"start": _TEXT, "end": _TEXT, "query": _TEXT, "page": _PAGE},
        ["start", "end"],
    ),
    "QueryMetrics": (
        "monitoring",
        "Run a registered Prometheus metric query over a bounded UTC interval.",
        {"metric": _TEXT, "start": _TEXT, "end": _TEXT},
        ["metric", "start", "end"],
    ),
    "GetDistributedTrace": (
        "tracing",
        "Read a registered service trace from a Jaeger query endpoint.",
        {"trace_id": {"type": "string", "pattern": "^(?:[a-f0-9]{16}|[a-f0-9]{32})$"}},
        ["trace_id"],
    ),
    "ReadRunbook": (
        "runbooks",
        "Read the registered incident runbook a page at a time.",
        {"id": _TEXT, "page": _PAGE},
        ["id"],
    ),
    "LookupServiceOwner": (
        "service_catalog",
        "Look up ownership and declared dependencies in the registered service catalog.",
        {"service": _TEXT},
        ["service"],
    ),
    "GetDeploymentHistory": (
        "github",
        "List deployments from the repository, optionally limited to an environment.",
        {"environment": _TEXT, "page": _PAGE},
        [],
    ),
    "QueryReadOnlyDataset": (
        "datasets",
        "Read bounded rows from approved SQLite columns; optional equality filter on the registered key.",
        {"dataset": _TEXT, "equals": _TEXT, "page": _PAGE},
        ["dataset"],
    ),
    "CreateIncident": (
        "approvals",
        "Create the exact host-approved incident in its registered GitHub repository.",
        {"approval": _TEXT},
        ["approval"],
    ),
    "AttachIncidentEvidence": (
        "approvals",
        "Attach the approved incident evidence to its issue once.",
        {"approval": _TEXT},
        ["approval"],
    ),
}
EXTERNAL_TOOL_NAMES = frozenset(_TOOLS)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


class ExternalEffectUnconfirmedError(RuntimeError):
    """The authorized submission started, but its effect cannot be attested."""


def _remaining():
    deadline = _DEADLINE.get()
    seconds = min(12.0, deadline - time.monotonic()) if deadline is not None else 12.0
    _require(seconds > 0, "EXTERNAL_TOOL_DEADLINE_EXHAUSTED")
    return seconds


def load_registration(ref):
    path = Path(ref["path"])
    _no_links(path)
    cfg = read_bound_json(ref)
    _require(
        cfg.get("schema") == "repository-external-tools.v1"
        and cfg.get("approved_for_local_model") is True,
        "EXTERNAL_TOOL_REGISTRATION_INVALID",
    )
    root = Path(cfg["repository_root"])
    _require(
        root.is_absolute() and root.is_dir() and not path.resolve().is_relative_to(root.resolve()),
        "EXTERNAL_TOOL_REGISTRATION_SCOPE_INVALID",
    )
    selected = cfg["allowed_tools"]
    _require(
        isinstance(selected, list)
        and len(selected) == len(set(selected))
        and set(selected) <= EXTERNAL_TOOL_NAMES,
        "EXTERNAL_TOOL_NAMES_INVALID",
    )
    _validate_resources(cfg)
    return cfg


def permitted_registration(worker, *, explaining, user_request, local_model):
    ref = worker.get("external_tools_ref")
    if not ref or not local_model:
        return None
    if explaining:
        from src.mod_agent.planning.clarified_request import projection_context
        from src.mod_agent.planning.investigation_scope import source_only_request

        clarified = projection_context(user_request)
        messages = (
            tuple(
                t["content"]
                for t in clarified["conversation_turns"]
                if t["role"] != "assistant_clarification_context"
            )
            if clarified
            else (user_request,)
        )
        if source_only_request(messages):
            return None
    return ref


def _validate_resources(cfg):
    def valid_ref(value):
        return (
            isinstance(value, dict)
            and set(value) == {"path", "sha256"}
            and isinstance(value["path"], str)
            and Path(value["path"]).is_absolute()
            and isinstance(value["sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is not None
        )

    if "github" in cfg:
        _require(
            _REPO.fullmatch(cfg["github"].get("repository", "")), "EXTERNAL_REPOSITORY_INVALID"
        )
    if "git" in cfg:
        _require(_SHA.fullmatch(cfg["git"].get("commit", "")), "REGISTERED_COMMIT_REQUIRED")
    for section in ("runbooks", "ci_logs", "ci_artifacts"):
        for key, item in cfg.get(section, {}).items():
            _require(
                isinstance(key, str) and key and valid_ref(item.get("ref")),
                "EXTERNAL_FILE_REFERENCE_REQUIRED",
            )
            if section.startswith("ci_"):
                _require(
                    _SHA.fullmatch(item.get("commit", ""))
                    and int(item.get("run_id", 0)) > 0
                    and int(item.get("job_id", 0)) > 0,
                    "CI_RUN_JOB_AND_COMMIT_REQUIRED",
                )
    if "service_catalog" in cfg:
        _require(valid_ref(cfg["service_catalog"].get("ref")), "EXTERNAL_FILE_REFERENCE_REQUIRED")
    if "logs" in cfg:
        log = cfg["logs"]
        _require(
            bool(log.get("service"))
            and (
                (bool(log.get("url")) and bool(log.get("service_label")))
                or (valid_ref(log.get("ref")) and bool(log.get("public_fields")))
            ),
            "EXTERNAL_LOG_SCOPE_REQUIRED",
        )
    if "monitoring" in cfg:
        mon = cfg["monitoring"]
        _require(
            all(mon.get(k) for k in ("url", "service_label", "service")),
            "EXTERNAL_MONITORING_SCOPE_REQUIRED",
        )
    if "tracing" in cfg:
        _require(
            bool(cfg["tracing"].get("url")) and bool(cfg["tracing"].get("services")),
            "EXTERNAL_TRACE_SCOPE_REQUIRED",
        )
    for view in cfg.get("datasets", {}).values():
        _require(
            Path(view["path"]).is_absolute()
            and bool(view.get("table"))
            and bool(view.get("columns"))
            and view.get("order_by") in view["columns"]
            and view.get("filter_column", view["order_by"]) in view["columns"],
            "EXTERNAL_DATASET_SCOPE_REQUIRED",
        )
    if "approvals" in cfg:
        _require(
            all(
                Path(p).is_absolute()
                and not Path(p).resolve().is_relative_to(Path(cfg["repository_root"]).resolve())
                for p in cfg["approvals"].values()
            ),
            "APPROVAL_MUST_BE_HOST_OWNED",
        )


def _api(base, endpoint, *, params=None, token_env=None, body=None, method="GET"):
    url = urlsplit(base)
    _require(
        url.scheme == "https"
        or (url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}),
        "EXTERNAL_ENDPOINT_REQUIRES_TLS",
    )
    _require(
        url.hostname and not (url.username or url.password or url.query or url.fragment),
        "EXTERNAL_ENDPOINT_INVALID",
    )
    headers = {"Accept": "application/json", "User-Agent": "RepoForge-Repository-Connector"}
    if token_env:
        token = os.environ.get(token_env)
        _require(bool(token), "EXTERNAL_CREDENTIAL_UNAVAILABLE")
        headers["Authorization"] = "Bearer " + token
    with httpx.Client(timeout=_remaining(), follow_redirects=False, trust_env=False) as client:
        with client.stream(
            method, base.rstrip("/") + endpoint, headers=headers, params=params, json=body
        ) as response:
            _require(
                200 <= response.status_code < 300, "EXTERNAL_HTTP_" + str(response.status_code)
            )
            data = bytearray()
            for part in response.iter_bytes():
                _remaining()
                data.extend(part)
                _require(len(data) <= 2 * 1024 * 1024, "EXTERNAL_RESPONSE_TOO_LARGE")
    return json.loads(data)


def _pick(row, keys):
    return {
        key: row[key][:3000] if isinstance(row[key], str) else row[key]
        for key in keys
        if key in row
    }


def _gh(cfg, path, **opts):
    gh = cfg["github"]
    _require(_REPO.fullmatch(gh["repository"]), "EXTERNAL_REPOSITORY_INVALID")
    return _api(
        gh.get("api", "https://api.github.com"),
        "/repos/" + gh["repository"] + path,
        token_env=gh.get("token_env"),
        **opts,
    )


def _github(name, args, cfg):
    page = {"page": args.get("page", 1), "per_page": 10}
    if name == "ReadIssue":
        issue = _gh(cfg, "/issues/" + str(args["issue"]))
        _require("pull_request" not in issue, "REQUESTED_RESOURCE_IS_A_PR")
        comments = (
            _gh(
                cfg,
                "/issues/" + str(args["issue"]) + "/comments",
                params={"page": 1, "per_page": 5},
            )
            if issue.get("comments")
            else []
        )
        return {
            **_pick(issue, ("number", "title", "body", "state", "html_url")),
            "recent_page": [
                _pick(row, ("id", "body", "html_url", "created_at")) for row in comments
            ],
        }
    if name == "SearchIssues":
        issues = _gh(
            cfg,
            "/issues",
            params={
                **page,
                "state": "all",
                **({"labels": args["label"]} if "label" in args else {}),
            },
        )
        query = args["query"].casefold()
        return {
            "page": page["page"],
            "items": [
                _pick(i, ("number", "title", "state", "html_url"))
                for i in issues
                if "pull_request" not in i
                and query in (i["title"] + " " + (i.get("body") or "")).casefold()
            ],
        }
    if name == "GetCIStatus":
        sha = cfg["github"]["commit"]
        _require(_SHA.fullmatch(sha), "REGISTERED_COMMIT_REQUIRED")
        runs = _gh(cfg, "/actions/runs", params={**page, "head_sha": sha})["workflow_runs"]
        return {
            "commit": sha,
            "items": [
                _pick(r, ("id", "name", "status", "conclusion", "head_sha", "html_url"))
                for r in runs
                if r["head_sha"] == sha
            ],
        }
    if name == "GetDeploymentHistory":
        records = _gh(
            cfg,
            "/deployments",
            params={
                **page,
                **({"environment": args["environment"]} if "environment" in args else {}),
            },
        )
        return [
            _pick(r, ("id", "ref", "sha", "environment", "created_at", "description"))
            for r in records
        ]
    path = "/pulls/" + str(args["pr"])
    pr = _gh(cfg, path)
    head = pr["head"]["sha"]
    if name == "ReadPullRequest":
        return {
            **_pick(pr, ("number", "title", "body", "html_url", "state", "draft")),
            "head": head,
            "base": pr["base"]["sha"],
        }
    _require(head == args["head"] and _SHA.fullmatch(head), "PULL_REQUEST_REVISION_CHANGED")
    if name == "ReadPRDiff":
        offset = (args.get("patch_page", 1) - 1) * 2500
        items = []
        for record in _gh(cfg, path + "/files", params=page):
            if args.get("file") and args["file"] != record["filename"]:
                continue
            item = _pick(record, ("filename", "status", "sha", "additions", "deletions"))
            patch = record.get("patch")
            if isinstance(patch, str):
                item.update(
                    patch=patch[offset : offset + 2500], more_patch=offset + 2500 < len(patch)
                )
            else:
                item["patch_unavailable"] = True
            items.append(item)
    else:
        gh = cfg["github"]
        owner, repository = gh["repository"].split("/")
        query = (
            "query Review($owner:String!,$repo:String!,$pr:Int!,$cursor:String){"
            "repository(owner:$owner,name:$repo){pullRequest(number:$pr){headRefOid reviewThreads(first:8,after:$cursor){"
            "pageInfo{hasNextPage endCursor} nodes{isResolved isOutdated path line comments(first:3){nodes{body url}}}}}}}"
        )
        graphql = gh.get("graphql_api", gh.get("api", "https://api.github.com"))
        _require(
            urlsplit(graphql).hostname
            == urlsplit(gh.get("api", "https://api.github.com")).hostname,
            "GRAPHQL_HOST_MISMATCH",
        )
        data = _api(
            graphql,
            "/graphql",
            method="POST",
            token_env=gh.get("token_env"),
            body={
                "query": query,
                "variables": {
                    "owner": owner,
                    "repo": repository,
                    "pr": args["pr"],
                    "cursor": args.get("cursor"),
                },
            },
        )
        result = data["data"]["repository"]["pullRequest"]
        _require(result["headRefOid"] == head, "PULL_REQUEST_REVISION_CHANGED")
        threads = result["reviewThreads"]
        return {
            "head": head,
            "page_info": threads["pageInfo"],
            "threads": [
                _pick(r, ("isResolved", "isOutdated", "path", "line"))
                | {"comments": [_pick(c, ("body", "url")) for c in r["comments"]["nodes"]]}
                for r in threads["nodes"]
            ],
        }
    _require(_gh(cfg, path)["head"]["sha"] == head, "PULL_REQUEST_REVISION_CHANGED")
    return {"head": head, "page": page["page"], "items": items}


def _git_output(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    completed = subprocess.run(
        [
            "git",
            "--no-pager",
            "--no-replace-objects",
            "--literal-pathspecs",
            "-C",
            str(root),
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_remaining(),
        check=False,
        env={**env, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
    )
    _require(completed.returncode == 0, "GIT_OBJECT_OR_PATH_UNAVAILABLE")
    return completed.stdout


def _git(name, args, cfg):
    root, commit = Path(cfg["repository_root"]).resolve(strict=True), cfg["git"]["commit"]
    _require(_SHA.fullmatch(commit), "REGISTERED_COMMIT_REQUIRED")
    path = args.get("path", ".").replace("\\", "/")
    if name == "GetCommitHistory" and path.endswith("/") and not path.endswith("//"):
        path = path[:-1]
    repository_history = name == "GetCommitHistory" and path == "."
    _require(
        repository_history
        or (
            path
            and not path.startswith(("/", "-", "\\"))
            and not any(p.casefold() in {"", ".", "..", ".git"} for p in path.split("/"))
            and ":" not in path
            and "\0" not in path
        ),
        "UNSAFE_GIT_PATH",
    )
    _require(
        Path(_git_output(root, "rev-parse", "--show-toplevel").strip()).resolve() == root,
        "GIT_REPOSITORY_MISMATCH",
    )
    if name == "BlameLines":
        text = _git_output(
            root,
            "blame",
            "--no-progress",
            "--no-textconv",
            "-l",
            "-n",
            "-L",
            f"{args['start']},+{args.get('count', 8)}",
            commit,
            "--",
            path,
        )
    else:
        symbol = args.get("symbol")
        if symbol is not None:
            _require(
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", symbol), "GIT_IDENTIFIER_INVALID"
            )
        pattern = (
            [f"-G(^|[^[:alnum:]_]){re.escape(symbol)}([^[:alnum:]_]|$)"]
            if symbol is not None
            else []
        )
        text = _git_output(
            root,
            "log",
            "--no-ext-diff",
            "--no-textconv",
            "--no-decorate",
            "--max-count=12",
            f"--skip={(args.get('page', 1) - 1) * 12}",
            "--format=%H %cs %s",
            *pattern,
            commit,
            "--",
            *([] if repository_history else [path]),
        )
    return {
        "commit": commit,
        "path": path,
        "text": text[:6000],
        "truncated": len(text) > 6000,
        **(
            {"symbol": args["symbol"], "scope": "changed_lines_containing_identifier"}
            if "symbol" in args
            else {}
        ),
    }


def _file(config):
    ref = config["ref"]
    p = Path(ref["path"])
    _no_links(p)
    _require(
        p.is_absolute() and p.is_file() and p.stat().st_size <= 32 * 1024 * 1024,
        "REGISTERED_FILE_UNAVAILABLE",
    )
    data = p.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == ref["sha256"], "REGISTERED_FILE_CHANGED")
    return data.decode("utf-8-sig")


def _utc(text):
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    _require(value.tzinfo is not None, "UTC_OFFSET_REQUIRED")
    return value.timestamp()


def _period(args):
    start, end = _utc(args["start"]), _utc(args["end"])
    _require(0 <= end - start <= 86400, "TIME_INTERVAL_OUT_OF_SCOPE")
    return start, end


def _local_data(name, args, cfg):
    resources = cfg[_TOOLS[name][0]]
    if name == "LookupServiceOwner":
        records = json.loads(_file(resources))
        return _pick(
            records[args["service"]], ("owner", "dependencies", "components", "contact_route")
        )
    if name == "QueryLogs":
        first, last = _period(args)
        if "url" in resources:
            label = resources["service_label"]
            _require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", label), "INVALID_LOKI_LABEL")
            expression = "{" + label + "=" + json.dumps(resources["service"]) + "}"
            if args.get("query"):
                expression += " |= " + json.dumps(args["query"])
            page = args.get("page", 1)
            response = _api(
                resources["url"],
                "/loki/api/v1/query_range",
                token_env=resources.get("token_env"),
                params={
                    "query": expression,
                    "start": str(int(first * 1e9)),
                    "end": str(int(last * 1e9)),
                    "limit": page * 20,
                    "direction": "forward",
                },
            )
            rows = sorted(
                (
                    (stamp, line[:500])
                    for series in response["data"]["result"]
                    if series["stream"].get(label) == resources["service"]
                    for stamp, line in series["values"]
                ),
                key=lambda r: int(r[0]),
            )
            return {"service": resources["service"], "entries": rows[(page - 1) * 20 : page * 20]}
        text = _file(resources)
        rows = (json.loads(line) for line in text.splitlines() if line.strip())
        start = (args.get("page", 1) - 1) * 20
        selected = (
            _pick(r, resources["public_fields"])
            for r in rows
            if r.get("service") == resources["service"] and first <= _utc(r["timestamp"]) <= last
        )
        from itertools import islice

        return list(
            islice(
                (
                    r
                    for r in selected
                    if args.get("query", "").casefold()
                    in json.dumps(r, ensure_ascii=False).casefold()
                ),
                start,
                start + 20,
            )
        )
    record = resources[args["id"]]
    lines = _file(record).splitlines()
    start = (args.get("page", 1) - 1) * 24
    if name == "ReadCILog":
        error = next(
            (
                i
                for i, line in enumerate(lines)
                if re.search(r"\b(error|failed|fatal)\b", line, re.I)
            ),
            None,
        )
        if error is not None:
            start += max(0, error - 3)
    return {
        **_pick(record, ("commit", "run_id", "job_id")),
        "first_line": start + 1,
        "lines": [s[:500] for s in lines[start : start + 24]],
        "file_sha256": record["ref"]["sha256"],
        "more": start + 24 < len(lines),
    }


def _metrics(name, args, cfg):
    c = cfg["tracing" if name == "GetDistributedTrace" else "monitoring"]
    if name == "GetDistributedTrace":
        docs = _api(c["url"], "/api/traces/" + args["trace_id"], token_env=c.get("token_env"))[
            "data"
        ]
        spans = []
        for doc in docs:
            if doc["traceID"] != args["trace_id"]:
                continue
            for span in doc["spans"]:
                if doc["processes"][span["processID"]]["serviceName"] in c["services"]:
                    spans.append(
                        _pick(
                            span,
                            (
                                "operationName",
                                "traceID",
                                "spanID",
                                "startTime",
                                "duration",
                                "references",
                            ),
                        )
                    )
        return {"spans": spans[:30], "truncated": len(spans) > 30}
    if name == "ListAlerts":
        _require(("start" in args) == ("end" in args), "SUPPLY_BOTH_TIME_BOUNDS")
        period = _period(args) if "start" in args else None
        values = _api(c["url"], "/api/v1/alerts", token_env=c.get("token_env"))["data"]["alerts"]
        return [
            _pick(v, ("state", "activeAt", "value"))
            | {"alert": v["labels"].get("alertname"), "severity": v["labels"].get("severity")}
            for v in values
            if v["labels"].get(c["service_label"]) == c["service"]
            and (period is None or period[0] <= _utc(v["activeAt"]) <= period[1])
            and ("severity" not in args or v["labels"].get("severity") == args["severity"])
        ][:30]
    start, end = _period(args)
    expression = c["queries"][args["metric"]]
    values = _api(
        c["url"],
        "/api/v1/query_range",
        params={
            "query": expression,
            "start": start,
            "end": end,
            "step": max(1, int((end - start) / 24)),
        },
        token_env=c.get("token_env"),
    )["data"]["result"]
    return {
        "query_id": args["metric"],
        "series": [
            {"metric": _pick(r["metric"], c.get("public_labels", [])), "values": r["values"][:25]}
            for r in values[:8]
        ],
    }


def _dataset(args, cfg):
    item = cfg["datasets"][args["dataset"]]
    db = Path(item["path"])
    _no_links(db)
    _require(db.is_absolute() and db.is_file(), "DATASET_UNAVAILABLE")

    def identifier(s):
        _require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s), "INVALID_DATASET_IDENTIFIER")
        return '"' + s + '"'

    columns = item["columns"]
    _require(0 < len(columns) <= 12, "INVALID_DATASET_COLUMNS")
    where = " WHERE " + identifier(item["filter_column"]) + " = ?" if "equals" in args else ""
    statement = (
        "SELECT "
        + ",".join(map(identifier, columns))
        + " FROM "
        + identifier(item["table"])
        + where
        + " ORDER BY "
        + identifier(item["order_by"])
        + " LIMIT ? OFFSET ?"
    )
    conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=2)
    try:
        deadline = time.monotonic() + _remaining()
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("PRAGMA query_only=ON")
        table = conn.execute(
            "SELECT type FROM sqlite_schema WHERE name=?", (item["table"],)
        ).fetchone()
        _require(table == ("table",), "REGISTERED_DATASET_TABLE_REQUIRED")
        parameters = ([args["equals"]] if where else []) + [20, (args.get("page", 1) - 1) * 20]
        return [
            dict(zip(columns, [v[:256] if isinstance(v, str) else v for v in row]))
            for row in conn.execute(statement, parameters)
        ]
    finally:
        conn.close()


def _grant(cfg, approval):
    path = Path(cfg["approvals"][approval])
    _no_links(path)
    root = Path(cfg["repository_root"]).resolve()
    _require(
        path.is_absolute() and not path.resolve().is_relative_to(root),
        "APPROVAL_MUST_BE_HOST_OWNED",
    )
    raw = path.read_bytes()
    grant = json.loads(raw)
    _require(
        grant.get("schema") == "repository-external-approval.v1"
        and grant.get("decision") == "approve"
        and grant.get("approval_id") == approval
        and grant.get("reviewer") in cfg["reviewers"]
        and grant.get("repository") == cfg["github"]["repository"],
        "EXTERNAL_APPROVAL_INVALID",
    )
    return grant, path, hashlib.sha256(raw).hexdigest()


def _write(name, args, cfg, state):
    grant, path, digest = _grant(cfg, args["approval"])
    _require(
        grant["tool"] == name
        and grant["task_id"] == state.contract["task_id"]
        and grant["candidate_ref"] == state.current_candidate_ref,
        "EXTERNAL_APPROVAL_SCOPE_CHANGED",
    )
    fields = grant["payload"]
    if name == "OpenDraftPR":
        _require(
            state.current_candidate_ref
            and set(fields) == {"title", "head", "base", "body", "draft"}
            and fields["draft"] is True,
            "DRAFT_REQUIRES_REVIEWED_CANDIDATE",
        )
        candidate = state.validate_candidate(state.current_candidate_ref)
        _require(
            candidate["candidate_source_id"] == grant["candidate_source_id"]
            and all(_BRANCH.fullmatch(fields[k]) for k in ("base", "head")),
            "DRAFT_SOURCE_CHANGED",
        )
        base_sha, head_sha = grant["base_sha"], grant["head_sha"]
        _require(
            all(_SHA.fullmatch(v) for v in (base_sha, head_sha))
            and cfg["git"]["commit"] == base_sha == cfg["github"]["commit"],
            "DRAFT_INVALID_REVISION",
        )
        root = Path(cfg["repository_root"]).resolve()
        tree = _git_output(root, "ls-tree", "-r", "-z", base_sha)
        blobs = {
            name: meta.split()[2]
            for entry in tree.split("\0")
            if entry
            for meta, name in [entry.split("\t", 1)]
            if meta.split()[1] == "blob"
        }

        def blob_id(text):
            raw = text.encode("utf-8")
            return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()

        baseline = state.load(state.contract["baseline_manifest_ref"])["files"]
        _require(
            all(blobs.get(name) == blob_id(row["text"]) for name, row in baseline.items()),
            "DRAFT_BASELINE_CHANGED",
        )
        for key, sha in (("base", base_sha), ("head", head_sha)):
            _require(
                _gh(cfg, "/git/ref/heads/" + fields[key])["object"]["sha"] == sha,
                "DRAFT_BRANCH_CHANGED",
            )
        comparison = _gh(cfg, "/compare/" + base_sha + "..." + head_sha)
        observed = {
            f["filename"]: f["sha"] for f in comparison["files"] if f["status"] == "modified"
        }
        # 为什么要有它：远端分支须由维护者预先发布；模型不能借用已有批准创建包含其他代码的草稿。
        _require(
            comparison["merge_base_commit"]["sha"] == base_sha
            and len(observed) == len(comparison["files"]) < 300
            and set(observed) == set(candidate["files"]),
            "DRAFT_DIFF_CHANGED",
        )
        for file, content in candidate["files"].items():
            _require(blob_id(content) == observed[file], "DRAFT_BLOB_CHANGED")
        endpoint = "/pulls"
    elif name == "CreateIncident":
        _require(
            set(fields) == {"title", "body", "labels", "assignees"}
            and fields["assignees"]
            and fields["labels"],
            "INCIDENT_APPROVAL_INVALID",
        )
        endpoint = "/issues"
    else:
        _require(
            type(grant["issue"]) is int and grant["issue"] > 0 and set(fields) == {"body"},
            "ISSUE_UPDATE_APPROVAL_INVALID",
        )
        if name == "AttachIncidentEvidence":
            evidence = grant["evidence_ref"]
            artifact = Path(evidence["path"])
            _no_links(artifact)
            _require(
                artifact.is_absolute()
                and artifact.is_file()
                and hashlib.sha256(artifact.read_bytes()).hexdigest() == evidence["sha256"]
                and evidence["sha256"] in fields["body"],
                "INCIDENT_EVIDENCE_CHANGED",
            )
        endpoint = "/issues/" + str(grant["issue"]) + "/comments"
    ledger = path.parent / (
        ".repoforge-action-" + hashlib.sha256(args["approval"].encode()).hexdigest() + ".json"
    )
    _no_links(ledger)
    # 为什么要有它：先独占登记本次外部写入；通信丢失后保留不确定结果，不重新提交相同批准。
    with ledger.open("x", encoding="utf-8") as stream:
        json.dump({"approval_sha256": digest, "tool": name, "status": "dispatch_claimed"}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        result = _gh(cfg, endpoint, method="POST", body=fields)
        if not isinstance(result, dict) or type(result.get("id")) is not int:
            raise ExternalEffectUnconfirmedError("EXTERNAL_EFFECT_UNCONFIRMED")
        outcome = {
            "status": "submitted",
            "approval": args["approval"],
            "approval_sha256": digest,
            "result": _pick(result, ("id", "number", "html_url", "state", "draft")),
        }
        if name == "OpenDraftPR" and (
            result.get("head", {}).get("sha") != grant["head_sha"]
            or result.get("base", {}).get("sha") != grant["base_sha"]
            or result.get("draft") is not True
        ):
            outcome["status"] = "submitted_revision_unconfirmed"
        receipt = ledger.with_suffix(".result.json")
        _no_links(receipt)
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump(outcome, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if outcome["status"] != "submitted":
            raise ExternalEffectUnconfirmedError("EXTERNAL_REVISION_UNCONFIRMED")
        return outcome
    except (OSError, ValueError, httpx.HTTPError):
        # 为什么要有它：网络调用开始后，调用方须得到运行时的效果未知终态；本地批准消费记录禁止自动重发。
        raise ExternalEffectUnconfirmedError("EXTERNAL_EFFECT_UNCONFIRMED") from None


def _public_result(value, cfg):
    """Mask credential fields and registered token values before they enter model history."""
    sensitive = {
        "authorization",
        "proxyauthorization",
        "accesstoken",
        "refreshtoken",
        "apitoken",
        "apikey",
        "clientsecret",
        "password",
        "secretaccesskey",
    }
    tokens = {
        os.environ.get(section["token_env"])
        for section in (cfg.get(key, {}) for key in ("github", "monitoring", "logs", "tracing"))
        if section.get("token_env")
    }

    def mask(item):
        if isinstance(item, dict):
            return {
                key: "[REDACTED]"
                if key.casefold().replace("-", "").replace("_", "") in sensitive
                else mask(data)
                for key, data in item.items()
            }
        if isinstance(item, list):
            return [mask(data) for data in item]
        if isinstance(item, tuple):
            return [mask(data) for data in item]
        if isinstance(item, str):
            for token in tokens:
                if token:
                    item = item.replace(token, "[REDACTED]")
            return re.sub(
                r"(?i)\b((?:proxy-)?authorization:\s*(?:bearer|basic)\s+)[^\s,;]+",
                r"\1[REDACTED]",
                item,
            )
        return item

    return mask(value)


def _eligible(name, cfg, session):
    resource = cfg.get(_TOOLS[name][0])
    if not resource:
        return False
    if (
        isinstance(resource, dict)
        and resource.get("token_env")
        and not os.environ.get(resource["token_env"])
    ):
        return False
    if name == "ReadReviewComments" and not (
        cfg["github"].get("token_env") and os.environ.get(cfg["github"]["token_env"])
    ):
        return False
    if _TOOLS[name][0] == "git":
        return (Path(cfg["repository_root"]) / ".git").exists() and bool(
            _SHA.fullmatch(resource.get("commit", ""))
        )
    if name in _WRITE:
        if (
            session.is_explanation
            or not cfg.get("github")
            or not cfg.get("reviewers")
            or not os.environ.get(cfg["github"].get("token_env", ""))
        ):
            return False
        if name == "OpenDraftPR" and not cfg.get("git"):
            return False
        return bool(_approval_ids(name, cfg, session.state))
    if name == "GetCIStatus":
        return bool(_SHA.fullmatch(resource.get("commit", "")))
    if name == "QueryMetrics":
        return bool(resource.get("queries"))
    return True


def _approval_ids(name, cfg, state):
    ids = []
    for key in cfg.get("approvals", {}):
        try:
            grant, path, _digest = _grant(cfg, key)
            ledger = path.parent / (
                ".repoforge-action-" + hashlib.sha256(key.encode()).hexdigest() + ".json"
            )
            if (
                not ledger.exists()
                and grant["tool"] == name
                and grant["task_id"] == state.contract["task_id"]
                and grant["candidate_ref"] == state.current_candidate_ref
                and (name != "OpenDraftPR" or state.current_candidate_ref)
            ):
                ids.append(key)
        except (KeyError, TypeError, OSError, ValueError):
            continue
    return ids


def _schema(name, cfg, state):
    section, _, properties, required = _TOOLS[name]
    fields = dict(properties)
    if "id" in fields:
        fields["id"] = {"type": "string", "enum": sorted(cfg[section])}
    if "dataset" in fields:
        fields["dataset"] = {"type": "string", "enum": sorted(cfg["datasets"])}
    if "metric" in fields:
        fields["metric"] = {"type": "string", "enum": sorted(cfg[section]["queries"])}
    if "approval" in fields:
        fields["approval"] = {"type": "string", "enum": _approval_ids(name, cfg, state)}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": fields,
        "required": required,
    }


def external_actions(session):
    ref = session.state.contract.get("external_tools_ref")
    if not ref or session.state.contract.get("source_disclosure_ref"):
        return []
    cfg = load_registration(ref)
    result = []
    for name in cfg["allowed_tools"]:
        if not _eligible(name, cfg, session):
            continue
        schema = _schema(name, cfg, session.state)

        def prepare(args, name=name, schema=schema):
            errors = list(Draft202012Validator(schema).iter_errors(args))
            if errors:
                raise TaskActionInputError((f"Invalid {name} arguments at {errors[0].json_path}.",))
            return PreparedTaskAction(
                args, int(name not in _WRITE), session.request_version_identity()
            )

        result.append(
            TaskAgentAction(
                AgentToolDefinition(name, _TOOLS[name][1], schema),
                "upstream" if name in _WRITE else "source_read",
                prepare,
                lambda args, n=name: session._execute(n, args),
                name not in _WRITE,
            )
        )
    return result


def dispatch_external(name, args, session):
    ref = session.state.contract["external_tools_ref"]
    cfg = load_registration(ref)
    _require(
        not session.state.contract.get("source_disclosure_ref"),
        "EXTERNAL_ACCESS_OUTSIDE_TASK_SCOPE",
    )
    request = read_bound_json(session._actual_request_ref)
    offered = [t for t in request["tools"] if t["name"] == name]
    current = [
        m["content"]["current_task_state"]
        for m in request["messages"]
        if m["role"] == "user"
        and isinstance(m["content"], dict)
        and "current_task_state" in m["content"]
    ]
    _require(
        len(current) == 1
        and current[0].get("origin") == "execution_host"
        and current[0]["task_contract_ref"] == session.state.contract_ref
        and current[0]["current_revision_ref"] == session.state.current_revision_ref,
        "EXTERNAL_TOOL_REQUEST_BOUNDARY_CHANGED",
    )
    _require(
        name in cfg["allowed_tools"]
        and _eligible(name, cfg, session)
        and len(offered) == 1
        and Draft202012Validator(_schema(name, cfg, session.state)).is_valid(args),
        "EXTERNAL_TOOL_NOT_AUTHORIZED",
    )
    deadline = getattr(session.owner, "deadline", None)
    slot = _DEADLINE.set(
        min(time.monotonic() + 12, deadline) if deadline is not None else time.monotonic() + 12
    )
    try:
        if name in _WRITE:
            value = _write(name, args, cfg, session.state)
        elif _TOOLS[name][0] == "github":
            value = _github(name, args, cfg)
        elif _TOOLS[name][0] == "git":
            value = _git(name, args, cfg)
        elif name in {"QueryMetrics", "ListAlerts", "GetDistributedTrace"}:
            value = _metrics(name, args, cfg)
        elif name == "QueryReadOnlyDataset":
            value = _dataset(args, cfg)
        else:
            value = _local_data(name, args, cfg)
        value = _public_result(value, cfg)
        if len(json.dumps(value, ensure_ascii=False).encode()) > 16384:
            value = {
                "status": "result_too_large",
                "message": "Narrow the selection or read a smaller page.",
            }
        return {"registration_sha256": ref["sha256"], "tool": name, "data": value}
    except (
        KeyError,
        ValueError,
        TypeError,
        UnicodeError,
        sqlite3.Error,
        OSError,
        httpx.HTTPError,
        subprocess.SubprocessError,
    ) as error:
        reason = str(error)
        return {
            "registration_sha256": ref["sha256"],
            "tool": name,
            "status": "unavailable",
            "reason": reason
            if re.fullmatch(r"[A-Z][A-Z_0-9]{2,90}", reason)
            else type(error).__name__,
        }
    finally:
        _DEADLINE.reset(slot)
