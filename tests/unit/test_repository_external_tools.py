"""Registered connectors run against local Git, SQLite, files, and controlled HTTP responses."""

import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src.mod_agent import repository_external_tools as ext


def _ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return _ref(path)


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def environment(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "Example.cs").write_bytes(b"first\nsecond\n")
    (repo / "Library").mkdir()
    (repo / "Library/Version.cs").write_bytes(b"v1\n")
    _git(repo, "-c", "core.autocrlf=false", "add", "--", "Example.cs", "Library/Version.cs")
    _git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "initial two lines",
    )
    sha = _git(repo, "rev-parse", "HEAD")
    runbook = tmp_path / "runbook.md"
    runbook.write_text("restore queue\ncheck job state", encoding="utf-8")
    logfile = tmp_path / "log.jsonl"
    logfile.write_text(
        json.dumps(
            {
                "service": "backend",
                "timestamp": "2026-01-01T00:05:00Z",
                "message": "job failed",
                "private": "not returned",
            }
        )
        + "\n"
    )
    ci = tmp_path / "ci.log"
    ci.write_text("build beginning\nerror CS1234 in Example.cs\n", encoding="utf-8")
    db = tmp_path / "work.sqlite"
    with sqlite3.connect(db) as connection:
        connection.executescript(
            "CREATE TABLE jobs(id INTEGER,status TEXT,notes TEXT); INSERT INTO jobs VALUES(1,'failed','private');"
        )
    candidate = "v2/candidate/test.json"
    state = SimpleNamespace(
        contract_ref="contract",
        current_revision_ref=candidate,
        current_candidate_ref=candidate,
        contract={
            "task_id": "task001",
            "authority_ref": "authority",
            "baseline_manifest_ref": "baseline",
        },
        load=lambda ref: (
            {"files": {"Example.cs": {"text": "first\nsecond\n"}}}
            if ref == "baseline"
            else {"public_reproduction_allowed": True}
        ),
        validate_candidate=lambda _r: {
            "candidate_source_id": "candidate-id",
            "files": {"Example.cs": "fixed\nsecond\n"},
        },
    )
    grants = {}
    permissions = {
        "OpenDraftPR": {
            "title": "Review fix",
            "head": "reviewed",
            "base": "main",
            "body": "evidence",
            "draft": True,
        },
        "PostIssueUpdate": {"body": "reviewed result"},
        "CreateIncident": {
            "title": "CI failure",
            "body": "real build failed",
            "labels": ["incident"],
            "assignees": ["operator"],
        },
        "AttachIncidentEvidence": {"body": "bound CI evidence " + _ref(ci)["sha256"]},
    }
    for tool, payload in permissions.items():
        path = tmp_path / (tool + ".json")
        _save(
            path,
            {
                "schema": "repository-external-approval.v1",
                "decision": "approve",
                "approval_id": tool,
                "tool": tool,
                "reviewer": "operator",
                "repository": "team/repo",
                "task_id": "task001",
                "candidate_ref": candidate,
                "payload": payload,
                "issue": 3,
                "base_sha": sha,
                "head_sha": "b" * 40,
                "candidate_source_id": "candidate-id",
                "evidence_ref": _ref(ci),
            },
        )
        grants[tool] = str(path)
    gh = {"repository": "team/repo", "commit": sha, "token_env": "BOUND_REPO_TOKEN"}
    monkeypatch.setenv("BOUND_REPO_TOKEN", "controlled-test-credential")
    exported = {"run_id": 5, "job_id": 7, "commit": sha, "ref": _ref(ci)}
    cfg = {
        "schema": "repository-external-tools.v1",
        "approved_for_local_model": True,
        "repository_root": str(repo),
        "allowed_tools": sorted(ext.EXTERNAL_TOOL_NAMES),
        "github": gh,
        "git": {"commit": sha},
        "approvals": grants,
        "reviewers": ["operator"],
        "ci_logs": {"build": exported},
        "ci_artifacts": {"build": exported},
        "logs": {
            "ref": _ref(logfile),
            "service": "backend",
            "public_fields": ["message", "timestamp"],
        },
        "runbooks": {"recovery": {"ref": _ref(runbook)}},
        "service_catalog": {
            "ref": _save(
                tmp_path / "owners.json",
                {"backend": {"owner": "platform", "dependencies": ["queue"], "not_returned": 1}},
            )
        },
        "monitoring": {
            "url": "http://127.0.0.1:9999",
            "service_label": "service",
            "service": "backend",
            "queries": {"jobs": "sum(completed_jobs)"},
        },
        "tracing": {"url": "http://127.0.0.1:9999", "services": ["backend"]},
        "datasets": {
            "jobs": {
                "path": str(db),
                "table": "jobs",
                "columns": ["id", "status"],
                "order_by": "id",
                "filter_column": "status",
            }
        },
    }
    state.contract["external_tools_ref"] = _save(tmp_path / "connectors.json", cfg)
    session = SimpleNamespace(
        state=state,
        is_explanation=False,
        owner=SimpleNamespace(deadline=None),
        request_version_identity=lambda: "version",
    )
    session._execute = lambda name, args: ext.dispatch_external(name, args, session)
    actions = {a.definition.name: a for a in ext.external_actions(session)}
    session._actual_request_ref = _save(
        tmp_path / "request.json",
        {
            "tools": [{"name": n} for n in actions],
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "current_task_state": {
                            "origin": "execution_host",
                            "task_contract_ref": "contract",
                            "current_revision_ref": candidate,
                        }
                    },
                }
            ],
        },
    )
    return cfg, session, actions


def _run(actions, name, **arguments):
    action = actions[name]
    return action.execute(action.prepare(arguments).value)


def test_credentials_and_uncertain_external_effects_are_not_replayed(environment, monkeypatch):
    cfg, session, actions = environment
    masked = ext._public_result(
        {
            "access_token": "outside",
            "body": "Authorization: Bearer not-for-model",
            "nested": [("controlled-test-credential",)],
        },
        cfg,
    )
    assert "outside" not in str(masked) and "not-for-model" not in str(masked)
    assert "controlled-test-credential" not in str(masked)
    count = []

    def broken(*args, **kwargs):
        count.append(kwargs["method"])
        raise httpx.ReadTimeout("effect not confirmed")

    monkeypatch.setattr(ext, "_gh", broken)
    with pytest.raises(ext.ExternalEffectUnconfirmedError):
        _run(actions, "PostIssueUpdate", approval="PostIssueUpdate")
    assert "PostIssueUpdate" not in {a.definition.name for a in ext.external_actions(session)}
    assert count == ["POST"]


def test_local_tools_use_the_pinned_objects_and_read_only_dataset(environment):
    cfg, session, actions = environment
    assert set(actions) == ext.EXTERNAL_TOOL_NAMES and len(actions) == 22
    assert (
        "initial two lines" in _run(actions, "GetCommitHistory", path="Example.cs")["data"]["text"]
    )
    assert (
        "second" in _run(actions, "BlameLines", path="Example.cs", start=2, count=1)["data"]["text"]
    )
    for options in ({}, {"path": "."}, {"path": "Library/"}, {"path": "Library\\"}):
        history = _run(actions, "GetCommitHistory", **options)["data"]
        assert "initial two lines" in history["text"] and history["commit"] == cfg["git"]["commit"]
    for path in ("../outside", "Library/../", "C:/private", "/root", ".git/config"):
        assert _run(actions, "GetCommitHistory", path=path)["status"] == "unavailable"
    filtered = _run(actions, "GetCommitHistory", symbol="first")["data"]
    assert (
        filtered["scope"] == "changed_lines_containing_identifier"
        and "initial two lines" in filtered["text"]
    )
    assert _run(actions, "GetCommitHistory", path="Library/", symbol="first")["data"]["text"] == ""
    assert _run(actions, "GetCommitHistory", symbol="fir")["data"]["text"] == ""
    assert _run(actions, "BlameLines", path=".", start=1)["status"] == "unavailable"
    assert "error CS1234" in " ".join(_run(actions, "ReadCILog", id="build")["data"]["lines"])
    assert _run(actions, "ReadCIArtifact", id="build")["data"]["commit"] == cfg["git"]["commit"]
    assert _run(actions, "ReadRunbook", id="recovery")["data"]["lines"][0] == "restore queue"
    assert _run(actions, "LookupServiceOwner", service="backend")["data"] == {
        "owner": "platform",
        "dependencies": ["queue"],
    }
    assert _run(actions, "QueryReadOnlyDataset", dataset="jobs", equals="failed")["data"] == [
        {"id": 1, "status": "failed"}
    ]
    assert _run(actions, "QueryReadOnlyDataset", dataset="jobs", equals="' OR 1=1 --")["data"] == []
    assert _run(actions, "QueryLogs", start="2026-01-01T00:00:00Z", end="2026-01-01T00:10:00Z")[
        "data"
    ] == [{"message": "job failed", "timestamp": "2026-01-01T00:05:00Z"}]
    assert (
        _run(actions, "QueryLogs", start="2026-01-01T00:00:00Z", end="2026-02-01T00:10:00Z")[
            "status"
        ]
        == "unavailable"
    )
    Path(cfg["ci_logs"]["build"]["ref"]["path"]).write_text("stale")
    assert _run(actions, "ReadCILog", id="build")["reason"] == "REGISTERED_FILE_CHANGED"
    session.is_explanation = True
    assert ext._WRITE.isdisjoint(a.definition.name for a in ext.external_actions(session))
    worker = {"external_tools_ref": session.state.contract["external_tools_ref"]}
    assert (
        ext.permitted_registration(
            worker, explaining=True, user_request="只读源码，不运行命令。", local_model=True
        )
        is None
    )
    assert (
        ext.permitted_registration(
            worker, explaining=True, user_request="Check the registered runbook.", local_model=True
        )
        == worker["external_tools_ref"]
    )


def test_controlled_http_calls_and_one_shot_approvals(environment, monkeypatch):
    cfg, session, actions = environment
    calls = []
    sha = cfg["git"]["commit"]
    head = "b" * 40
    raw = b"fixed\nsecond\n"
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    pr = {
        "id": 6,
        "head": {"sha": head},
        "base": {"sha": sha},
        "number": 6,
        "state": "open",
        "draft": True,
    }
    trace = "a" * 32

    def handler(req):
        calls.append(req)
        path = req.url.path
        if path.startswith("/repos/"):
            assert req.headers["authorization"] == "Bearer controlled-test-credential"
        routes = {
            "/issues": [
                {"number": 3, "title": "export failure", "body": "details", "state": "open"}
            ],
            "/issues/3": {"number": 3, "title": "export failure", "comments": 0},
            "/pulls/6": pr,
            "/pulls/6/files": [
                {"filename": "Example.cs", "patch": "x" * 2500 + "+fixed", "sha": blob}
            ],
            "/actions/runs": {
                "workflow_runs": [
                    {"id": 5, "head_sha": sha, "status": "completed", "conclusion": "failure"}
                ]
            },
            "/deployments": [{"id": 9, "sha": sha, "environment": "test"}],
            "/git/ref/heads/main": {"object": {"sha": sha}},
            "/git/ref/heads/reviewed": {"object": {"sha": head}},
            "/compare/" + sha + "..." + head: {
                "merge_base_commit": {"sha": sha},
                "files": [{"status": "modified", "filename": "Example.cs", "sha": blob}],
            },
        }
        if path.startswith("/repos/team/repo/") and req.method == "GET":
            result = routes[path.removeprefix("/repos/team/repo")]
        elif req.method == "POST" and path == "/graphql":
            result = {
                "data": {
                    "repository": {
                        "pullRequest": {
                            "headRefOid": head,
                            "reviewThreads": {
                                "pageInfo": {"hasNextPage": False},
                                "nodes": [
                                    {
                                        "isResolved": True,
                                        "path": "Example.cs",
                                        "line": 1,
                                        "comments": {"nodes": [{"body": "done"}]},
                                    }
                                ],
                            },
                        }
                    }
                }
            }
        elif req.method == "POST":
            body = json.loads(req.content)
            assert body["body"] in {
                "evidence",
                "reviewed result",
                "real build failed",
                "bound CI evidence " + cfg["ci_logs"]["build"]["ref"]["sha256"],
            }
            result = pr if path.endswith("/pulls") else {"id": 101, "number": 3}
        elif path == "/api/v1/alerts":
            result = {
                "data": {
                    "alerts": [
                        {
                            "state": "firing",
                            "labels": {
                                "service": "backend",
                                "alertname": "lag",
                                "severity": "warning",
                            },
                        }
                    ]
                }
            }
        elif path == "/api/v1/query_range":
            assert req.url.params["query"] == "sum(completed_jobs)"
            result = {"data": {"result": [{"metric": {}, "values": [[1, "3"]]}]}}
        elif path == "/api/traces/" + trace:
            result = {
                "data": [
                    {
                        "traceID": trace,
                        "processes": {"one": {"serviceName": "backend"}},
                        "spans": [{"processID": "one", "operationName": "submit", "duration": 13}],
                    }
                ]
            }
        else:
            raise AssertionError((path, req.method))
        return httpx.Response(200, json=result)

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(handler))
    )
    for name, args in (
        ("SearchIssues", {"query": "export", "label": "bug"}),
        ("ReadIssue", {"issue": 3}),
        ("ReadPullRequest", {"pr": 6}),
        ("ReadPRDiff", {"pr": 6, "head": head}),
        ("ReadReviewComments", {"pr": 6, "head": head}),
        ("GetCIStatus", {}),
        ("ListAlerts", {"severity": "warning"}),
        (
            "QueryMetrics",
            {"metric": "jobs", "start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:10:00Z"},
        ),
        ("GetDistributedTrace", {"trace_id": trace}),
        ("GetDeploymentHistory", {}),
    ):
        assert _run(actions, name, **args)["data"], name
    assert any(r.url.params.get("labels") == "bug" for r in calls)
    page = _run(actions, "ReadPRDiff", pr=6, head=head, file="Example.cs", patch_page=2)["data"][
        "items"
    ]
    assert page[0]["patch"] == "+fixed" and page[0]["more_patch"] is False
    assert (
        _run(actions, "ReadPRDiff", pr=6, head="0" * 40)["reason"]
        == "PULL_REQUEST_REVISION_CHANGED"
    )
    for name in ext._WRITE:
        assert _run(actions, name, approval=name)["data"]["status"] == "submitted", name
    assert ext._WRITE.isdisjoint(a.definition.name for a in ext.external_actions(session))
    with pytest.raises(ValueError, match="NOT_AUTHORIZED"):
        _run(actions, "PostIssueUpdate", approval="PostIssueUpdate")
    assert len([r for r in calls if r.method == "POST" and r.url.path != "/graphql"]) == 4
