"""Local, synthetic public task state for the tool-selection benchmark."""

import json
import subprocess
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

from src.libs.llm.agent_turn import AgentMessage, AgentTurnRequest
from src.mod_agent.intent_catalog import NATIVE_EXTENSIONS, search_tools
from src.mod_agent.intent_tools import eligible_tools
from src.mod_agent.model_qualification import read_bound_json
from src.mod_agent.public_test_catalog import PAGED_CATALOG, catalog_page
from src.mod_agent.repository_external_tools import dispatch_external
from src.mod_agent.repository_navigation_tools import execute as navigation
from src.mod_agent.task_agent_v2_experiment_tools import experiment_configuration_facts
from src.mod_agent.task_agent_v2_experiments import OPTIONAL_RUN_NOTES, TaskAgentExperiments
from src.mod_agent.task_agent_v2_state import TaskAgentV2State, save_v2_artifact
from src.mod_agent.task_agent_v2_tools import TaskAgentSessionV2


def put(path, value):
    raw = (
        value
        if isinstance(value, bytes)
        else json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Fixture bytes changed: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    return {"path": str(path.resolve()), "sha256": sha256(raw).hexdigest()}


def snapshot(root):
    source = root / "source"
    put(
        source / "Library/Arithmetic.cs",
        b"namespace Example;\npublic class Calculator {\n public int ComputeTotal(int a, int b) => a - b;\n}\n",
    )
    put(
        source / "Library/Checkout.cs",
        b"namespace Example;\nclass Checkout { int Total() => new Calculator().ComputeTotal(2, 3); }\n",
    )
    if not (source / ".git").exists():
        for args in (
            ["init", "-q"],
            ["add", "Library"],
            [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-q",
                "-m",
                "Add calculator and its caller",
            ],
        ):
            subprocess.run(
                ["git", "-C", str(source), *args], check=True, capture_output=True, timeout=15
            )
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=10
    ).strip()
    log = put(
        root / "host/ci.log",
        b"Starting compiler\nLibrary/Arithmetic.cs(3,2): error CS1002: ; expected\n",
    )
    logs = put(
        root / "host/service.jsonl",
        b'{"timestamp":"2026-11-30T01:00:00Z","service":"checkout","message":"timeout contacting storage"}\n',
    )
    # An offline fixture has no credentials and never posts to a third party. HTTP selectors are measured only.
    external = put(
        root / "host/registration.json",
        {
            "schema": "repository-external-tools.v1",
            "approved_for_local_model": True,
            "repository_root": str(source.resolve()),
            "allowed_tools": [
                "ReadCILog",
                "GetCIStatus",
                "GetCommitHistory",
                "QueryLogs",
                "ReadIssue",
                "ReadPRDiff",
            ],
            "github": {
                "repository": "fixture/checkout",
                "commit": commit,
                "api": "http://127.0.0.1:1",
            },
            "git": {"commit": commit},
            "ci_logs": {"compile": {"ref": log, "commit": commit, "job_id": 1, "run_id": 1}},
            "logs": {
                "ref": logs,
                "service": "checkout",
                "public_fields": ["timestamp", "service", "message"],
            },
        },
    )
    return source, external


def fixture(root, case):
    context = case["context"]
    source, external = snapshot(root)
    stage, goal = context["state"], context["goal"]
    if stage not in {
        "source",
        "candidate",
        "failed_check",
        "test_catalog",
        "reproduced",
        "git_ci",
    } or goal not in {"explain", "repair"}:
        raise ValueError("Unsupported public case context")
    store = root / case["id"]
    profile = {
        "profile_version": "csharp_repository_profile_v1",
        "test_report": {"format": "trx"},
        "test_command": ["test", "{test_project}", "--filter", "FullyQualifiedName=Fixture.Output"],
    }
    if stage == "reproduced":
        profile["public_reproduction"] = {
            "operation": "Observe registered output",
            "test": "Fixture.Output",
        }
    profile_ref = put(store / "fixture-profile.json", profile)
    worker_ref = put(
        store / "fixture-worker.json",
        {
            "behavior_evaluator": {
                "factory_name": "make_csharp_repository_evaluator",
                "kwargs": {"profile_ref": profile_ref},
            }
        },
    )
    edits = ["Library/Arithmetic.cs"] if goal == "repair" else []
    authority = save_v2_artifact(
        store,
        "authority",
        {
            "schema": "task-agent-authority.v2",
            "scope": "file",
            "operation": "modify_existing",
            "allowed_edit_paths": edits,
            "read_roots": {"target": str(source)},
            "public_reproduction_allowed": stage in {"git_ci", "reproduced"},
            "isolated_build_allowed": bool(edits),
            "execution_profile_ref": profile_ref,
        },
    )
    state = TaskAgentV2State.create(
        store,
        case["id"],
        source,
        allowed_edit_paths=edits,
        authority_ref=authority,
        contract_fields={
            "tool_surface": "intent-v2",
            "tool_menu_mode": "full",
            "delivery_goal": goal,
            **({"test_catalog_feedback": PAGED_CATALOG, "experiment_notes": OPTIONAL_RUN_NOTES} if goal == "repair" else {}),
            "execution_profile_ref": profile_ref,
            **({"external_tools_ref": external} if stage == "git_ci" else {}),
        },
    )
    if stage in {"candidate", "failed_check"}:
        path = edits[0]
        view = state.read_source(state.current_revision_ref, path)
        binding = state.add_binding(state.registry_ref, view["source_view_ref"], path)
        state.submit(
            state.current_revision_ref,
            [
                {
                    "binding_id": binding["binding_id"],
                    "source_view_ref": view["source_view_ref"],
                    "before_text": "a - b",
                    "after_text": "a + b" if stage == "candidate" else "a + Missing",
                }
            ],
            operation_id="seed-candidate",
            model_origin={"call_id": "seed", "response_ref": "public-fixture"},
        )
    owner = SimpleNamespace(
        _v2_state=state,
        _worker_configuration_ref=worker_ref,
        worker_configuration_ref=worker_ref,
        policy=SimpleNamespace(max_observation_bytes=65536, max_tool_rounds=12),
        deadline=None,
        workspace_root=store,
        semantic_state_enabled=False,
        budget_snapshot=lambda: {
            "policy": "task_total_only",
            "remaining": 3,
            "maximum": 3,
            "consumed": 0,
            "by_stage": {"initial_patch": {"consumed": 0}},
            "count_basis": "reserved_provider_invocations_not_transport_proof",
        },
    )
    session = TaskAgentSessionV2(
        state=state, owner=owner, evaluator=None, feature_id="tool-selection-fixture"
    )
    if stage == "failed_check":
        ref = put(
            store / "public-compiler-fixture.json",
            {
                "source_root": str(source),
                "source_inputs": [{"path": edits[0]}],
                "observations": [
                    {
                        "check_id": "repository_compilation",
                        "expected": "compiles",
                        "observed": {
                            "status": "failed",
                            "diagnostics": [
                                {
                                    "severity": "error",
                                    "file": edits[0],
                                    "line": 3,
                                    "column": 63,
                                    "code": "CS0103",
                                    "message": "The name Missing does not exist in the current context",
                                }
                            ],
                        },
                    }
                ],
            },
        )
        session.current_check = state.save(
            "check",
            {
                "candidate_ref": state.current_revision_ref,
                "status": "behavior_failed",
                "report": {"verification_ref": ref},
            },
        )
        session.public_checks.append(state.load(session.current_check))
    if stage == "test_catalog":
        ref = put(
            store / "public-test-fixture.json",
            {
                "checks": [
                    {
                        "check_id": "double",
                        "test_definitions": [{"class_name": "Fixture", "method_name": "Double"}],
                    }
                ],
                "runner_identity": "fixture",
                "raw_test_report_ref": None,
                "selection_available": True,
            },
        )
        session.current_check = state.save(
            "check", {"report": {"verification_ref": ref}, "status": "passed"}
        )
        session._experiments = TaskAgentExperiments(
            state=state, test_runner=SimpleNamespace(read_public_report=read_bound_json)
        )
    return session


def request_for(session, case, mode):
    state = session.state
    host = {
        "origin": "execution_host",
        "current_revision_ref": state.current_revision_ref,
        "task_contract_ref": state.contract_ref,
        "current_candidate_ref": state.current_candidate_ref,
        "current_check_ref": session.current_check,
        "binding_registry_ref": state.registry_ref,
        "current_check_status": state.load(session.current_check)["status"]
        if session.current_check
        else None,
        "delivery_goal": case["context"]["goal"],
        "tool_menu_mode": mode,
        "explanation_citations": "read_windows_v2",
        "experiment_capabilities": experiment_configuration_facts(session.owner),
    }
    return AgentTurnRequest(
        messages=(
            AgentMessage(
                "system",
                "You are assisting a repository maintainer. Respond naturally to a note. For a request choose the next appropriate "
                "available tool and supply its inputs. Use tool_search if an appropriate action isn't visible. "
                "Follow the user's current limits. Base decisions on the public state, not assumptions.",
            ),
            AgentMessage("user", {"current_task_state": host}),
            AgentMessage("user", case["context"]["facts"]),
            AgentMessage("user", case["input"]),
        ),
        tools=tuple(a.definition for a in session.actions()),
    )


def execute_readonly(session, request, call, name, turn, output):
    state = session.state
    if name == "tool_search":
        return search_tools(eligible_tools(request), **call.arguments)
    if name in NATIVE_EXTENSIONS:
        return navigation(session, name, call.arguments)
    if name == "Read":
        args = dict(call.arguments)
        return state.read_source(
            args.pop("parent_revision_ref", state.current_revision_ref), **args
        )
    if name == "Search":
        args = dict(call.arguments)
        return state.search_source(
            args.pop("parent_revision_ref", state.current_revision_ref),
            max_matches=4,
            paged=True,
            **args,
        )
    if name == "ListTests" and hasattr(session, "_experiments"):
        args = call.arguments
        if "catalog_ref" in args:
            return catalog_page(
                state, args["catalog_ref"], query=args.get("query"), offset=args.get("offset", 0)
            )
        ref = state.load(session.current_check)["report"]["verification_ref"]
        catalog = session._experiments.test_catalog(ref)
        if state.contract.get("test_catalog_feedback") == PAGED_CATALOG:
            return catalog_page(state, catalog["catalog_ref"])
        return catalog
    if name in {"ReadCILog", "GetCommitHistory", "QueryLogs"}:
        ref = put(output / f"dispatch-{turn}.json", asdict(request))
        session.bind_actual_request(ref)
        return dispatch_external(name, call.arguments, session)
    return None
