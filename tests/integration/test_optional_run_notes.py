import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from src.libs.llm.agent_turn import AgentToolDefinition, AgentToolResult
from src.mod_agent import task_agent_v2_experiment_tools as adapters
from src.mod_agent.domain.csharp_repository_backend import CSharpRepositoryProfile
from src.mod_agent.domain.full_project_compilation import _ref
from src.mod_agent.intent_tools import IntentToolError, eligible_tools
from src.mod_agent.task_agent_v2_experiments import _source
from tests.unit import test_navigation_task_run_entry as cli_fixture
from tests.unit.test_intent_tools import call, setup_request
from tests.unit.test_navigation_task_run_entry import repository_workspace as repository_workspace
from tests.unit.test_task_agent_v2_experiments import ControlledTests


@pytest.mark.parametrize("mode", ["full", "on_demand"])
def test_optional_notes_do_not_change_old_catalog_or_enable_unregistered_runs(tmp_path, mode):
    _, request, _ = setup_request(tmp_path)
    current = next(
        m.content["current_task_state"]
        for m in request.messages
        if isinstance(m.content, dict) and "current_task_state" in m.content
    )
    current.update(
        tool_menu_mode=mode,
        experiment_capabilities={
            "registered_tests": {"status": "configured"},
            "probe_execution": {"status": "qualification_required"},
        },
    )
    known = (
        AgentToolResult(
            "c",
            "test_catalog",
            {
                "execution": "executed",
                "value": {"selection_available": True, "catalog_ref": "catalog"},
            },
        ),
        AgentToolResult(
            "p",
            "probe_submit",
            {
                "execution": "executed",
                "value": {
                    "probe_artifact_ref": "probe",
                    "source_revision_ref": current["current_revision_ref"],
                },
            },
        ),
    )
    old = replace(request, tool_results=(*request.tool_results, *known))
    assert not {"RunProbe", "RunSelectedTests"} & {t.name for t in eligible_tools(request)}
    for t in eligible_tools(old):
        if t.name in {"RunProbe", "RunSelectedTests"}:
            assert {"why", "expect"} <= set(t.parameters["required"])
    assert {"RunProbe", "RunSelectedTests"} <= {t.name for t in eligible_tools(old)}
    modern = []
    for tool in request.tools:
        if tool.name == "experiment_run":
            args = deepcopy(tool.parameters)
            args["required"] = [
                k for k in args["required"] if k not in {"hypothesis", "expected_observation"}
            ]
            tool = AgentToolDefinition(tool.name, tool.description, args)
        modern.append(tool)
    new = replace(old, tools=tuple(modern))
    menus = {t.name: t.parameters for t in eligible_tools(new)}
    assert menus["RunProbe"]["required"] == ["probe"] and menus["RunSelectedTests"]["required"] == [
        "catalog",
        "tests",
    ]
    for name, valid, cross in (
        ("RunProbe", {"probe": "p"}, {"tests": ["x"]}),
        ("RunSelectedTests", {"catalog": "c", "tests": ["id"]}, {"probe": "p"}),
    ):
        schema = Draft202012Validator(menus[name])
        assert schema.is_valid(valid)
        for args in ({}, {**valid, **cross}, {**valid, "expect": ""}, {**valid, "why": 17}):
            assert not schema.is_valid(args)
        if mode == "full":
            with pytest.raises(IntentToolError):
                call(old, name, **valid)
            with pytest.raises(IntentToolError):
                call(new, name, **{**valid, **cross})
            assert "hypothesis" not in call(new, name, **valid).arguments
            assert (
                call(new, name, **valid, why="Check this case").arguments["hypothesis"]
                == "Check this case"
            )


def test_normal_cli_minimal_selections_use_registered_notes_and_dispatch_once(
    repository_workspace, monkeypatch
):
    old_profile = cli_fixture._profile

    def registered(root):
        profile, source = old_profile(root)
        path = Path(profile.reference["path"])
        data = {
            **profile.data,
            "probe_runner": {
                "kind": "docker_sdk_project_v1",
                "image": "mcr.microsoft.com/dotnet/sdk@sha256:" + "a" * 64,
                "sdk_version": "8.0.100",
                "target_framework": "net8.0",
                "project_path": "Library/Library.csproj",
            },
        }
        path.write_text(json.dumps(data), encoding="utf-8")
        return CSharpRepositoryProfile(_ref(path)), source

    monkeypatch.setattr(cli_fixture, "_profile", registered)
    native = adapters._experiments
    tests = ControlledTests()
    probes = []

    def engines(session):
        engine = native(session)
        if engine.test_runner is tests:
            return engine
        tests.backend = engine.test_runner.backend
        engine.test_runner = tests
        cap = {
            "status": "qualified",
            "profile_ref": engine.probe_profile_ref,
            "execution_kind": "controlled",
            "runner_identity": {"kind": "controlled"},
            "boundaries": {"filesystem": "isolated", "network": "denied", "process": "isolated"},
        }
        cap["evidence_refs"] = [session.state.save("probe-qualification", cap)]

        def probe(**kw):
            probes.append(kw["operation_id"])
            ref, identity, _ = _source(session.state, kw["source_revision_ref"])
            return {
                "execution_origin": "executed",
                "execution_kind": "controlled",
                "source_revision_ref": ref,
                "source_identity": identity,
                "runner_identity": cap["runner_identity"],
                "exit_code": 0,
                "logs_ref": session.state.save("probe-logs", {"message": "controlled"}),
            }

        engine.probe_runner = SimpleNamespace(
            verify_capability=lambda _: deepcopy(cap), run_probe=probe
        )
        return engine

    monkeypatch.setattr(adapters, "_experiments", engines)
    saved = {}

    def choose(turn, current, last):
        if turn == 1:
            return "DiscoverTests", {}
        if turn == 2:
            saved["catalog"] = last["catalog_ref"]
            return "RunSelectedTests", {
                "catalog": saved["catalog"],
                "tests": [last["entries"][0]["test_id"]],
            }
        if turn == 3:
            assert (
                last["executed"] and last["status"] == "completed" and not last["grants_acceptance"]
            )
            return "PrepareProbe", {
                "files": [{"relative_path": "Program.cs", "content": "Console.WriteLine(3);"}],
                "why": "Inspect the result",
                "expect": "Three appears",
            }
        if turn == 4:
            saved["probe"] = last["probe_artifact_ref"]
            return "RunProbe", {"probe": saved["probe"]}
        if turn == 5:
            assert last["executed"] and not last["grants_acceptance"]
            return "RunProbe", {"probe": saved["probe"], "why": "Observe again"}
        if turn == 6:
            assert last["executed"] and not last["grants_acceptance"]
            return "RunSelectedTests", {"catalog": saved["catalog"], "tests": ["not-registered"]}
        if turn == 7:
            assert last["status"] == "rejected" and last["reason"] == "UNREGISTERED_TEST_ID"
            return "Read", {"path": "Library/Arithmetic.cs"}
        if turn == 8:
            return "Edit", {
                "path": "Library/Arithmetic.cs",
                "start_line": 1,
                "end_line": 1,
                "text": "public static class Arithmetic { public static int Double(int value) => value * 2; }",
            }
        if turn == 9:
            return "Check", {}
        assert turn == 10 and last["status"] == "passed"
        return "RequestReview", {}

    result, requests = cli_fixture.controlled_entry(
        repository_workspace,
        monkeypatch,
        next_action=choose,
        tool_menu_mode="full",
        tool_surface="intent-v2",
    )
    assert result.status == "awaiting_delivery"
    assert len(requests) == 10 and len(tests.calls) == 1 and len(probes) == 2
    test_args = next(
        t["function"]["parameters"]
        for t in requests[1]["tools"]
        if t["function"]["name"] == "RunSelectedTests"
    )
    assert not Draft202012Validator(test_args).is_valid(
        {"catalog": saved["catalog"], "tests": ["T"], "why": "   "}
    )
    records = [
        json.loads(f.read_bytes())
        for f in (repository_workspace / "runs" / result.run_id).glob(
            "a/v2/experiment-hypothesis/*.json"
        )
    ]
    assert len(records) == 3
    (registered,) = (v for v in records if v["arguments"]["kind"] == "registered_test")
    assert all(f["origin"] == "execution_host" for f in registered["notes"].values())
    assert (
        "hypothesis" not in registered["arguments"]
        and "expected_observation" not in registered["arguments"]
    )
    prepared, override = sorted(
        (v for v in records if v["arguments"]["kind"] == "temporary_probe"),
        key=lambda x: "hypothesis" in x["arguments"],
    )
    assert prepared["notes"]["hypothesis"] == {
        "origin": "prepared_probe",
        "probe_artifact_ref": saved["probe"],
        "field": "rationale",
        "value": "Inspect the result",
    }
    assert override["notes"]["hypothesis"] == {"origin": "model_call", "value": "Observe again"}
    assert (
        override["notes"]["expected_observation"]
        == prepared["notes"]["expected_observation"]
        == {
            "origin": "prepared_probe",
            "probe_artifact_ref": saved["probe"],
            "field": "expected_observation",
            "value": "Three appears",
        }
    )
