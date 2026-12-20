from src.mod_agent.evaluation.tool_postconditions import (
    derive_postconditions,
    record_host_rejections,
)


def test_observation_needs_the_requested_symbol_at_the_returned_revision_and_line():
    files = {"src/A.cs": "class Calculator {}\nclass Client { var a = service.ComputeTotal(1); }"}
    result = {
        "version": "v1",
        "matches": [{"path": "src/A.cs", "line": 2, "text": files["src/A.cs"].splitlines()[1]}],
    }
    call = {
        "name": "FindReferences",
        "args": {"symbol": "ComputeTotal"},
        "result": result,
        "executed": True,
    }
    observation = {"status": "observed", "calls": [call]}
    assert derive_postconditions(observation, "Find callers of ComputeTotal", files, "v1") == {
        "references_found": True
    }
    assert derive_postconditions(observation, "Find callers of ComputeTotal", files, "v2") is None
    result["matches"][0]["text"] = "The user could read the actual source later."
    assert derive_postconditions(observation, "Find callers of ComputeTotal", files, "v1") == {
        "references_found": False
    }
    call["executed"] = False
    assert derive_postconditions(observation, "Find callers of ComputeTotal", files, "v1") is None


def test_schema_and_execution_are_separate_for_a_rejected_path():
    call = {
        "name": "GetCommitHistory",
        "schema_valid": True,
        "executed": False,
        "result": {"status": "unavailable", "reason": "UNSAFE_GIT_PATH"},
    }
    observation = {"status": "observed", "calls": [call]}
    record_host_rejections(observation)
    assert call["schema_valid"] and call["host_rejection"] == "UNSAFE_GIT_PATH"
    assert derive_postconditions(observation, "Read history", {}, "v1") is None
    assert derive_postconditions({"status": "answered", "calls": []}, "Just a note", {}, "v1") == {
        "repository_operations": 0
    }


def test_selection_fixture_emits_bound_public_catalog_page(tmp_path):
    from types import SimpleNamespace

    from src.mod_agent.evaluation.tool_menu_fixture import execute_readonly, fixture, request_for

    case = {
        "id": "page",
        "input": "List available tests",
        "context": {
            "goal": "repair",
            "state": "test_catalog",
            "facts": "A public check was recorded.",
        },
    }
    session = fixture(tmp_path / "fixture", case)
    request = request_for(session, case, "full")
    from src.mod_agent.intent_tools import public_tools

    tool = next(t for t in public_tools(request) if t.name == "ListTests")
    assert {"catalog_ref", "query", "offset"} <= tool.parameters["properties"].keys()
    page = execute_readonly(
        session, request, SimpleNamespace(arguments={}), "ListTests", 1, tmp_path
    )
    narrowed = execute_readonly(
        session,
        request,
        SimpleNamespace(arguments={"catalog_ref": page["catalog_ref"], "query": "double"}),
        "ListTests",
        2,
        tmp_path,
    )
    assert narrowed["entries"] == page["entries"] and narrowed["matching_groups"] == 1
    observation = {
        "status": "observed",
        "calls": [{"name": "ListTests", "args": {}, "executed": True, "result": page}],
    }
    assert derive_postconditions(
        observation, case["input"], {}, session.state.current_revision_ref
    ) == {"catalog_listed": True}
