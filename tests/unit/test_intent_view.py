from src.libs.llm.agent_turn import (
    AgentMessage,
    AgentToolDefinition,
    AgentToolExchange,
    AgentToolResult,
    AgentTurnRequest,
)
from src.mod_agent.intent_view import project_request, project_result


def test_public_view_preserves_ticket_and_uses_the_native_name_in_history():
    ticket = {"original_request": "The user called the operation source_read."}
    state = {"origin": "execution_host", "current_revision_ref": "v1", "task_contract_ref": "ct"}
    definition = AgentToolDefinition(
        "source_read", "internal", {"properties": {"root_id": {"type": "string"}}}
    )
    result = AgentToolResult(
        "x",
        "source_read",
        {
            "execution": "executed",
            "value": {
                "text": "first\n\nlast",
                "line_numbers": True,
                "start_line": 8,
                "path": "x.cs",
                "parent_revision_ref": "v1",
                "next_read": {"path": "x.cs", "offset_chars": 20, "parent_revision_ref": "v1"},
            },
        },
    )
    native = {
        "tool_calls": [{"id": "x", "function": {"name": "Read", "arguments": {"path": "x.cs"}}}]
    }
    messages = (
        AgentMessage(
            "system", "You are the technical agent in one continuous repository task. old tools"
        ),
        AgentMessage("user", {"protocol": "task_agent_v2", "task_requirements": ticket}),
        AgentMessage("user", {"current_task_state": state}),
    )
    request = AgentTurnRequest(
        messages=messages,
        tools=(definition,),
        historical_tool_exchanges=(AgentToolExchange((result,), native, 2),),
    )
    public = project_request(request)
    assert [tool.name for tool in public.tools] == ["Read"]
    assert public.messages[1].content["task_requirements"] == ticket
    assert "old tools" not in public.messages[0].content
    exchange = public.historical_tool_exchanges[0]
    assert exchange.provider_state == native and exchange.insert_index == 2
    got = exchange.tool_results[0]
    assert (got.name, got.call_id) == ("Read", "x")
    assert got.model_output()["value"]["text"] == "8:first\n9:\n10:last"
    assert got.model_output()["value"]["next_read"] == {
        "path": "x.cs",
        "offset_chars": 20,
        "version": "v1",
    }
    assert result.output["value"]["text"] == "first\n\nlast"


def test_edit_receipt_shows_the_candidate_diff_and_a_readable_retry():
    receipt = AgentToolResult(
        "a",
        "candidate_submit",
        {
            "value": {
                "candidate_ref": "V2",
                "changes": [
                    {"path": "A.cs", "before_text": "one\ntwo\n", "after_text": "one\nthree\n"}
                ],
            }
        },
    )
    visible = project_result(receipt, "Edit").output["value"]
    assert visible["version"] == "V2"
    assert "-two\n+three" in visible["changed"][0]["diff_in_selected_text"]
    rejection = AgentToolResult(
        "b",
        "candidate_submit",
        {
            "code": "TASK_AGENT_CANDIDATE_ARGUMENTS_INVALID",
            "current_read": {
                "name": "source_read",
                "arguments": {"path": "A.cs", "parent_revision_ref": "V2"},
            },
        },
    )
    assert project_result(rejection, "Edit").output["current_read"] == {
        "name": "Read",
        "arguments": {"path": "A.cs", "version": "V2"},
    }
