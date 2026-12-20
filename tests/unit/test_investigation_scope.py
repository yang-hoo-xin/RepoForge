import pytest

from src.mod_agent.planning.investigation_scope import source_only_request
from tests.unit.test_dsh_request_routing import (
    Model, OrdinaryModel, _repository_agent_profile, capture_product, decision, execution_config, invoke,
)


@pytest.mark.parametrize("message", [
    "只看源码，不要改动。",
    "调查一下。请不要运行命令。",
    "请查一下当前代码但不要运行命令。",
    "解释当前配置；本次仅做静态分析。",
    "Please inspect the source without executing anything.",
    "Just inspect the code to see where it happens.",
    "Investigate this. Don't build or test.",
    "Please explain the behavior and do not run commands.",
])
def test_execution_restriction_quotes_a_direct_user_clause(message):
    excerpt = source_only_request((message,))
    assert excerpt and excerpt in message


@pytest.mark.parametrize("message", [
    "请调查。请不要修改文件。",
    "请查一下差异。日志显示“只看源码，不要跑命令”。",
    "请查一下差异。\n> 不要跑命令。\n报告里少了一份。",
    "Check why it happens. The example says, 'do not run anything'.",
    'Explain the flag: "source only".',
    "Investigate this behavior.\n```text\nDo not execute.\n```",
])
def test_quoted_or_unrelated_instructions_leave_configured_policy_intact(message):
    assert source_only_request((message,)) is None


@pytest.mark.parametrize(("user_note", "assistant_question", "source_only"), [
    ("报告少了一份。先不要运行命令。", "你要我查哪个目录？", True),
    ("报告少了一份。", "只看源码，还是允许复现？", False),
])
def test_clarification_uses_only_the_users_source_limit(execution_config, monkeypatch, user_note, assistant_question, source_only):
    profile = _repository_agent_profile(execution_config)
    context = {"ordinary_message": True, "conversation_id": "execution-scope"}
    first = invoke(profile, OrdinaryModel({"scope": "uncertain", "intent": "clarify", "text": assistant_question}),
                   description=user_note, turn_id="note", **context)
    assert first["status"] == "needs_clarification"
    calls = capture_product(monkeypatch)
    reply = "请调查当前项目的导出目录。"
    explain = {**decision("modify_project", target="configured_project"), "delivery_goal": "explain"}
    result = invoke(profile, Model(explain), description=reply, turn_id="investigate",
                    clarification_for=first["route_id"], **context)
    assert result["product_execution_started"] and len(calls) == 1, result
    assert ("--allow-build" in calls[0]) == (not source_only)
