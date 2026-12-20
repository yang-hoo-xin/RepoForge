"""Natural task selection reaches existing owners without granting new authority."""
import io
import json
from pathlib import Path

import pytest

from scripts import dsh_request_routing as routing
from scripts import dsh_run_request as bridge
from src.libs.llm import ChatResponse
from src.mod_agent.planning.task_intent import ASSESSMENT_FIELDS, validate_intent
from tests.unit import test_dsh_new_project as new_project_tests
from tests.unit import test_dsh_run_request as run_request_tests

execution_config = run_request_tests.execution_config
profile = new_project_tests.profile


def decision(action, target="", name="", question=""):
    return dict(action=action, target_id=target, project_name=name, clarification=question)


class Model:
    model = "qwen3:4b-instruct"

    def __init__(self, value, during=None):
        self.value, self.during, self.calls = value, during, []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.during:
            self.during()
        value = self.value if isinstance(self.value, dict) and "assessment" in self.value else {
            "assessment": {key: False for key in ASSESSMENT_FIELDS}, "decision": self.value}
        native_schema = kwargs["response_format"]
        properties = native_schema.get("properties") or native_schema["oneOf"][0]["properties"]
        if "followup" in properties:
            selected = value["decision"]
            relation = "repair_other" if selected.get("target_id") == "configured_project" else "repair_previous"
            return ChatResponse(json.dumps({"followup": relation, "scope": "edit", "text": messages[-1].content[:240]}),
                                self.model, usage={"prompt_tokens": 100, "completion_tokens": 20})
        if {'scope', 'intent', 'text'} <= set(properties):
            selected = value['decision']
            intent = selected['delivery_goal'] if selected['action'] == 'modify_project' else selected['action']
            scope = {'explain': 'inspect', 'repair': 'edit', 'chat': 'conversation'}.get(intent, 'uncertain')
            text = selected['clarification'] if intent == 'clarify' else messages[-1].content[:240]
            if intent in {'explain', 'repair'} and 'enum' in properties['text']:
                text = properties['text']['enum'][1]
            return ChatResponse(json.dumps({'scope': scope, 'intent': intent, 'text': text}), self.model,
                                usage={'prompt_tokens': 100, 'completion_tokens': 20})
        ordinary = "delegation" in properties
        if ordinary:
            properties = properties["result"]["properties"]
        if isinstance(value["assessment"], dict) and set(value["assessment"]) == set(ASSESSMENT_FIELDS):
            roles = properties["assessment"]["properties"]["catalogue_roles"]["properties"]
            selected = value["decision"] or {}
            current = selected.get("target_id") if selected.get("action") in {"modify_project", "resume_task"} else None
            value = {**value, "assessment": {"catalogue_roles": {
                key: "current_target" if key == current else "not_referenced" for key in roles}, **value["assessment"]}}
        if "execution_start_anchors" in properties:
            value = {"execution_start_anchors": [], **value}
        if "unit_roles" in properties:
            value = {"unit_roles": {key: "keep" for key in properties["unit_roles"]["properties"]}, **value}
        if ordinary:
            value = {"delegation": "repository_request", "result": {"request_excerpt": messages[-1].content[:240], **value}}
        return ChatResponse(json.dumps(value), self.model,
            usage={"prompt_tokens": 100, "completion_tokens": 20})


def invoke(profile, model, *, description="原始自然语言需求", **kwargs):
    if kwargs.get("ordinary_message"):
        kwargs.setdefault("ordinary_workspace", bridge._configuration_arguments(str(profile))[1]["--target-project"])
    return routing.run_natural_request(execution_config=str(profile), description=description,
        llm=model, identity_reader=lambda *_: {"model": model.model, "digest": "a" * 64}, **kwargs)


def capture_product(monkeypatch):
    calls = []

    def execute(argv):
        calls.append(argv)
        print(json.dumps({"status": "awaiting_approval", "run_id": argv[argv.index("--run-id") + 1]}))
        return 0

    monkeypatch.setattr(bridge.cli, "main", execute)
    return calls


def test_trusted_executor_receives_original_allocated_argv_without_default_dispatch(profile, monkeypatch):
    monkeypatch.setattr(bridge.cli, "main", lambda *_: pytest.fail("default transport must not run"))
    calls = []
    def executor(argv):
        calls.append(argv)
        print(json.dumps({"status": "awaiting_approval", "run_id": argv[argv.index("--run-id") + 1]}))
        return 0
    result = invoke(profile, Model(decision("modify_project", target="configured_project")), product_executor=executor)
    assert result["status"] == "awaiting_approval" and len(calls) == 1
    argv = calls[0]
    assert argv[-1] == "原始自然语言需求" and argv[0] == "run-request"
    assert "--defer-approval" in argv


def test_natural_new_request_initializes_neutral_project_and_dispatches_literal_request(profile, monkeypatch):
    calls = capture_product(monkeypatch)
    model = Model(decision("new_project", name="远征计时器"))
    result = invoke(profile, model)
    assert result["status"] == "awaiting_approval" and len(calls) == len(model.calls) == 1
    argv = calls[0]
    target = Path(argv[argv.index("--target-project") + 1])
    assert target != profile.parent / "Example" and target.is_dir()
    assert "override void Load()" in (target / "Plugin.cs").read_text()
    assert argv[-1] == "原始自然语言需求"
    assert argv[argv.index("--task-model-call-limit") + 1] == "9"
    assert result["budget"]["new_task_combined_maximum"] == 10
    assert result["routing_usage"] == {"input_tokens": 100, "output_tokens": 20}
    saved = Path(result["routing_record_path"])
    assert json.loads(saved.read_text(encoding="utf-8")) == result
    assert len(list(saved.parent.glob("model_trace_bodies/*.response.txt"))) == 1


def test_modify_uses_configured_source_and_original_permission_flags(profile, monkeypatch):
    calls = capture_product(monkeypatch)
    result = invoke(profile, Model(decision("modify_project", target="configured_project")))
    assert result["status"] == "awaiting_approval"
    argv = calls[0]
    assert argv[argv.index("--target-project") + 1] == str(profile.parent / "Example")
    assert "--defer-approval" in argv and "--allow-source-disclosure" not in argv


def _repository_agent_profile(config):
    run_request_tests._repository_config(config)
    run_request_tests._arguments(config, lambda argv: [*argv, "--technical-executor", "task_agent",
        "--task-agent-protocol", "v2"])
    return config


@pytest.mark.parametrize("goal,status", [("explain", "explained"), ("repair", "awaiting_delivery")])
@pytest.mark.parametrize("echo_project_name", [False, True])
def test_repository_routing_freezes_delivery_goal(execution_config, goal, status, echo_project_name):
    profile = _repository_agent_profile(execution_config)
    original_bytes = profile.read_bytes()
    chosen = {**decision("modify_project", target="configured_project"), "delivery_goal": goal}
    source = Path(bridge._configuration_arguments(profile)[1]["--target-project"])
    native = {**chosen, "project_name": source.name if echo_project_name else ""}
    client = Model(native)
    observed = []

    def executor(argv):
        observed.append(argv)
        print(json.dumps({"status": status, "run_id": argv[argv.index("--run-id") + 1]}))
        return 0

    result = invoke(profile, client, product_executor=executor)
    assert result["status"] == status and result["decision"] == chosen, result
    assert result["intent_provenance"]["native_decision"] == native
    assert len(observed) == len(client.calls) == 1
    assert client.calls[0][1]["response_format"]["properties"]["decision"]["properties"]["delivery_goal"]
    options = bridge._configuration_arguments(result["execution_config_path"])[1]
    assert options["--delivery-goal"] == goal
    argv = observed[0]
    assert argv[argv.index("--delivery-goal") + 1] == goal
    assert argv[argv.index("--target-project") + 1] == str(source)
    assert argv[-1] == "原始自然语言需求"
    assert {"--defer-approval", "--allow-build", "--confirm-isolated-write"} <= set(argv)
    assert "--allow-source-disclosure" not in argv
    assert profile.read_bytes() == original_bytes
    # 为什么要有它：重新读取当前配置的哈希不能绕过已有的原始目标绑定。
    selected = Path(result["execution_config_path"])

    def change_goal(args):
        args[args.index("--delivery-goal") + 1] = "repair" if goal == "explain" else "explain"
        return args

    run_request_tests._arguments(selected, change_goal)
    with pytest.raises(ValueError, match="INTENT_BINDING_INVALID"):
        bridge.build_product_argv(execution_config=str(selected), description="原始自然语言需求")


@pytest.mark.parametrize("change,reason", [
    ({"target_id": "unoffered"}, "TASK_INTENT_TARGET_NOT_AVAILABLE"),
    ({"project_name": "another project"}, "TASK_INTENT_TARGET_NOT_AVAILABLE"),
    ({"clarification": "Which project?"}, "TASK_INTENT_TARGET_NOT_AVAILABLE"),
    ({"delivery_goal": ""}, "TASK_INTENT_DELIVERY_GOAL_INVALID"),
])
def test_redundant_project_name_does_not_bypass_route_checks(execution_config, change, reason):
    profile = _repository_agent_profile(execution_config)
    source = Path(bridge._configuration_arguments(profile)[1]["--target-project"])
    native = {**decision("modify_project", target="configured_project", name=source.name), "delivery_goal": "explain"}
    result = invoke(profile, Model({**native, **change}),
                    product_executor=lambda _: pytest.fail("Invalid decision cannot dispatch"))

    assert result["status"] == "routing_failed" and result["reason"] == reason
    assert not result["product_owner_invoked"]


def test_ambiguous_repository_delivery_goal_clarifies_without_dispatch(execution_config):
    profile = _repository_agent_profile(execution_config)
    model = Model({**decision("clarify", question="需要解释现象，还是希望修复？"), "delivery_goal": ""})
    result = invoke(profile, model, product_executor=lambda _: pytest.fail("Clarification cannot dispatch"))
    assert result["status"] == "needs_clarification"
    assert result["decision"]["delivery_goal"] == ""
    assert not result["product_owner_invoked"]
    assert not (profile.parent / "runs/.dsh-inputs").exists()


class OrdinaryModel(Model):
    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        self.sent_value = self.value
        if self.value.get("text") == "<select current turn>":
            self.sent_value = {**self.value, "text": json.loads(messages[1].content)["current_user_source_id"]}
        return ChatResponse(json.dumps(self.sent_value), self.model, usage={"prompt_tokens": 9, "completion_tokens": 4})

    @classmethod
    def conversation(cls, reply):
        return cls({"scope": "conversation", "intent": "chat", "text": reply})


def test_ordinary_message_can_chat_and_replay_without_product_then_dispatch(execution_config, monkeypatch):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    chat = OrdinaryModel.conversation('你想一起看一下导出设置吗？')
    options = dict(ordinary_message=True, conversation_id='repo-chat', turn_id='first')
    first = invoke(profile, chat, **options)
    assert first['status'] == 'chat_reply' and first['reply'] == chat.value['text']
    assert not first['product_owner_invoked'] and not first['product_execution_started'] and not calls
    assert invoke(profile, chat, **options) == first and len(chat.calls) == 1
    assert not (profile.parent / 'runs/.dsh-inputs').exists()

    chosen = {**decision('modify_project', target='configured_project'), 'delivery_goal': 'explain'}
    task = Model(chosen)
    second = invoke(profile, task, ordinary_message=True, conversation_id='repo-chat', turn_id='second')
    assert second['decision'] == chosen and len(calls) == 1 and second['product_execution_started']
    assert second['intent_provenance']['ordinary_delegation']['request_excerpt'] == '原始自然语言需求'
    messages = task.calls[0][0]
    assert [(row.role, row.content) for row in messages[-3:]] == [
        ('user', '原始自然语言需求'), ('assistant', first['reply']), ('user', '原始自然语言需求')]


def test_chat_reply_is_exclusive_and_scoped_to_the_ordinary_entry(execution_config):
    profile = _repository_agent_profile(execution_config)
    mixed = OrdinaryModel({'scope': 'conversation', 'intent': 'chat', 'text': 'Hi',
                           'decision': decision('new_project', name='elsewhere')})
    result = invoke(profile, mixed, ordinary_message=True, conversation_id='repo-chat')
    assert result['status'] == 'routing_failed' and not result['product_owner_invoked']
    assert result['reason'] == 'TASK_INTENT_ORDINARY_DELEGATION_INVALID'
    normal = invoke(profile, OrdinaryModel({'chat_reply': 'Hi'}))
    assert normal['status'] == 'routing_failed' and not normal['product_owner_invoked']


@pytest.mark.parametrize("description", [
    "I just saw two startup messages.",
    "My teammate said ‘please fix the startup messages’. I'm just quoting them.",
    "Don't inspect, run, or change anything yet. I am only recording what I saw.",
])
def test_ordinary_conversation_category_does_not_dispatch(execution_config, monkeypatch, description):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    model = OrdinaryModel.conversation("Understood.")
    result = invoke(profile, model, description=description, ordinary_message=True, conversation_id="conversation")
    assert result["status"] == "chat_reply" and result["reply"] == "Understood."
    assert len(model.calls) == 1 and not result["product_owner_invoked"] and not calls
    sent, kwargs = model.calls[0]
    assert sent[-1].content == description
    wire = kwargs["response_format"]
    assert result["intent_provenance"]["ordinary_delegation"] == {
        "protocol": "bound-repository-message.v4",
        "kind": "conversation", "scope": "conversation"}
    assert wire["oneOf"][1]["required"] == ["scope", "intent", "text"]


def test_ordinary_explanation_dispatch_requires_literal_current_message_excerpt(execution_config, monkeypatch):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    text = "Why did the startup command read the inactive file? Please don't edit it."
    conversation = {"ordinary_message": True, "conversation_id": "delegation"}
    native = {"scope": "edit", "intent": "repair", "text": "please fix yesterday's report"}
    wrong = invoke(profile, OrdinaryModel(native), description=text, **conversation)
    assert wrong["reason"] == "TASK_INTENT_ORDINARY_DELEGATION_SOURCE_INVALID"
    assert not wrong["product_owner_invoked"] and not calls

    model = Model({**decision("modify_project", target="configured_project"), "delivery_goal": "explain"})
    result = invoke(profile, model, description=text, **conversation)
    assert len(model.calls) == len(calls) == result["routing_model_calls_reserved"] == 1
    assert calls[0][-1] == text
    assert result["decision"]["delivery_goal"] == "explain"
    assert result["intent_provenance"]["ordinary_delegation"]["request_excerpt"] == text


@pytest.mark.parametrize(("utterance", "excerpt", "accepted"), [
    ("请解释为什么它没有缓存。先不要改代码。", "为什么它没有缓存？", "为什么它没有缓存。"),
    ("Find where shutdown happens", "where shutdown happens?", "where shutdown happens"),
    ("请不要查看启动设置。", "请查看启动设置？", None),
    ("解释配置，解释配置。", "解释配置？", None),
    ("执行测试前等我确认。", "执行测试？", None),
])
def test_repository_delegation_binds_only_the_literal_user_span(utterance, excerpt, accepted):
    from src.mod_agent.planning import repository_message

    value = {"scope": "inspect", "intent": "explain", "text": excerpt}
    if accepted is None:
        with pytest.raises(ValueError, match="TASK_INTENT_ORDINARY_DELEGATION_SOURCE_INVALID"):
            repository_message.parse(value, utterance)
    else:
        _, proof = repository_message.parse(value, utterance)
        assert proof["request_excerpt"] == accepted and proof["model_excerpt"] == excerpt
        start = proof["latest_user_offset"]
        assert utterance[start:start + len(accepted)] == accepted


@pytest.mark.parametrize(("message", "scope", "intent"), [
    ("麻烦你翻一下这个项目的源码，看导出配置是在哪一步合并的。我想知道实际调用链。", "inspect", "explain"),
    ("请修当前仓库的报告导出问题，让这两种格式可以同时产生，并用原用例复验。", "edit", "repair"),
])
def test_user_can_delegate_by_selecting_a_host_bound_source(execution_config, monkeypatch, message, scope, intent):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)

    class SelectOriginal(Model):
        def chat(self, messages, **kwargs):
            options = kwargs["response_format"]["oneOf"][0]["properties"]["text"]["enum"]
            assert messages[-1].content == message and len(options) == 2
            source_id = options[1]
            assert source_id in messages[1].content
            return ChatResponse(json.dumps({"scope": scope, "intent": intent, "text": source_id}), self.model)

    route = invoke(profile, SelectOriginal(None), description=message, conversation_id="bound-selection", ordinary_message=True)
    assert route["product_execution_started"] and calls[0][-1] == message
    proof = route["intent_provenance"]["ordinary_delegation"]
    assert proof["source_id"] == route["intent_provenance"]["native_decision"]["text"]
    assert proof["request_excerpt"] == message and proof["latest_user_offset"] == 0


def test_source_selection_can_decline_and_rejects_stale_or_invented_ids():
    from src.mod_agent.planning import repository_message as router

    latest = "Please inspect this source tree."
    choice = router.source_choice(latest)
    old = router.source_choice("Please repair this source tree.")
    decision = {"scope": "inspect", "intent": "explain", "text": router.NO_DELEGATION}
    declined, proof = router.parse(decision, latest, choice=choice)
    assert declined["action"] == "clarify" and proof["kind"] == "uncertain"
    for selected in (old, "invented", "I'll check your code"):
        with pytest.raises(ValueError, match="SOURCE_INVALID"):
            router.parse({**decision, "text": selected}, latest, choice=choice)


@pytest.mark.parametrize("latest", [
    "请不要改当前仓库。", "请解释“修好仓库”这句话。", "先讨论当前仓库还是另一个目标。",
    "She said ‘fix all of it’.", "Please wait until the inspection completes.",
    "A long literal with multiple obligations. " * 12,
])
def test_legacy_v3_source_choice_preserves_qualified_utterance_protocol(latest):
    from src.mod_agent.planning import repository_message

    assert repository_message.source_choice(latest) is None


@pytest.mark.parametrize(("message", "scope", "intent", "dispatch"), [
    ("The old value is visible after reload. " * 10 + "Please investigate and fix it in a working copy.", "edit", "repair", True),
    ("现在请查明加载顺序，保留已有用法，然后把修改交给我审阅。", "edit", "repair", True),
    ("Please trace the read path. Do not change files.", "inspect", "explain", True),
    ("Please trace the read path. Do not change files.", "edit", "repair", False),
    ("只读当前代码，看看问题在哪里。", "edit", "repair", False),
    ("请调查原因，不要修改源码。", "edit", "repair", False),
    ("If I approve tomorrow, you can edit the project.", "edit", "repair", False),
    ("She said ‘fix the parser’. I am recording her suggestion.", "edit", "repair", False),
    ("请解释同事说的“修复存储端”是什么意思。", "edit", "repair", False),
    ("I withdraw the previous request to fix this.", "edit", "repair", False),
    ("Please fix the parser. We will deploy only if I approve.", "edit", "repair", True),
])
def test_complete_current_turn_keeps_final_deliverable_and_limits(
        execution_config, monkeypatch, message, scope, intent, dispatch):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    model = OrdinaryModel({"scope":scope, "intent":intent, "text":"<select current turn>"})
    outcome = invoke(profile, model, description=message, ordinary_message=True, conversation_id="current")
    assert len(model.calls) == 1 and bool(calls) == dispatch
    if dispatch:
        assert outcome["decision"]["delivery_goal"] == intent
        assert outcome["intent_provenance"]["ordinary_delegation"]["request_excerpt"] == message
        assert calls[0][-1] == message
    else:
        assert outcome["status"] == "needs_clarification"
        assert not outcome["product_owner_invoked"]


def test_turn_reference_cannot_be_replayed_in_another_request():
    from src.mod_agent.planning import repository_message as router

    latest = "Please implement the adjustment described earlier."
    stale = router.current_turn_choice(latest, "first-route")
    current = router.current_turn_choice(latest, "second-route")
    response = {"scope":"edit", "intent":"repair", "text":stale}
    with pytest.raises(ValueError, match="SOURCE_INVALID"):
        router.parse(response, latest, choice=current, turn_key="second-route")


def test_ordinary_uncertain_delegation_asks_without_dispatch(execution_config, monkeypatch):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    response = {"scope": "uncertain", "intent": "clarify", "text": "Do you want me to inspect this checkout?"}
    result = invoke(profile, OrdinaryModel(response), ordinary_message=True, conversation_id="needs-direction")
    assert result["status"] == "needs_clarification" and result["question"] == response["text"]
    assert not result["product_owner_invoked"] and not calls


@pytest.mark.parametrize("scope,intent,status", [
    ("conversation", "explain", "chat_reply"),
    ("inspect", "repair", "needs_clarification"),
    ("inspect", "explain", "awaiting_approval"),
    ("edit", "repair", "awaiting_approval"),
    ("uncertain", "clarify", "needs_clarification"),
])
def test_bound_repository_routing_requires_a_compatible_current_scope(execution_config, monkeypatch, scope, intent, status):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    literal = "How does the checkout decide which filters to keep?"
    client = OrdinaryModel({"scope": scope, "intent": intent,
                            "text": "<select current turn>" if intent in {"explain", "repair"} else literal})
    result = invoke(profile, client, description=literal, ordinary_message=True, conversation_id="scope")

    assert result["status"] == status, result
    assert len(client.calls) == result["routing_model_calls_reserved"] == 1
    provenance = result["intent_provenance"]
    assert provenance["ordinary_delegation"]["scope"] == scope
    assert provenance["native_decision"] == client.sent_value
    assert provenance["decision_overridden"] is ((result["decision"].get("delivery_goal") or result["decision"]["action"]) != intent)
    assert bool(calls) is (status == "awaiting_approval")
    if calls:
        assert calls[0][-1] == literal
        assert result["decision"]["delivery_goal"] == intent
    else:
        assert result.get("reply", result.get("question")) != literal


def test_ordinary_message_cannot_allocate_another_workspace(execution_config):
    profile = _repository_agent_profile(execution_config)
    result = invoke(profile, Model({**decision('new_project', name='Other'), 'delivery_goal': ''}),
                    ordinary_message=True, conversation_id='repo-chat')
    assert result['status'] == 'routing_failed' and not result['product_owner_invoked']
    assert result['reason'] == 'TASK_INTENT_ORDINARY_DELEGATION_INVALID'


@pytest.mark.parametrize("known_workspace", [False, True])
def test_ordinary_workspace_mismatch_rejected_before_model_or_task(profile, known_workspace):
    other = profile.parent / "another-repository"
    other.mkdir()
    model = Model(None)
    with pytest.raises(ValueError, match="ORDINARY_MESSAGE_WORKSPACE_(MISMATCH|REQUIRED)"):
        invoke(profile, model, ordinary_message=True, conversation_id="session",
               ordinary_workspace=str(other) if known_workspace else None)
    assert not model.calls
    assert not (profile.parent / "runs/.dsh-routing").exists()


@pytest.mark.parametrize("matches", [False, True])
def test_explicit_bound_route_uses_only_the_host_workspace(profile, monkeypatch, matches):
    calls = capture_product(monkeypatch)
    other = profile.parent / "different-session-workspace"
    other.mkdir()
    target = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    Path(target).mkdir(exist_ok=True)
    model = Model(decision("modify_project", target="configured_project"))
    if matches:
        result = invoke(profile, model, repository_workspace=target)
        assert result["status"] == "awaiting_approval" and len(calls) == len(model.calls) == 1
        request = json.loads(Path(result["request_ref"]["path"]).read_text(encoding="utf-8"))
        assert request["repository_workspace"] == str(Path(target).resolve())
        assert "ordinary_message" not in request and "ordinary_workspace" not in request
    else:
        with pytest.raises(ValueError, match="REPOSITORY_WORKSPACE_MISMATCH"):
            invoke(profile, model, repository_workspace=str(other))
        assert not calls and not model.calls
        assert not (profile.parent / "runs/.dsh-routing").exists()


def test_explicit_workspace_switch_while_routing_never_reaches_task_owner(profile, monkeypatch):
    calls = capture_product(monkeypatch)
    previous = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    Path(previous).mkdir(exist_ok=True)
    other = profile.parent / "workspace-changed-after-routing"
    other.mkdir()

    def switch_target():
        argv, _ = bridge._configuration_arguments(str(profile))
        argv[argv.index("--target-project") + 1] = str(other)
        profile.write_text(json.dumps({"arguments": argv}), encoding="utf-8")

    model = Model(decision("modify_project", target="configured_project"), during=switch_target)
    result = invoke(profile, model, repository_workspace=previous)
    assert result["status"] == "routing_failed" and result["reason"] == "REPOSITORY_WORKSPACE_MISMATCH"
    assert len(model.calls) == 1 and not calls and not result["product_owner_invoked"]


@pytest.mark.parametrize("mismatch", ["configuration", "manifest"])
def test_ordinary_message_cannot_resume_parent_in_another_workspace(profile, monkeypatch, mismatch):
    alternate = profile.parent / "different-source"
    alternate.mkdir()
    arguments, options = bridge._configuration_arguments(str(profile))
    Path(options["--target-project"]).mkdir(exist_ok=True)
    if mismatch == "configuration":
        arguments[arguments.index("--target-project") + 1] = str(alternate)
        monkeypatch.setattr(bridge, "inspect_run", lambda **_: pytest.fail("Do not inspect a different workspace"))
    else:
        monkeypatch.setattr(bridge, "inspect_run", lambda **_: {"manifest": {"target_source": str(alternate)}, "result": {}})
    parent = profile.parent / "parent.json"
    parent.write_text(json.dumps({"arguments": [*arguments, "--run-id", "foreign", "--request-id", "foreign-request"]}), encoding="utf-8")
    model = Model(None)
    with pytest.raises(ValueError, match="ORDINARY_MESSAGE_WORKSPACE_MISMATCH"):
        invoke(profile, model, ordinary_message=True, conversation_id="session", active_run_id="foreign",
               parent_execution_config=str(parent))
    assert not model.calls


def test_ordinary_message_rechecks_target_after_model_before_task_preparation(profile, monkeypatch):
    Path(bridge._configuration_arguments(str(profile))[1]["--target-project"]).mkdir(exist_ok=True)
    alternate = profile.parent / "target-after-route"
    alternate.mkdir()

    def switch_target():
        def change(args):
            args[args.index("--target-project") + 1] = str(alternate)
            return args
        run_request_tests._arguments(profile, change)

    monkeypatch.setattr(bridge, "prepare_new_task", lambda **_: pytest.fail("Changed target cannot allocate a task"))
    model = Model(decision("modify_project", target="configured_project"), during=switch_target)
    result = invoke(profile, model, ordinary_message=True, conversation_id="session")
    assert len(model.calls) == 1 and not result["product_owner_invoked"]
    assert result["status"] == "routing_failed" and result["reason"] == "ORDINARY_MESSAGE_WORKSPACE_MISMATCH"


def test_cli_forwards_host_workspace_only_with_the_ordinary_message_mode(profile, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(routing, "run_natural_request", lambda **kwargs: calls.append(kwargs) or {"status": "chat_reply"})
    monkeypatch.setattr(bridge.sys, "stdin", io.TextIOWrapper(io.BytesIO("普通消息".encode())))
    source = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    route = ["--execution-config", str(profile), "--route-request", "--conversation-id", "session"]
    assert bridge.main([*route, "--ordinary-message"]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "ORDINARY_MESSAGE_WORKSPACE_REQUIRED"
    assert bridge.main([*route, "--ordinary-workspace", source]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "ORDINARY_MESSAGE_WORKSPACE_REQUIRES_ORDINARY_MODE"
    assert bridge.main([*route, "--ordinary-message", "--ordinary-workspace", source]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "chat_reply"
    assert len(calls) == 1 and calls[0]["ordinary_message"] is True and calls[0]["ordinary_workspace"] == source


def test_cli_forwards_explicit_repository_workspace_without_ordinary_mode(profile, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(routing, "run_natural_request", lambda **kwargs: calls.append(kwargs) or {"status": "explained"})
    monkeypatch.setattr(bridge.sys, "stdin", io.TextIOWrapper(io.BytesIO("显式仓库命令".encode())))
    source = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    route = ["--execution-config", str(profile), "--repository-workspace", source]
    assert bridge.main([*route, "--route-preview"]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "REPOSITORY_WORKSPACE_REQUIRES_EXPLICIT_ROUTE"
    assert bridge.main([*route, "--route-request"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "explained"
    assert len(calls) == 1 and calls[0]["repository_workspace"] == source
    assert "ordinary_message" not in calls[0]


@pytest.mark.parametrize("goal", ["explain", "repair"])
def test_explicit_goal_cli_preserves_literal_budget_and_replays_the_same_turn(execution_config, goal, monkeypatch, capsys):
    profile = _repository_agent_profile(execution_config)
    target = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    body = "  保留完整原话\n包括第二行。"
    calls = capture_product(monkeypatch)
    monkeypatch.setattr(routing, "_read_ollama_model_identity", lambda *_: pytest.fail("No routing-model call"))
    argv = ["--execution-config", str(profile), "--route-request", "--repository-workspace", target,
        "--conversation-id", "explicit-goal-session", "--routing-turn-id", "command_unique", "--explicit-repository-goal", goal]

    def request(description):
        monkeypatch.setattr(bridge.sys, "stdin", io.TextIOWrapper(io.BytesIO(description.encode("utf-8"))))
        return bridge.main(argv), json.loads(capsys.readouterr().out)

    code, result = request(body)
    assert code == 0 and result["status"] == "awaiting_approval" and len(calls) == 1
    assert result["routing_transport_calls"] == result["routing_model_calls_reserved"] == 0
    assert result["budget"]["routing_model_call_limit"] == 0
    assert result["budget"]["new_task_combined_maximum"] == result["budget"]["product_new_task_call_limit"]
    assert result["decision"]["delivery_goal"] == goal
    assert calls[0][-1] == body and calls[0][calls[0].index("--delivery-goal") + 1] == goal
    assert request(body)[1]["route_id"] == result["route_id"] and len(calls) == 1
    assert request("改变已完成的本轮")[1]["reason"] == "CLARIFICATION_TURN_REUSED_WITH_DIFFERENT_INPUT"
    argv[-1] = "explain" if goal == "repair" else "repair"
    assert request(body)[1]["reason"] == "CLARIFICATION_TURN_REUSED_WITH_DIFFERENT_INPUT"
    assert len(calls) == 1


def test_explicit_goal_does_not_displace_pending_clarification(execution_config, monkeypatch):
    profile = _repository_agent_profile(execution_config)
    target = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    model = Model({**decision("clarify", question="先确认原请求。"), "delivery_goal": ""})
    previous = invoke(profile, model, conversation_id="with-pending", turn_id="first-turn")
    assert previous["status"] == "needs_clarification"
    calls = capture_product(monkeypatch)
    model = Model(None)
    with pytest.raises(ValueError, match="EXPLICIT_REPOSITORY_GOAL_PENDING_CLARIFICATION"):
        invoke(profile, model, conversation_id="with-pending", turn_id="next-turn", repository_workspace=target,
               explicit_repository_goal="explain")
    assert not calls and not model.calls


def test_explicit_goal_rejects_wrong_workspace_and_retains_build_permission(execution_config, monkeypatch):
    profile = _repository_agent_profile(execution_config)
    target = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    other = profile.parent / "wrong-explicit-goal-workspace"
    other.mkdir()
    calls = capture_product(monkeypatch)
    model = Model(None)
    bound = {"conversation_id": "explicit-repair-session", "turn_id": "command_rep", "explicit_repository_goal": "repair"}
    with pytest.raises(ValueError, match="REPOSITORY_WORKSPACE_MISMATCH"):
        invoke(profile, model, repository_workspace=str(other), **bound)
    run_request_tests._arguments(profile, lambda argv: [value for value in argv if value != "--allow-build"])
    rejected = invoke(profile, model, repository_workspace=target, **bound)
    assert "--allow-build" in rejected["reason"]
    assert rejected["product_execution_started"] is False and rejected["routing_transport_calls"] == 0
    assert not calls and not model.calls


def test_explicit_goal_rejects_non_repository_profile(profile):
    target = bridge._configuration_arguments(str(profile))[1]["--target-project"]
    Path(target).mkdir(exist_ok=True)
    model = Model(None)
    with pytest.raises(ValueError, match="EXPLICIT_REPOSITORY_GOAL_UNSUPPORTED_PROFILE"):
        invoke(profile, model, conversation_id="unsupported-goal", turn_id="command_legacy", repository_workspace=target,
               explicit_repository_goal="explain")
    assert not model.calls


def test_chat_during_pending_clarification_can_still_answer_original_question(execution_config, monkeypatch):
    profile = _repository_agent_profile(execution_config)
    calls = capture_product(monkeypatch)
    options = dict(ordinary_message=True, conversation_id='clarifying-chat')
    ask = invoke(profile, Model({**decision('clarify', question='解释还是修复？'), 'delivery_goal': ''}), **options)
    assert ask['status'] == 'needs_clarification'
    interim = invoke(profile, OrdinaryModel.conversation('好的。'), description='今天先聊点别的。',
                     clarification_for=ask['route_id'], **options)
    assert interim['status'] == 'chat_reply' and not calls
    chosen = {**decision('modify_project', target='configured_project'), 'delivery_goal': 'explain'}
    investigation = "请查当前实现，只解释这个问题。"
    model = OrdinaryModel({'scope': 'inspect', 'intent': 'explain', 'text': '<select current turn>'})
    final = invoke(profile, model, description=investigation, clarification_for=ask['route_id'], **options)
    assert final['status'] == 'awaiting_approval' and len(calls) == 1
    assert final['decision'] == chosen
    messages, kwargs = model.calls[0]
    assert kwargs['response_format']['oneOf'][0]['required'] == ['intent', 'scope', 'text', 'issue_card']
    assert [(m.role, m.content) for m in messages[2:]] == [
        ('user', '原始自然语言需求'), ('assistant', ask['question']),
        ('user', '今天先聊点别的。'), ('assistant', interim['reply']), ('user', investigation)]
    # 为什么要有它：单仓无需选目标；恢复与求解仍要保留用户最初的约束及最终的原文委托。
    assert [t['content'] for t in json.loads(calls[0][-1])['conversation_turns']] == [
        '原始自然语言需求', ask['question'], investigation]


def _meter_profile(profile):
    document = json.loads(profile.read_text(encoding="utf-8"))
    arguments = document["arguments"]
    for flag in ("--task-model-call-limit", "--stage-model-call-limits", "--model-call-budget-policy"):
        if flag in arguments:
            index = arguments.index(flag)
            del arguments[index:index + 2]
    arguments.extend(["--model-call-budget-policy", "meter_only"])
    profile.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize("action", ["modify_project", "new_project"])
@pytest.mark.parametrize("conversation", [None, "meter-conversation"])
def test_meter_only_routing_needs_no_numeric_quota_or_new_approval(profile, monkeypatch, action, conversation):
    _meter_profile(profile)
    calls = capture_product(monkeypatch)
    model = Model(decision(action, target="configured_project" if action == "modify_project" else "",
                           name="计量测试" if action == "new_project" else ""))
    result = invoke(profile, model, conversation_id=conversation)
    assert result["status"] == "awaiting_approval"
    assert len(calls) == len(model.calls) == result["routing_model_calls_reserved"] == 1
    assert result["routing_usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert result["budget"]["policy"] == "meter_only"
    assert result["budget"]["new_task_combined_maximum"] is None
    assert result["budget"]["product_new_task_call_limit"] is None
    assert "--task-model-call-limit" not in calls[0] and "--stage-model-call-limits" not in calls[0]
    assert "--defer-approval" in calls[0] and "--allow-source-disclosure" not in calls[0]
    if conversation is not None:
        assert result["budget"]["conversation_reserved_routing_plus_new_product_maximum"] is None
        assert result["cumulative_routing_calls"] == 1
        assert result["cumulative_routing_usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert json.loads(Path(result["routing_record_path"]).read_text(encoding="utf-8")) == result


def test_meter_conversation_preserves_provider_failure_and_unknown_usage(profile, monkeypatch):
    _meter_profile(profile)
    product = {"status": "blocked", "task_agent_outcome": {
        "status": "blocked", "termination": {"code": "TASK_AGENT_PROVIDER_TURN_FAILED"},
        "provider_turns": [{"turn": 7, "status": "failed", "error_type": "AgentTurnProviderError"}],
        "usage": None,
    }}
    calls = []
    def executor(argv):
        calls.append(argv)
        print(json.dumps(product))
        return 0
    model = Model(decision("modify_project", target="configured_project"))
    result = invoke(profile, model, product_executor=executor, conversation_id="meter-failure", turn_id="first")
    assert result["status"] == "blocked" and result["product_result"] == product
    assert result["budget"]["conversation_reserved_routing_plus_new_product_maximum"] is None
    assert result["cumulative_routing_calls"] == 1
    assert result["product_result"]["task_agent_outcome"]["usage"] is None
    assert json.loads(Path(result["routing_record_path"]).read_text(encoding="utf-8")) == result
    replay = invoke(profile, Model(None), product_executor=executor, conversation_id="meter-failure", turn_id="first")
    assert replay == result and len(calls) == 1


@pytest.mark.parametrize("value,status", [
    (decision("clarify", question="要修改哪个工程？"), "needs_clarification"),
    (decision("modify_project", target="C:/outside"), "routing_failed"),
    ({**decision("new_project", name="A"), "allow_build": True}, "routing_failed"),
])
def test_ambiguity_or_unbound_model_output_cannot_start_product(profile, value, status):
    model = Model(value)
    result = invoke(profile, model)
    assert result["status"] == status and result["product_owner_invoked"] is False
    assert len(model.calls) == 1
    assert not list((profile.parent / "runs").glob(".dsh-inputs/*"))


def test_profile_drift_after_model_stops_before_task_allocation(profile):
    model = Model(decision("new_project", name="A"), during=lambda: profile.write_text(profile.read_text() + " "))
    result = invoke(profile, model)
    assert result["reason"] == "TASK_INTENT_CONTEXT_CHANGED" and not result["product_owner_invoked"]


def test_preview_preserves_model_evidence_but_does_not_initialize(profile):
    result = invoke(profile, Model(decision("new_project", name="A")), preview_only=True)
    assert result["status"] == "route_selected" and not result["product_owner_invoked"]
    assert not (profile.parent / "runs/new_mod_sources").exists()


def test_resume_dispatches_selected_original_owner_without_allocating_new_budget(profile, monkeypatch):
    context = {"projects": [], "tasks": [{"id": "prior"}], "active_task_id": "prior"}
    monkeypatch.setattr(routing, "routing_context", lambda **_: (context, {}))
    calls = []
    monkeypatch.setattr(bridge, "advance_task", lambda **kw: calls.append(kw) or {"status": "blocked"})
    monkeypatch.setattr(bridge, "prepare_new_task", lambda **_: pytest.fail("Must retain the same task"))
    result = invoke(profile, Model(decision("resume_task", target="prior")),
        active_run_id="prior", allocation_config="authorized.json")
    assert result["status"] == "blocked" and len(calls) == 1
    assert calls[0]["run_id"] == "prior" and calls[0]["allocation_config"] == "authorized.json"
    assert result["product_execution_started"] is None


def test_new_requirement_on_selected_task_uses_followup_owner(profile, monkeypatch):
    context = {"projects": [{"id": "prior"}], "tasks": [{"id": "prior"}], "active_task_id": "prior"}
    monkeypatch.setattr(routing, "routing_context", lambda **_: (context, {}))
    selected = bridge.prepare_new_task(execution_config=str(profile), description="原始自然语言需求")
    calls = []
    monkeypatch.setattr(bridge, "prepare_followup_task", lambda **kw: calls.append(kw) or selected, raising=False)
    captured = capture_product(monkeypatch)
    result = invoke(profile, Model(decision("modify_project", target="prior")), active_run_id="prior")
    assert result["status"] == "awaiting_approval" and calls[0]["parent_run_id"] == "prior"
    assert calls[0]["description"] == captured[0][-1] == "原始自然语言需求"


def test_model_cannot_cross_action_target_sets():
    context = {"projects": [{"id": "project"}], "tasks": [{"id": "task"}]}
    with pytest.raises(ValueError, match="TARGET_NOT_AVAILABLE"):
        validate_intent(decision("resume_task", target="project"), context)


@pytest.mark.parametrize("status", ["needs_clarification", "explained"])
def test_public_cli_selects_routing_without_rewriting_text_or_adding_authority(profile, monkeypatch, capsys, status):
    calls = []
    monkeypatch.setattr(routing, "run_natural_request", lambda **kwargs: calls.append(kwargs) or {"status": status})
    monkeypatch.setattr(bridge.sys, "stdin", io.TextIOWrapper(io.BytesIO("新建一个Mod".encode())))
    assert bridge.main(["--execution-config", str(profile), "--route-request", "--active-run-id", "prior"]) == 0
    assert calls == [dict(execution_config=str(profile), description="新建一个Mod", active_run_id="prior",
        allocation_config=None, delivery_root=None, parent_execution_config=None, preview_only=False)]
    assert json.loads(capsys.readouterr().out)["status"] == status


def test_recorded_fixed_profile_can_route_but_cannot_relaunch_original_run(profile):
    document = json.loads(profile.read_text())
    document["arguments"] += ["--run-id", "prior", "--request-id", "request_prior"]
    profile.write_text(json.dumps(document))
    (profile.parent / "runs/prior").mkdir(parents=True)
    result = invoke(profile, Model(decision("new_project", name="A")), preview_only=True)
    assert result["status"] == "route_selected"
    with pytest.raises(ValueError, match="RUN_ALREADY_EXISTS"):
        bridge.build_product_argv(execution_config=str(profile), description="original")


def test_structured_product_block_is_not_relabelled_unknown(profile, monkeypatch):
    product = {"run_id": "prior", "product_execution_result": {"execution_disposition": "platform_blocked"}}
    def execute(_):
        print(json.dumps(product))
        return 2
    monkeypatch.setattr(bridge.cli, "main", execute)
    result = invoke(profile, Model(decision("modify_project", target="configured_project")))
    assert result["status"] == "platform_blocked" and result["product_result"] == product


def test_natural_resume_recognizes_prepared_project_after_interruption(profile, monkeypatch):
    selected = bridge.prepare_new_task(execution_config=str(profile), description="原始新建需求", project_name="已准备工程")
    _, options = bridge._configuration_arguments(selected)
    run_id = options["--run-id"]
    context, _ = routing.routing_context(execution_config=str(profile), active_run_id=run_id)
    assert context["tasks"][0]["original_request"] == "原始新建需求"
    assert context["tasks"][0]["status"] == "prepared_not_started"
    calls = capture_product(monkeypatch)
    result = invoke(profile, Model(decision("resume_task", target=run_id)), active_run_id=run_id)
    assert result["status"] == "awaiting_approval" and calls[0][-1] == "原始新建需求"
    assert calls[0][calls[0].index("--run-id") + 1] == run_id
