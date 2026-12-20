"""Resolve what a user refers to after a verified explanation in the same workspace."""
from src.mod_agent.planning import repository_message

INSTRUCTION = (
    "上一项仓库调查已经结束。请根据最新的用户消息选择本轮工作范围 scope 和行动 followup。"
    "用户要求动手修复刚才调查的问题，即使补充了验收要求，选择 edit / repair_previous。"
    "用户另提了一个不同的问题要求修改，选择 edit / repair_other。请求另查原因，选择 inspect / explain。"
    "只有记录现象、讨论、引述或暂时不要处理时，选择 conversation / chat 并自然回应；"
    "修复对象或委托不确定时选择 uncertain / clarify 并提问。"
    "对于调查或修复，text 逐字引用当前用户委托的原话；其余情况在 text 中写回复。"
)

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["followup", "scope", "text"],
          "properties": {"followup": {"type": "string", "enum": ["repair_previous", "repair_other", "explain", "chat", "clarify"]},
                         "scope": {"type": "string", "enum": ["edit", "inspect", "conversation", "uncertain"]},
                         "text": {"type": "string", "minLength": 1, "maxLength": 1000}}}


def parse(value, latest, previous_id):
    if not isinstance(value, dict) or set(value) != {"followup", "scope", "text"}:
        raise ValueError("TASK_INTENT_ORDINARY_DELEGATION_INVALID")
    relation = value["followup"]
    if relation not in SCHEMA["properties"]["followup"]["enum"]:
        raise ValueError("TASK_INTENT_ORDINARY_DELEGATION_INVALID")
    intent = "repair" if relation in {"repair_previous", "repair_other"} else relation
    decision, proof = repository_message.parse({"scope": value["scope"], "intent": intent, "text": value["text"]}, latest)
    if relation == "repair_previous" and decision.get("delivery_goal") == "repair":
        # 为什么要有它：模型只判断用户指哪个问题；实际历史任务由同会话已验证的宿主绑定提供。
        decision["target_id"] = previous_id
    return decision, {**proof, "protocol": "bound-explanation-followup.v1", "followup": relation}
