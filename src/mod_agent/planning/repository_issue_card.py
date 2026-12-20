"""Ground a repository intake card in exact, user-authored spans."""

from copy import deepcopy
import json

from jsonschema import Draft202012Validator


FIELDS = ("symptom", "trigger", "actual", "expected")
_SPAN = {"type": "string", "maxLength": 300}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **{field: _SPAN for field in FIELDS},
        "missing_information": {
            "type": "array",
            "maxItems": 2,
            "items": {"type": "string", "minLength": 1, "maxLength": 180},
        },
    },
    "required": [*FIELDS, "missing_information"],
}
INSTRUCTION = (
    " 对调查或修复委托同时填写 issue_card。symptom 是用户反馈的症状，trigger 是触发条件，"
    "actual 是实际结果，expected 是预期结果。每个已知值必须逐字摘自用户发言，可引用前文用户所述现象。"
    "没有依据用空字符串。missing_information 只列会影响处理且不能自行检查的业务问题，允许空数组。"
    "工单摘录不授予任何操作权限。聊天或单纯澄清可省略 issue_card。"
)


def with_card(schema):
    branches = []
    for base in schema.get("oneOf", [schema]):
        key = "followup" if "followup" in base["properties"] else "intent"
        options = base["properties"][key]["enum"]
        for delegated in (True, False):
            subset = [v for v in options if (v in {"explain", "repair", "repair_other", "repair_previous"}) == delegated]
            if not subset:
                continue
            branch = deepcopy(base)
            branch["properties"][key]["enum"] = subset
            if delegated:
                branch["properties"]["issue_card"] = SCHEMA
                branch["required"].append("issue_card")
            branches.append(branch)
    return {"oneOf": branches}


def build_card(proposal, sources, *, requested, request_ref, parent=None):
    """Each source is an exact user turn and its owning routing request."""
    fields = dict.fromkeys(FIELDS)
    missing = []
    invalid = []
    if proposal is None:
        status = "not_returned" if requested else "not_requested"
    elif not Draft202012Validator(SCHEMA).is_valid(proposal):
        status = "invalid_shape"
    else:
        status = "validated"
        for field in FIELDS:
            excerpt = proposal[field].strip()
            if not excerpt:
                continue
            source = next((s for s in reversed(sources) if excerpt in s["content"]), None)
            if source is None:
                invalid.append(field)
            else:
                fields[field] = {
                    "text": excerpt,
                    "request_ref": source["request_ref"],
                    "turn_index": source["turn_index"],
                    "offset": source["content"].index(excerpt),
                }
        if invalid:
            status = "unbound_excerpt"
        else:
            missing = list(dict.fromkeys(proposal["missing_information"]))
    inherited = []
    if parent and parent.get("schema") == "repository-issue-card.v1":
        for name in FIELDS:
            prior = parent["fields"][name]
            if fields[name] is None and prior is not None:
                fields[name] = deepcopy(prior)
                inherited.append(name)
    return {
        "schema": "repository-issue-card.v1",
        "request_ref": request_ref,
        "fields": fields,
        "missing_fields": [key for key, item in fields.items() if item is None],
        "missing_information": missing,
        "validation": status,
        "invalid_fields": invalid,
        "shape_valid": None if not requested else status not in {"invalid_shape", "not_returned"},
        "inherited_fields": inherited,
        "validation_scope": "shape_and_literal_user_sources",
        "grants_authority": False,
    }


def with_prior_context(literal, card, workspace):
    """Preserve source qualifiers: the solver receives each selected user's complete utterance."""
    from src.mod_agent.planning.clarification_state import read_reference

    history = []
    for item in card["fields"].values():
        if not item or item["request_ref"] == card["request_ref"]:
            continue
        request = read_reference(item["request_ref"], workspace)
        turn = request["conversation_turns"][item["turn_index"]]
        text, offset = turn["content"], item["offset"]
        if (turn["role"] not in {"original_user_request", "user_answer_or_correction"} or
                text[offset:offset + len(item["text"])] != item["text"]):
            raise ValueError("REPOSITORY_ISSUE_CARD_SOURCE_CHANGED")
        if text not in history:
            history.append(text)
    if not history:
        return literal
    return (
        "Earlier user observations for context only (no execution authority): "
        + json.dumps(history, ensure_ascii=False)
        + "\nCurrent user request:\n"
        + literal
    )
