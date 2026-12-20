"""Route a message when the host has already bound its only available repository."""
import hashlib
import re
from copy import deepcopy

from src.mod_agent.planning.investigation_scope import _QUOTED, source_only_request

PROTOCOL = 'bound-repository-message.v2'
SELECTION_PROTOCOL = 'bound-repository-message.v3'
TURN_PROTOCOL = 'bound-repository-message.v4'
NO_DELEGATION = 'no_delegation'
DELIVERY_GOALS = ('explain', 'repair')
SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['scope', 'intent', 'text'],
    'properties': {'scope': {'type': 'string', 'enum': ['conversation', 'inspect', 'edit', 'uncertain']},
                   'intent': {'type': 'string', 'enum': ['chat', 'clarify', *DELIVERY_GOALS]},
                   'text': {'type': 'string', 'minLength': 1, 'maxLength': 1000}},
}
INSTRUCTION = (
    '你接待正在一个已打开的仓库里聊天的用户。读完最新发言，判断此刻对方要的交付。'
    '用 scope 表示实际允许做什么，用 intent 表示如何回应，按以下配对返回 JSON。\n'
    'inspect + explain：需要查当前代码才能回答的具体问题，包括为什么出现某个现象、调用链、定位实现。'
    '要求保持源码原样、只看代码、不要执行或暂不发布，都可以同时委托调查。\n'
    'edit + repair：要求现在实现、修正或调整当前工程。用户可以限制修改和发布范围。\n'
    'conversation + chat：打招呼、只有一条现象记录、引述他人、将来可能做的事、一般知识，或明确说这次不用查看仓库。'
    '用用户的语言直接回应，在 text 写出实际聊天答复。回答概念时给一句具体解释。\n'
    'uncertain + clarify：只有确实缺少工作目标或对象时才在 text 问一个具体问题。\n'
    '例如“帮我确定本项目什么时候关闭连接，别改文件”选 inspect/explain；“先聊聊连接池通常有什么用”'
    '选 conversation/chat；“日志里又有连接错误了。先记录一下”选 conversation/chat；'
    '“给现有关闭流程加一个超时”选 edit/repair。\n'
    '判断以完整的最后一条用户发言及其限制为准；历史对话只是上下文。'
)
LITERAL_INSTRUCTION = 'explain 或 repair 的 text 只摘录该条发言中直接表达委托的原话，最多240字。不得用闲聊猜测当前仓库实现。'

DELIVERABLE_INSTRUCTION = (
    '先判断用户现在最后想拿到什么，再选本轮允许的范围。若要求先定位再修好、交补丁或继续完成修改，'
    '最终交付选 repair / edit。调查、测试和等待用户审阅都是交付补丁的中间步骤。'
    '若这次只让查因或只要解释，选 explain / inspect；将来才可能批准的修改不算本次委托。'
    '只记录现象、转述建议或撤回任务用 chat / conversation。授权有歧义用 clarify / uncertain。'
    'The deliverable is the last result requested NOW. Investigate then fix = repair. '
    'Investigate now, fix only after future approval = explain. '
    '历史用户消息可提供故障事实；只有最后一条用户消息能授权当前行动。'
)


def applies(context):
    projects = context['projects']
    return (context.get('delivery_goal_enabled') is True and not context.get('active_task_id')
            and not context['tasks'] and len(projects) == 1 and projects[0]['id'] == 'configured_project')


# 为什么要有它：有引文、否定、条件或备选目标时保留原有逐字摘录检查；这些信号只决定证据格式，不能派发任务。
_QUALIFIER = re.compile(
    r"不|别|勿|禁止|暂缓|或者|还是|另一个|如果|假如|转述|"
    r"\b(?:no|not|never|without|unless|until|if|or|except|instead|leave|only|another)\b|n['’]t\b", re.I)


def source_choice(latest):
    if len(latest) > 240 or not latest.strip() or _QUOTED.search(latest) or _QUALIFIER.search(latest):
        return None
    # Only the complete latest utterance is eligible. No extracted clause can silently omit a qualifier.
    return 'user_' + hashlib.sha256(latest.encode('utf-8')).hexdigest()[:12]


def current_turn_choice(latest, turn_key):
    # 为什么要有它：绑定整轮文本和当前请求身份，保留条件与否定，也避免要求模型复写长句或旧症状。
    return 'turn_' + hashlib.sha256((str(turn_key) + '\0' + latest).encode('utf-8')).hexdigest()[:16]


# These expressions can only veto a model-selected dispatch. They never select a task.
_PAUSE = re.compile(
    r'(?:先|暂时|现在)?(?:不用|不要|别|无需)(?:再)?(?:处理|动仓库|开始工作|查(?:、|看)|调查|排查)'
    r'|撤回(?:刚才|之前|本次|这次|.{0,5}委托)|取消(?:刚才|之前|本次|这次|.{0,5}任务)'
    r'|\b(?:cancel|withdraw|revoke) (?:my |the |that |this |our )?(?:previous |earlier )?(?:request|task|instruction|permission)'
    r"|\b(?:do not|don['’]t|no need to) (?:start|investigate|inspect|work on|touch the repo)"
    r'|\b(?:just|only) (?:recording|noting|quoting)\b', re.I)
_READ_ONLY = re.compile(
    r'(?:只读|(?:不要|不得|不许|不允许|不用|禁止|别|勿)(?:再|自行|直接)?'
    r'(?:改(?:动|写|代码|文件|源码)?|修改|编辑|修复|动(?:代码|文件|源码)))'
    r'|\b(?:read.only|no (?:edits|changes|patch)|(?:do not|don[\x27’]t|never) (?:edit|modify|patch|change (?:the )?(?:code|files|source)))\b'
    r'|(?:只有|等).{0,28}(?:批准|同意|确认).{0,18}(?:才|再)(?:开始)?(?:改|修|动)'
    r'|\b(?:only if|only after|until|if)\b[^.!?\n]{0,100}\b(?:approve|authorize|confirm|permission|approval)\b'
    r'[^.!?\n]{0,80}\b(?:edit|patch|fix|modify|change)\b', re.I)
_REPORTED_OR_CONDITIONAL = re.compile(
    r'\b(?:if|unless|someone said|they said|she said|he said|quoted|suggested|recommended)\b'
    r'|有人(?:说|建议|提议)|(?:同事|别人)(?:说|建议)|如果|假如|转述', re.I)
_ACTION_IN_DIRECT_CLAUSE = {
    'edit': re.compile(r'修复|修好|改好|修改|改成|补丁|实现|调整|添加|删除|\b(?:fix|repair|patch|implement|change|add|remove|update|edit|modify)\b', re.I),
    'inspect': re.compile(r'查|读|看|解释|原因|为什么|定位|\b(?:why|where|how|read|inspect|check|investigate|trace|explain|review|find)\b', re.I),
}
_DIRECT_REQUEST = re.compile(
    r'^\s*(?:(?:现在|本轮|这次|先|请你|我希望你|你能)\s*)*(?:请|麻烦|帮我|继续|查|读|看|解释|修复|修改)'
    r'|^\s*(?:(?:for now|now),?\s+)?(?:please|could you|can you|why|where|how|investigate|inspect|read|fix|repair|continue)\b', re.I)


def _permitted_scope(latest, scope):
    if scope not in {'inspect', 'edit'}:
        return True
    direct = _QUOTED.sub(lambda m: ' ' * len(m[0]), latest)
    if _PAUSE.search(direct) or (scope == 'edit' and
            (_READ_ONLY.search(direct) or source_only_request((latest,)))):
        return False
    if direct != latest or _REPORTED_OR_CONDITIONAL.search(direct):
        # A conditional or reported sentence cannot attest its own permission.
        return any(_DIRECT_REQUEST.search(sentence) and _ACTION_IN_DIRECT_CLAUSE[scope].search(sentence) and
                   not _REPORTED_OR_CONDITIONAL.search(sentence)
                   for sentence in re.split(r'[。！？.!?;；\n]', direct))
    return True


def selection_schema(choice):
    task = deepcopy(SCHEMA)
    task['required'] = ['intent', 'scope', 'text']
    task['properties'] = {
        'intent': {'type': 'string', 'enum': list(DELIVERY_GOALS),
                   'description': 'Final deliverable requested now: explanation, or a completed code change for review.'},
        'scope': {'type': 'string', 'enum': ['inspect', 'edit'],
                  'description': 'What the user presently permits in the repository.'},
        'text': {'type': 'string', 'enum': [NO_DELEGATION, choice]},
    }
    conversation = deepcopy(SCHEMA)
    conversation['properties']['intent']['enum'] = ['chat', 'clarify']
    return {'oneOf': [task, conversation]}


SELECTION_INSTRUCTION = (
    ' 本轮提供了 current_user_source_id，它仅表示最后一条完整用户原话。'
    '对明确委托的 explain 或 repair，在 text 选择这个 ID，不复述、不改写原话。'
    '如果原话没有明确委托当前工作，选择 chat 或 clarify 并自然答复；有疑问也可选择 no_delegation。'
    '选择来源不能替代对 scope 和 intent 的独立判断。'
)


def _literal_excerpt(text, latest):
    if len(text) <= 240 and text in latest:
        return text
    punctuation = '。！？.!?'
    if len(text) > 240 or text[-1] not in punctuation:
        return None
    stem = text[:-1]
    if not stem.strip() or latest.count(stem) != 1:
        return None
    start = latest.index(stem)
    end = start + len(stem)
    if end == len(latest):
        return latest[start:end]
    if latest[end] in punctuation:
        return latest[start:end + 1]
    return None


def parse(value, latest, *, choice=None, turn_key=None):
    if not isinstance(value, dict) or set(value) != {'scope', 'intent', 'text'}:
        raise ValueError('TASK_INTENT_ORDINARY_DELEGATION_INVALID')
    scope, intent, text = value['scope'], value['intent'], value['text']
    if (scope not in SCHEMA['properties']['scope']['enum'] or intent not in SCHEMA['properties']['intent']['enum']
            or not isinstance(text, str)
            or not text.strip() or len(text) > 1000):
        raise ValueError('TASK_INTENT_ORDINARY_DELEGATION_INVALID')
    proof = {'protocol': TURN_PROTOCOL if turn_key is not None else SELECTION_PROTOCOL if choice else PROTOCOL, 'scope': scope}
    repeats_user = text.strip() == latest.strip() or bool(choice and text in {choice, NO_DELEGATION})
    # 为什么要有它：模型决定意图和范围；宿主据两项一致性阻止讨论或只读调查升级为其他仓库操作。
    if scope == 'conversation':
        reply = text if intent == 'chat' and not repeats_user else '好的，我们先讨论。'
        return {'action': 'chat', 'reply': reply}, {**proof, 'kind': 'conversation'}
    if scope != {'explain': 'inspect', 'repair': 'edit'}.get(intent):
        question = (text if intent == 'clarify' and not repeats_user and len(text) <= 300
                    else '你希望我先查看当前仓库、修改代码，还是继续讨论？')
        return {'action': 'clarify', 'clarification': question, 'target_id': '', 'project_name': '',
                'delivery_goal': ''}, {**proof, 'kind': 'uncertain'}
    if choice and text == NO_DELEGATION:
        return {'action': 'clarify', 'clarification': '你希望我在当前仓库里具体做什么？', 'target_id': '',
                'project_name': '', 'delivery_goal': ''}, {**proof, 'kind': 'uncertain'}
    if choice:
        expected = current_turn_choice(latest, turn_key) if turn_key is not None else source_choice(latest)
        if text != choice or choice != expected:
            raise ValueError('TASK_INTENT_ORDINARY_DELEGATION_SOURCE_INVALID')
        literal = latest
        proof['source_id'] = choice
    else:
        literal = _literal_excerpt(text, latest)
    if literal is None:
        raise ValueError('TASK_INTENT_ORDINARY_DELEGATION_SOURCE_INVALID')
    if turn_key is not None and not _permitted_scope(latest, scope):
        return {'action': 'clarify', 'clarification': '请确认本轮希望我查看仓库还是进行修改，以及允许的范围。',
                'target_id': '', 'project_name': '', 'delivery_goal': ''}, {**proof, 'kind': 'scope_conflict'}
    # 为什么要有它：只对宿主已绑定的唯一仓库派发，模型的委托引用不能提供任意工作区或执行权限。
    return {'action': 'modify_project', 'target_id': 'configured_project', 'project_name': '',
            'clarification': '', 'delivery_goal': intent}, {**proof, 'kind': 'repository_request',
            'request_excerpt': literal, 'latest_user_offset': latest.index(literal),
            **({'model_excerpt': text} if not choice and literal != text else {})}
