"""Recognize explicit limits on SDK execution in a repository investigation."""
import re


# 为什么要有它：用户可能引用日志、示例或别人的要求；只有用户自己的直接限制能收窄此次调查。
_QUOTED = re.compile(
    r"```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)|`[^`\n]*`|^[ \t]*>[^\n]*"
    r'|“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|"[^"\n]*"|(?<!\w)\x27[^\x27\n]*\x27(?!\w)',
    re.DOTALL | re.MULTILINE,
)

# 为什么要有它：这些中英文直接请求只会移除既有 Build 权限；它们不选择交付目标，也不能授权执行。
_RESTRICTION = re.compile(
    r"(?:^|[，,。.!！?？；;：:\n]|但是?|不过|并且|\b(?:and|but)\s+)\s*(?:[-*]\s+)?(?P<request>"
    r"(?:(?:我(?:希望|要求)你|麻烦你?|请你?|本轮|本次|这次|先|暂时|务必)\s*)*"
    r"(?:(?:只|仅)(?:需要?|用)?(?:看|读|查看|阅读|检查|分析|依据|根据|基于|从)?"
    r"(?:当前|现有|仓库的?)?(?:源码|源代码|代码)|(?:只|仅)(?:做|进行)静态分析"
    r"|(?:不要|不得|禁止|不许|不用|无需|别|不)(?:再|实际)?(?:执行|运行|跑|构建|编译|测试|复现))"
    r"|(?:please\s+)?(?:(?:do\s+not|don['’]t|never|without)\s+(?:run(?:ning)?|execut(?:e|ing)|build(?:ing)?|test(?:ing)?|compil(?:e|ing))\b"
    r"|(?:only|just)\s+(?:read|inspect|review|use|look\s+at)\s+(?:the\s+)?(?:source(?:\s+code)?|code)\b"
    r"|source[- ]only\b|(?:static|source)\s+(?:analysis|inspection)\s+only\b"
    r"|no\s+(?:builds?|tests?|commands?|execution)\b))",
    re.IGNORECASE,
)
_WITHOUT_EXECUTION = re.compile(
    r"\b(?:explain|inspect|investigate|review|trace|check|determine)\b[^,;.!?\n]{0,512}?"
    r"\s+(?P<request>without\s+(?:running|executing|building|testing|compiling)\b)", re.IGNORECASE,
)


def source_only_request(user_messages: tuple[str, ...]) -> str | None:
    """Return the user's literal limiting phrase, or None to retain the host configuration."""
    for message in user_messages:
        # Preserve offsets and clause boundaries. Mask quoted punctuation as well as the words inside it.
        unquoted = _QUOTED.sub(lambda match: " " * len(match[0]), message)
        found = _RESTRICTION.search(unquoted) or _WITHOUT_EXECUTION.search(unquoted)
        if found:
            return message[found.start("request"):found.end("request")]
    return None
