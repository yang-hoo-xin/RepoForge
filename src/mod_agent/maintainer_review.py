"""Build a maintainer-facing index of a verified patch from its source snapshots."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from difflib import SequenceMatcher


_DECLARATION = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|static|override|sealed|async|virtual|partial|abstract)\s+)+"
    r"(?:[\w.<>,?\[\] ]+\s+)?([A-Za-z_]\w*)\s*\("
)
_DIAGNOSTIC = re.compile(r"\b(?:AddWarning|Log(?:Error|Warning|Information)|WriteLine|Warn)\s*\(")
_OBSERVABLE = re.compile(r"\b(?:throw|return|yield|Distinct|GroupBy|TryAdd|ContainsKey|Dictionary|HashSet|List)\b")


def _group(line):
    if _DIAGNOSTIC.search(line):
        return "诊断输出"
    if _OBSERVABLE.search(line) or "=>" in line:
        return "返回值、集合与控制行为"
    return "其他实现改动"


def _locations(baseline, changed):
    groups = defaultdict(list)
    symbols = set()
    warnings = []
    for path, text in sorted(changed.items()):
        old = baseline[path]["text"].splitlines()
        new = text.splitlines()
        for kind, a, b, c, d in SequenceMatcher(None, old, new).get_opcodes():
            if kind == "equal":
                continue
            # 为什么要有它：分类依据是实际增删的行，同一代码块可同时涉及返回行为和日志行为。
            for side, lines, start, stop in (("before", old, a, b), ("after", new, c, d)):
                for index in range(start, stop):
                    line = lines[index].strip()
                    if not line or line in {"{", "}"}:
                        continue
                    group = _group(line)
                    groups[group].append({"path": path, "side": side, "line": index + 1, "text": line[:300]})
                    if side == "before" and group == "诊断输出":
                        warnings.append({"path": path, "line": index + 1})
            if path.lower().endswith(".cs"):
                for line in reversed(old[:a + 1]):
                    match = _DECLARATION.match(line)
                    if match:
                        symbols.add(match[1])
                        break
    return groups, symbols, warnings


def describe_candidate(state, candidate):
    baseline = state.load(state.contract["baseline_manifest_ref"])["files"]
    changed = candidate["files"]
    groups, symbols, warnings = _locations(baseline, changed)
    requirements = state.contract.get("task_requirements")
    request = requirements.get("original_request", "") if isinstance(requirements, dict) else ""
    intent, symptom = request, None
    if state.contract.get("revision_ref") or (
        isinstance(request, str) and request.startswith("Repair the same reported problem in the current repository.")
    ):
        # The historical task text is descriptive only; all proof still comes from bound source or check receipts.
        try:
            fields = json.loads(request.split("\n", 1)[1])
            intent = fields.get("maintainer_request") or fields.get("latest_user_request") or request
            symptom = fields.get("reported_problem") or (fields.get("historical_explanation") or {}).get("original_user_request")
        except (IndexError, AttributeError, ValueError):
            pass
    if not isinstance(intent, str):
        intent = ""
    references = []
    names = sorted(symbols)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\s*\(") if names else None
    if pattern:
        for path, row in sorted(baseline.items()):
            if path in changed or not path.lower().endswith(".cs"):
                continue
            for i, line in enumerate(row["text"].splitlines(), 1):
                if pattern.search(line):
                    references.append({"path": path, "line": i, "text": line.strip()[:220]})
    unknown = ["未逐一执行所有可能的调用路径。"]
    if warnings:
        unknown.append("补丁删除或替换了诊断输出。请核对旧告警是否需要保留；本视图未取得针对这些告警的独立判据。")
    return {
        "schema": "maintainer-candidate-review.v1",
        "intent": " ".join(intent.split())[:1200],
        "reported_problem": " ".join(symptom.split())[:1200] if isinstance(symptom, str) else None,
        "groups": [{"label": k, "changed_lines": len(rows), "examples": rows[:6]} for k, rows in groups.items()],
        "changed_paths": sorted(changed),
        "nearby_declarations": names,
        "possible_references": references[:8],
        "reference_matches": len(references),
        "unverified": unknown,
    }
