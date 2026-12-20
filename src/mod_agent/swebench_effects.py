"""Advisory Python source diagnostics. Only a behavioral check can establish a fix."""
from __future__ import annotations

import ast
from collections import defaultdict
from itertools import zip_longest

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (*_FUNCTIONS, ast.ClassDef)


def _without_docstrings(source: str) -> ast.Module:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (*_SCOPES, ast.Module)) and ast.get_docstring(node, clean=False) is not None:
            del node.body[0]
    return tree


def _definitions(scope):
    # 为什么要有它：条件分支和嵌套作用域的同名函数未必互相覆盖，只看本层直接声明。
    groups = defaultdict(list)
    for index, node in enumerate(scope.body):
        if isinstance(node, _SCOPES):
            groups[node.name].append((index, node))
    return groups


def _plain_function(node):
    # 为什么要有它：装饰器、默认值和注解可能在定义时注册、保存或执行函数相关的逻辑。
    return (isinstance(node, _FUNCTIONS) and not node.decorator_list
            and not node.args.defaults and not any(node.args.kw_defaults)
            and not node.returns and not getattr(node, "type_params", ())
            and not any(isinstance(arg, ast.arg) and arg.annotation for arg in ast.walk(node.args)))


def _references(statement, name):
    for node in ast.walk(statement):
        if (isinstance(node, ast.Name) and node.id == name
                or isinstance(node, ast.Attribute) and node.attr == name
                or isinstance(node, ast.Constant) and node.value == name):
            return True
    return False


def _shadowed(before, after, path):
    original = _definitions(before)
    for name, group in _definitions(after).items():
        old = original[name]
        if len(old) == len(group) == 1:
            previous, current = old[0][1], group[0][1]
            if type(previous) is type(current):
                yield from _shadowed(previous, current, path)
            continue
        if not old or len(group) < 2:
            continue
        (start, earlier), (end, later) = group[-2:]
        if not (_plain_function(earlier) and _plain_function(later)):
            continue
        if ast.dump(later) != ast.dump(old[-1][1]):
            continue
        if len(old) >= 2 and ast.dump(earlier) == ast.dump(old[-2][1]):
            continue
        if any(_references(stmt, name) for stmt in after.body[start + 1:end]):
            continue
        yield {
            "code": "shadowed_definition", "path": path, "name": name,
            "line": earlier.lineno, "overriding_line": later.lineno,
            "message": f"The unchanged definition of {name} at line {later.lineno} replaces "
                       f"the one at line {earlier.lineno}. Read and edit the active definition.",
        }


def assess_effects(changes: list[dict]) -> list[dict]:
    """Find suspicious edits in the net diff. No code from the target is executed."""
    hints = []
    for change in changes:
        path, old, new = change["path"], change["before_text"], change["after_text"]
        if not path.endswith(".py") or old == new:
            continue
        try:
            before, after = _without_docstrings(old), _without_docstrings(new)
            same = ast.dump(before) == ast.dump(after)
            if not same:
                hints.extend(_shadowed(before, after, path))
                continue
        except (SyntaxError, ValueError, RecursionError):
            # 为什么要有它：语法诊断已有独立入口，无法解析时不能凭空判断补丁无效。
            continue
        lines = new.splitlines(keepends=True)
        pairs = zip_longest(old.splitlines(keepends=True), lines)
        first = next(i for i, (left, right) in enumerate(pairs, 1) if left != right)
        hints.append({
            "code": "no_executable_change", "path": path,
            "line": min(first, max(1, len(lines))),
            "message": "The AST is unchanged apart from docstrings, comments or formatting. "
                       "If runtime behavior must change, inspect the implementation and rerun the reproduction.",
        })
    return hints
