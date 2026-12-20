"""Structural hints from Python source only. No historical inputs required."""

import pytest

from src.mod_agent.swebench_effects import assess_effects


def change(before, after, path="pkg/widget.py"):
    return {"path": path, "before_text": before, "after_text": after}


@pytest.mark.parametrize("old, new, line", [
    ("x = 0\n", "# new behavior\nx = 0\n", 1),
    ("def f():\n    return 1\n", "def f():\n    'Returns two.'\n    return 1\n", 2),
    ("class A:\n    'old'\n    pass", "class A:\n    'new'\n    pass", 2),
    ("'doc'\nasync def f(): pass", "'new'\nasync def f(): pass", 1),
    ("x = 0", "x=0", 1),
])
def test_non_executable_text_identifies_the_changed_location(old, new, line):
    hint, = assess_effects([change(old, new)])
    assert hint["code"] == "no_executable_change"
    assert hint["path"] == "pkg/widget.py" and hint["line"] == line
    assert "docstring" in hint["message"]


@pytest.mark.parametrize("prefix, indent", [("", ""), ("class A:\n", "    "), ("def build():\n", "    ")])
def test_inserted_function_points_to_the_unchanged_overriding_definition(prefix, indent):
    old = f"{indent}def format_value(self): return 1\n"
    new = f"{indent}def format_value(self): return 2\n{indent}def other(self): pass\n"
    hint, = assess_effects([change(prefix + old, prefix + new + old)])
    start = 1 + prefix.count("\n")
    assert hint["code"] == "shadowed_definition" and hint["name"] == "format_value"
    assert hint["line"] == start and hint["overriding_line"] == start + 2
    assert str(start + 2) in hint["message"]


@pytest.mark.parametrize("old, new", [
    ("def f(): pass", "def f(): pass\ndef f(): return 2"),
    ("def f(): pass", "@register\ndef f(): return 2\ndef f(): pass"),
    ("def f(): pass", "@overload\ndef f(): ...\ndef f(): pass"),
    ("def f(): pass", "def f(): return 2\nold = f\ndef f(): pass"),
    ("def f(): pass", "def f(x=register()): return 2\ndef f(): pass"),
    ("def f(): pass", "if enabled:\n    def f(): return 2\ndef f(): pass"),
    ("def f(): pass", "class X:\n    def f(): return 2\ndef f(): pass"),
    ("class A:\n    @property\n    def value(self): return 1",
     "class A:\n    @property\n    def value(self): return 1\n    @value.setter\n    def value(self, x): pass"),
    ("def f(): pass\ndef f(): return 2", "def f(): pass\ndef f(): return 2\nx = 1"),
    ("def f(): return 1", "def f():\n    'new'\n    return 2"),
    ("x = 'abc'", "x = 'xyz'"),
    ("x=1", "x=1"),
    ("x=1", "x=("),
    ("x=(", "x=1"),
])
def test_legitimate_uses_unrelated_changes_and_syntax_failures_are_not_shadowing(old, new):
    assert assess_effects([change(old, new)]) == []


def test_each_file_is_checked_without_importing_it():
    source = "raise ValueError('not imported')\n"
    hint, = assess_effects([
        change(source, source + "# change\n"),
        change("x=0", "x=1", "other.py"),
        change("x=0", "x = 0", "other.txt"),
    ])
    assert hint["path"] == "pkg/widget.py"
