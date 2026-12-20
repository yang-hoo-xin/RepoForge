"""A public, model-authored regression check. Only the isolated runner executes it."""
from __future__ import annotations

import ast
import base64
import hashlib
import json

MAX_BYTES = 4096
MARKER = "REPOFORGE_ASSERTION "
BRIDGE_NAME = "test_repoforge_probe.py"


def pytest_entry(source: str) -> str | None:
    """Use pytest only for one ordinary uncalled test function."""
    body = ast.parse(source).body
    tests = [node.name for node in body if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]
    if len(tests) != 1:
        return None
    # 为什么要有它：显式调用、顶层断言与主程序入口都属于现有脚本，不能自动再执行一次。
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant):
            continue
        return None
    return tests[0]


def validate_test(source: str) -> str:
    """Accept ordinary Python with an observable assert, including teardown."""
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > MAX_BYTES:
        raise ValueError(f"Supply a complete test of at most {MAX_BYTES} UTF-8 bytes.")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid test syntax: {exc}") from exc
    if not any(isinstance(a, ast.Assert) and any(isinstance(n, ast.Name) for n in ast.walk(a.test))
               for a in ast.walk(tree)):
        raise ValueError("Use Python assert to check the result of calling the repository API.")
    return hashlib.sha256(source.encode()).hexdigest()


# 为什么要有它：隔离进程保留原脚本执行顺序，按位置记录实际执行的断言，清理异常或跳过失败点不能算通过。
_DRIVER = r"""
import ast, base64, hashlib, json, sys, traceback
bridge, selected, entry = sys.argv[1:4]
del sys.argv[1:4]
source = base64.b64decode(sys.argv.pop())
digest = hashlib.sha256(source).hexdigest()
tree = ast.parse(source.decode("utf-8"), "<reproduction>")
reached, failures = set(), []
visited = {}
api_calls = {}
probe_depth = 0
def profile(frame, event, arg):
    global probe_depth
    filename = frame.f_code.co_filename
    if filename == "<reproduction>":
        probe_depth += int(event == "call") - int(event == "return")
    # 为什么要有它：框架自身也可能来自当前仓库，收集、调度和报告不能替代复现脚本的项目调用。
    if event == "call" and probe_depth and filename.startswith(("/testbed/", "/repo/")) and filename != bridge:
        path = filename.split("/", 2)[-1]
        visited.setdefault(path, None)
        if (frame.f_back and frame.f_back.f_code.co_filename == "<reproduction>"
                and frame.f_code.co_name != "<module>" and len(api_calls) < 12):
            api_calls.setdefault((path, frame.f_code.co_firstlineno, frame.f_code.co_name), None)

facts = {"test_sha256": digest, "runner": "pytest" if bridge else "script",
         "test_path": selected[len("/testbed/"):] if bridge else None}
def capture(x):
    if type(x) in (str, bytes):
        facts["actual"] = repr(x[:320])[:320]
    elif type(x) in (float, bool, type(None)) or (type(x) is int and x.bit_length() < 1000):
        facts["actual"] = repr(x)
    return x

def witness(site, result):
    passed = bool(result)
    reached.add(site)
    if not passed:
        failures.append(site)
    return passed

def instrument(name, args, template):
    call = ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=args, keywords=[])
    return ast.copy_location(call, template)

for node in ast.walk(tree):
    if not isinstance(node, ast.Assert) or not any(isinstance(n, ast.Name) for n in ast.walk(node.test)):
        continue
    site = "%s:%s" % (node.lineno, node.col_offset)
    if isinstance(node.test, ast.Compare):
        node.test.left = instrument("__observe_value", [node.test.left], node.test.left)
    node.test = instrument("__observe_assertion", [ast.Constant(value=site), node.test], node.test)

program = compile(ast.fix_missing_locations(tree), "<reproduction>", "exec")
def execute(namespace):
    namespace.update(__observe_value=capture, __observe_assertion=witness)
    sys.setprofile(profile)
    try:
        exec(program, namespace)
    finally:
        sys.setprofile(None)

def assertion_site(error):
    frame = traceback.extract_tb(error.__traceback__)[-1]
    if failures and frame.filename == "<reproduction>" and int(failures[-1].split(":")[0]) == frame.lineno:
        return failures[-1]

def install(namespace):
    with open(selected, "rb") as f:
        exec(compile(f.read(), selected, "exec"), namespace)
    namespace.setdefault("pytest", pytest)
    execute(namespace)

def run_pytest():
    reports, failed_sites = [], []
    class Evidence:
        def pytest_collection_modifyitems(self, items):
            if len(items) != 1:
                raise pytest.UsageError("Expected exactly one collected reproduction")
        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_call(self, item):
            facts["fixtures"] = sorted(item.funcargs)[:24]
            sys.setprofile(profile)
        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_makereport(self, item, call):
            sys.setprofile(None)
            if call.when == "call" and call.excinfo and isinstance(call.excinfo.value, AssertionError):
                failed_sites.append(assertion_site(call.excinfo.value))
        def pytest_runtest_logreport(self, report):
            reports.append((report.when, "xfail" if hasattr(report, "wasxfail") else report.outcome))
    rc = pytest.main(["-q", "-p", "no:cacheprovider", "--tb=short", "--assert=plain",
                      bridge + "::" + entry], plugins=[Evidence()])
    facts["phases"] = reports[:3]
    if rc == 0 and reports == [("setup","passed"),("call","passed"),("teardown","passed")] and reached and not failures:
        facts["assertion"] = "passed"
    if (rc == 1 and reports == [("setup","passed"),("call","failed"),("teardown","passed")]
            and failed_sites and failed_sites[0] and len(failures) == 1):
        facts.update(assertion="failed", failed_at=failed_sites[0])

facts["assertion"] = "error"
try:
    if bridge:
        import pytest
        if getattr(pytest, "__version__", None) in (None, "", "unknown"):
            from importlib.metadata import version
            pytest.__version__ = version("pytest")
        run_pytest()
    else:
        execute({"__name__": "__main__"})
        if reached and not failures:
            facts["assertion"] = "passed"
except AssertionError:
    if not bridge and assertion_site(sys.exc_info()[1]):
        facts.update(assertion="failed", failed_at=failures[-1])
    traceback.print_exc(limit=4, file=sys.stdout)
except BaseException:
    traceback.print_exc(limit=4, file=sys.stdout)
finally:
    sys.setprofile(None)
if not visited and facts["assertion"] != "error":
    facts["assertion"] = "no_project_code"
facts["reached"] = sorted(reached)[:64]
facts["project_files"] = list(visited)[-8:]
facts["api_calls"] = list(api_calls)
print("\nREPOFORGE_ASSERTION " + json.dumps(facts, ensure_ascii=True), flush=True)
sys.exit({"passed": 0, "failed": 1}.get(facts["assertion"], 2))
"""


def reproduction_argv(source: str, *, bridge: str = "", selected: str = "", entry: str = "") -> list[str]:
    validate_test(source)
    return ["-c", _DRIVER, bridge, selected, entry, base64.b64encode(source.encode()).decode("ascii")]


def observe(receipt: dict, source: str) -> dict:
    """A return code alone is never a behavioral result."""
    bad = {"assertion": "error"}
    if receipt["status"] != "completed":
        return bad
    lines = receipt["public_output_tail"].splitlines()
    if not lines or not lines[-1].startswith(MARKER):
        return bad
    try:
        facts = json.loads(lines[-1][len(MARKER):])
    except ValueError:
        return bad
    if not isinstance(facts, dict) or facts.get("test_sha256") != validate_test(source):
        return bad
    runner = facts.get("runner", "script")
    details = {"runner": runner, "fixtures": facts.get("fixtures", []), "test_path": facts.get("test_path"),
               "api_calls": facts.get("api_calls", [])}
    if not facts.get("reached"):
        details["diagnostic"] = ("No assertion reached. Check collection, setup and fixtures."
                                 if runner == "pytest" else "No assertion reached. Invoke the function and check setup.")
    bad.update(details)
    verdict = facts.get("assertion")
    code = receipt["exit_code"]
    if (type(code) is not int or (verdict, code) not in (("failed", 1), ("passed", 0))
            or not facts.get("project_files")):
        return {**bad, "assertion": "no_project_code" if verdict == "no_project_code" else "error"}
    sites = facts.get("reached")
    if not isinstance(sites, list) or not sites or not all(isinstance(s, str) and s for s in sites):
        return bad
    if verdict == "failed" and facts.get("failed_at") not in sites:
        return bad
    return {**details, "assertion": verdict, "actual": facts.get("actual"), "project_files": facts["project_files"],
            "reached": sites, "failed_at": facts.get("failed_at")}


def behavior_state(history: list[dict], baseline: str, candidate: str | None) -> str:
    """Derive proof only from a failing baseline and its exact replay on the current revision."""
    locked = None
    failed_at = None
    state = "not_run"
    for row in history:
        if row["event"] != "reproduction":
            continue
        identity = (row["test_sha256"], row["image_id"], row.get("test_path"))
        verdict = row["assertion"]
        if verdict in ("passed", "failed") and (
            row["status"] != "completed" or type(row["exit_code"]) is not int
            or row["exit_code"] != int(verdict == "failed")
        ):
            raise ValueError("Contradictory reproduction receipt")
        if row["revision"] == baseline:
            if locked is not None:
                raise ValueError("Cannot replace a reproduced failure")
            if verdict == "failed":
                failed_at = row.get("failed_at")
                if not failed_at or failed_at not in row.get("reached", ()):
                    raise ValueError("Missing original failing assertion")
                locked, state = identity, "reproduced"
            else:
                state = "baseline_passed" if verdict == "passed" else "error"
        elif locked != identity:
            raise ValueError("Reproduction changed or lacks a failing baseline")
        elif row["revision"] == candidate:
            state = verdict if verdict in ("passed", "failed") else "error"
            if failed_at and state == "passed" and failed_at not in row.get("reached", ()):
                state = "error"
    return state
