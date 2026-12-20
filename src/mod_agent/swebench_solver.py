"""Bounded local model repair of a prepared SWE-bench Lite snapshot."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from jsonschema import Draft202012Validator

from src.libs.llm.agent_turn import (
    AgentMessage,
    AgentToolDefinition,
    AgentTurnRequest,
    OllamaChatAgentAdapter,
    _LoopbackHttpJsonSender,
    validate_loopback_http_base_url,
)

from .knowledge.snapshot_bm25 import is_test_module, related_tests
from .local_entry import _read_ollama_model_identity
from .swebench_effects import assess_effects
from .swebench_prediction import export_prediction
from .swebench_proof import behavior_state, pytest_entry, validate_test
from .swebench_public_check import run_public_check, validate_public_check
from .task_agent_loop import (
    PreparedTaskAction,
    TaskActionInputError,
    TaskAgentAction,
    TaskCandidateReadinessError,
    TaskCandidateRevisionInputError,
    run_task_agent_loop,
)
from .task_agent_v2_state import TaskAgentV2State, TaskAgentV2StateError, _no_links
from .task_completion import RepairProgress


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=True, allow_nan=False, indent=2)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _public_check(config, instance):
    if config is None:
        return None
    return validate_public_check(_load(config), instance)


class LiteTask:
    PUBLIC_LIMIT = 6

    def __init__(self, state, allowed, check, out, deadline, *, prove_repair=False):
        self.state = state
        self.allowed = allowed
        self.public = check
        self.out = out
        self.deadline = deadline
        self.views = {}
        self.check_index = 0
        self.progress = RepairProgress.initial(public=check is not None, prove_repair=prove_repair)
        self.baseline = state.contract["baseline_manifest_ref"]
        self.test = None
        self.invalid_tests = {}
        self.syntax_report = {"status": "no_edit", "scope": "changed Python files"}
        self.history = []
        self.examples = related_tests(state.materialize(self.baseline),
                                      state.contract["task_requirements"]["original_request"]) if prove_repair else []
        self.opened = set()
        self.read_examples = set()
        self.example_results = {}
        self.test_path = None
        self.locked_path = None
        self.seen_evidence = set()
        self.seen_calls = set()
        self.idle = self.repeats = self.last_evidence_turn = self.last_turn = 0
        self.last_evidence = None
        self.last_read = None
        self.redirects = 0

    def suggestions(self):
        return [row for row in self.examples if (row["path"], row["line"]) not in self.opened]

    def _test_context(self):
        targets = [s for s in self.public["argv"] if s.split("::")[0].endswith(".py") and "\n" not in s]
        return {"test_suggestions": self.suggestions()[:2],
                "environment": {"python": self.public["python"], "offline": True,
                                "public_regression": targets[:4], "test_path": self.test_path}}

    def evidence(self, turn, results, calls):
        """Assess only the returns actually retained for the next decision."""
        if turn <= self.last_turn:
            return None
        self.last_turn = turn
        facts, repeated, names = set(), False, []
        for item in results:
            name = item["name"]
            names.append(name)
            output = item["output"]
            value = output.get("value", {})
            version = output.get("version_identity")
            record = calls.get(item.get("call_id"), {})
            signature = (name, version or self.state.current_revision_ref, record.get("arguments_sha256"))
            repeated |= signature in self.seen_calls
            self.seen_calls.add(signature)
            if name == "Read" and value.get("line_window"):
                window = value["line_window"]
                end = window.get("end_line")
                if end:
                    facts.update(("line", version, value["path"], n)
                                 for n in range(window["start_line"], end + 1))
                self.last_read = {"path": value["path"], "revision": version, "lines": window,
                                  "call_id": item["call_id"]}
            elif name == "Search":
                hits = {("hit", version, m["path"], m.get("line")) for m in value.get("matches", [])}
                repeated |= bool(hits) and hits <= self.seen_evidence
                facts.update(hits)
            elif name == "Edit":
                if value.get("candidate_ref"):
                    facts.add(("patch", value.get("source_identity", value["candidate_ref"])))
                    repeated |= not bool(facts - self.seen_evidence)
                elif "candidate_has_no_changes" in str(output.get("argument_errors", [])):
                    repeated = True
            elif name == "Run":
                repeated |= value.get("status") in ("unchanged_test", "example_reused")
                if value.get("example_result"):
                    facts.add(("example", value["example"], value["example_result"]["status"]))
                if value.get("status") == "test_required":
                    facts.add(("test_diagnostic", value.get("message")))
                # 为什么要有它：失败的实测同样能提供新线索；重复展示原日志、空计划或工具换名不能清零。
                if "baseline" in value and value["baseline"].get("status") != "limit":
                    original = value["baseline"]
                    facts.add(("probe", value.get("test_sha256"), original.get("test_path"),
                               original.get("status"), original.get("assertion"), original.get("failed_at")))
                if value.get("candidate") or value.get("regression"):
                    facts.add(("verification", version, value.get("behavior_check"), value.get("public_check")))
                if value.get("status") == "completed":
                    facts.add(("public", version, value.get("exit_code")))
        fresh = facts - self.seen_evidence
        if fresh:
            self.seen_evidence.update(fresh)
            self.last_evidence_turn = turn
            self.last_evidence = {"kinds": sorted({f[0] for f in fresh}),
                                  "calls": [r["call_id"] for r in results]}
            self.idle = self.repeats = 0
        else:
            self.idle += 1
            self.repeats += int(repeated)
        if self.idle == 2:
            self.redirects += 1
        return {"event": "progress", "turn": turn, "actions": names,
                "new_evidence": sorted({f[0] for f in fresh}), "repeat": repeated,
                "idle_turns": self.idle, "redirect": self.idle == 2}

    def stop_check(self):
        if time.monotonic() >= self.deadline:
            return {"code": "LITE_TIME_LIMIT"}
        # 为什么要有它：先允许改换方向和缩小阅读范围。连续没有新证据且重复已知动作才在下次推理前停止。
        if self.idle >= 5 and self.repeats >= 2:
            return {"code": "LITE_NO_PROGRESS", "idle_turns": self.idle,
                    "repeated_turns": self.repeats, "last_evidence_turn": self.last_evidence_turn}
        return None

    def _read_args(self, args):
        if not args and self.suggestions():
            first = self.suggestions()[0]
            return {k: first[k] for k in ("path", "line", "lines")}
        if "path" not in args:
            raise TaskActionInputError(("Select a current source path returned by Search.",))
        return args

    def next_step(self):
        # 为什么要有它：最后一次通过仍能交接，但不能继续建议已经没有额度的公开检查。
        if self.check_index >= self.PUBLIC_LIMIT and self.progress.blocker:
            return "Public check budget exhausted. No further public runs are available; keep the patch for independent evaluation."
        if self.progress.behavior_check is not None:
            if self.progress.syntax == "failed":
                return "Fix the syntax error in the current source with Edit."
            if self.test is None:
                if self.suggestions() and (not self.test_path or self.idle >= 2):
                    return "Use Read with {} to open an existing test and its fixture locations."
                return "Run a short assertion using the project's API and existing test setup."
            if self.progress.behavior_check == "reproduced":
                return "The original failed your assertion. Read the implementation and Edit it. The same assertion runs automatically."
            if self.progress.behavior_check == "error":
                return "The frozen test could not complete on this patch. Inspect its error, revise with Edit or retry Run without arguments."
        return self.progress.next_step()

    def search_input(self, args):
        # 为什么要有它：只有派发前已知的游标错误可以纠正，不能把权限错误或执行异常当成可重试的输入。
        revision = self.state.current_revision_ref
        query, prefix = args["query"], args.get("prefix")
        self.state.validate_read_request(revision, query=query, path_prefix=prefix)
        try:
            self.state.search_page_offset(revision, query, "target", prefix, args.get("cursor"))
        except TaskAgentV2StateError as exc:
            if exc.code != "invalid_search_cursor":
                raise
            raise TaskActionInputError((
                "Omit cursor for a new Search. Only reuse next_cursor for the same query, prefix and revision.",
            )) from exc
        return args

    def search(self, args):
        value = self.state.search_source(
            self.state.current_revision_ref,
            args["query"],
            max_matches=10,
            path_prefix=args.get("prefix"),
            cursor=args.get("cursor"),
            paged=True,
        )
        return {
            **(self._test_context() if self.examples and not self.test else {}),
            "total_matches": value["total_matches"],
            "next_cursor": value.get("next_cursor"),
            "matches": [
                {k: v for k, v in row.items() if k in {"path", "line", "text", "match_kind"}}
                for row in value["matches"]
            ],
        }

    def read(self, args):
        revision = self.state.current_revision_ref
        page = self.state.read_source(
            revision, args["path"], start_line=args.get("line", 1), line_count=args.get("lines", 45)
        )
        self.views.setdefault((revision, args["path"]), []).append(page)
        result = {k: page[k] for k in ("path", "line_window", "text", "truncated")}
        result["editable"] = args["path"] in self.allowed
        if self.progress.behavior_check is not None and is_test_module(args["path"]):
            self.test_path = args["path"]
            start, end = page["line_window"]["start_line"], page["line_window"]["end_line"]
            matched = [row for row in self.examples if row["path"] == self.test_path
                       and end and start <= row["line"] <= end]
            self.opened.update((row["path"], row["line"]) for row in matched)
            result.update(self._test_context(), selected_tests=matched[:2])
            # 为什么要有它：只看到函数体常会漏掉测试实际导入的对象，导入语句也必须来自同一公开快照。
            try:
                tree = ast.parse(self.state.materialize(revision)[self.test_path])
                for scope in [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]:
                    for method in scope.body:
                        if (isinstance(method, ast.FunctionDef) and method.name.startswith("test")
                                and end and start <= method.lineno <= end):
                            node = method.name if scope is tree else scope.name + "::" + method.name
                            self.read_examples.add((self.test_path, node))
                used = set(re.findall(r"\b\w+\b", page["text"]))
                result["imports"] = [ast.unparse(node)[:200] for node in tree.body
                                     if isinstance(node, (ast.Import, ast.ImportFrom))
                                     and any((a.asname or a.name.split(".")[0]) in used for a in node.names)][:6]
            except (SyntaxError, ValueError, RecursionError):
                pass
        elif self.examples and not self.test and not self.test_path:
            result.update(self._test_context())
        cursor = page.get("next_read")
        if cursor and "start_line" in cursor:
            result["next_read"] = {"path": args["path"], "line": cursor["start_line"], "lines": cursor["line_count"]}
        return result

    def edit_input(self, args):
        path = args["path"]
        if path not in self.allowed:
            raise PermissionError("Edit is outside the registered production Python file list")
        current = self.state.current_revision_ref
        page = next(
            (v for v in reversed(self.views.get((current, path), [])) if args["before"] in v["text"]), None
        )
        if page is None:
            raise TaskCandidateRevisionInputError(
                ("Read the exact current source and copy a unique preimage from that window.",)
            )
        if args["before"] == args["after"]:
            raise TaskCandidateRevisionInputError((
                "candidate_has_no_changes", "The replacement is identical. " + self.next_step(),
            ))
        edits = [
            {
                "path": path,
                "before_text": args["before"],
                "after_text": args["after"],
                "source_view_ref": page["source_view_ref"],
            }
        ]
        try:
            self.state.validate_submission(current, edits)
        except TaskAgentV2StateError as error:
            if error.code not in {
                "before_text_not_unique",
                "before_text_not_found",
                "candidate_has_no_changes",
                "before_text_outside_read_window",
            }:
                raise
            raise TaskCandidateRevisionInputError((error.code,)) from error
        return edits

    def edit(self, edits):
        previous = self.state.current_revision_ref
        result = self.state.submit(
            previous, edits, model_origin={"source": "swebench_lite_local_solver"}
        )
        candidate = result["candidate_ref"]
        changes = self.state.changes_from_baseline(candidate)
        self.syntax_report = self._syntax_report(candidate, changes)
        self.progress = self.progress.edited(candidate, has_patch=bool(changes), errors=bool(self.syntax_report["errors"]))
        if self.progress.behavior_check is not None:
            self.progress = replace(self.progress, behavior_check=behavior_state(self.history, self.baseline, candidate))
        effects = [] if self.syntax_report["errors"] else assess_effects(changes)
        self.history.append({"event": "edit", "effects": effects, **self.progress.delivery(explicit_finish=False)})
        report = {**self.syntax_report, "path": edits[0]["path"], "effects": effects,
                  "source_identity": result["candidate_source_id"]}
        if effects:
            issue = effects[0]
            line = issue.get("overriding_line", issue["line"])
            report["current_source"] = self.read({"path": issue["path"], "line": max(1, line - 5), "lines": 13})
        if self.test is not None and self.progress.syntax == "passed":
            report["verification"] = self.public_run({})
            if self.progress.blocker and "current_source" not in report:
                # 为什么要有它：失败后立即给出本次实际修改处的可编辑窗口，避免沿用父版本片段。
                path = edits[0]["path"]
                original = self.state.materialize(previous)[path]
                line = original[:original.index(edits[0]["before_text"])].count("\n") + 1
                content = self.state.materialize(candidate)[path]
                start = max(1, min(line, len(content.splitlines())) - 5)
                report["current_source"] = self.read({"path": path, "line": start, "lines": 17})
        return {**report, "next_step": self.next_step()}

    def syntax(self, _args):
        return {**self.syntax_report, "next_step": self.next_step()}

    def _syntax_report(self, candidate, changes):
        # 为什么要有它：失败处的原文和编辑凭证必须来自同一版，仍由原来的读取窗口和预算约束。
        errors = []
        for change in changes:
            path = change["path"]
            try:
                ast.parse(change["after_text"], filename=path)
            except (SyntaxError, ValueError) as exc:
                line = getattr(exc, "lineno", None)
                error = {"path": path, "line": line, "column": getattr(exc, "offset", None), "message": str(exc)}
                if not errors and line and path in self.allowed:
                    error["current_source"] = self.read({"path": path, "line": max(1, line - 12), "lines": 19})
                errors.append(error)
        return {
            "scope": "host Python syntax only",
            "candidate_ref": candidate,
            "checked": len(changes),
            "errors": errors,
        }

    def _execute(self, revision, test=None, *, example=None):
        # 为什么要有它：原版复现、候选复验和公开回归共用同一个派发点、镜像、截止时间和执行上限。
        if self.check_index >= self.PUBLIC_LIMIT:
            return {"status": "limit", "revision": revision, "exit_code": None,
                    "public_output_tail": f"Public check limit ({self.PUBLIC_LIMIT}) reached.", "next_step": self.next_step()}
        self.check_index += 1
        log = self.out / f"public-{self.check_index}.log"
        with tempfile.TemporaryDirectory(prefix="rf-lite-public-") as tmp:
            root = Path(tmp).resolve()
            for relative, content in self.state.materialize(revision).items():
                path = root / relative
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Invalid public snapshot path")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode("utf-8"))
            anchor = self.locked_path if self.test is not None else self._anchor(test)
            options = {"reproduction": test} if test is not None else {}
            if test is not None and anchor:
                options["test_path"] = anchor
            if example is not None:
                options["example"] = example
            receipt = run_public_check(source_root=root, check=self.public, log=log, deadline=self.deadline, **options)
        event = {"event": "run", "revision": revision, "log": log.name,
                 "status": receipt["status"], "exit_code": receipt["exit_code"],
                 "image_id": self.public["image_id"]}
        if log.is_file():
            digest = hashlib.sha256()
            with log.open("rb") as stream:
                for block in iter(lambda: stream.read(65536), b""):
                    digest.update(block)
            event["log_sha256"] = digest.hexdigest()
        if test is not None:
            event.update(event="reproduction", test_sha256=validate_test(test),
                         assertion=receipt.get("assertion", "error"),
                         test_path=anchor, runner=receipt.get("runner", "pytest" if anchor else "script"),
                         fixtures=receipt.get("fixtures", []), api_calls=receipt.get("api_calls", []),
                         failed_at=receipt.get("failed_at"), reached=receipt.get("reached", []))
        elif example is not None:
            event["example"] = "::".join(example)
        self.history.append(event)
        if test is not None:
            status = behavior_state(self.history, self.baseline, self.state.current_candidate_ref)
            self.progress = replace(self.progress, behavior_check=status)
        elif example is None and self.progress.has_patch:
            self.progress = self.progress.checked(revision, receipt)
        return {**receipt, "revision": revision}

    def _anchor(self, test):
        if test is None or not pytest_entry(test):
            return None
        return self.test_path or (self.examples[0]["path"] if self.examples else None)

    def _verify_behavior(self, supplied):
        if self.test is not None and supplied not in (None, self.test):
            return {"status": "test_locked", "message": "The original failure is frozen. Use Run without arguments."}
        observed = {}
        if self.test is None:
            # 为什么要有它：测试名只允许试跑已读过的唯一公开用例，已有绿测不能代替故障证明。
            if isinstance(supplied, str) and supplied.isidentifier() and supplied.startswith("test"):
                matches = [e for e in self.read_examples if e[1].split("::")[-1] == supplied]
                if len(matches) != 1:
                    return {"status": "test_required", "message": "Read the named test first, or supply a standalone test with assert."}
                example = matches[0]
                if example in self.example_results:
                    return {"status": "example_reused", "message": "Example already run on the original. Adapt its setup into a failing assertion."}
                receipt = self._execute(self.baseline, example=example)
                if receipt["status"] == "completed":
                    self.example_results[example] = receipt["exit_code"]
                return {"example": "::".join(example), "example_result": receipt,
                        "message": "This checks the existing example only. Supply Python code asserting the reported behavior."}
            try:
                digest = validate_test(supplied)
            except ValueError as exc:
                return {"status": "test_required", "message": str(exc)}
            key = (digest, self._anchor(supplied))
            if key in self.invalid_tests:
                return {"status": "unchanged_test", "previous_result": self.invalid_tests[key],
                        "message": "This test did not reproduce the bug. Read another example or change the failing setup."}
            script = self.out / f"test-{digest}.txt"
            if not script.exists():
                with script.open("xb") as stream:
                    stream.write(supplied.encode())
            observed["test_sha256"] = digest
            observed["baseline"] = self._execute(self.baseline, supplied)
            if self.progress.behavior_check != "reproduced":
                baseline = observed["baseline"]
                if baseline.get("status") == "completed":
                    self.invalid_tests[key] = baseline
                problem = baseline.get("assertion")
                if problem == "passed":
                    message = "The original already passes. Exercise the reported input through the actual API, without reimplementing it."
                elif problem == "no_project_code":
                    message = "The script did not exercise the checked-out project. Call its public API in the test."
                else:
                    message = ("No confirmed assertion failure. Check the traceback and fix the test setup. "
                               "If you defined a test function, invoke it in the script.")
                return {**observed, "message": message}
            self.test = supplied
            self.locked_path = key[1]
        if not self.progress.has_patch:
            return observed
        if self.progress.behavior_check != "passed":
            observed["candidate"] = self._execute(self.progress.candidate_ref, self.test)
        if self.progress.behavior_check == "passed" and self.progress.public_check != "passed":
            observed["regression"] = self._execute(self.progress.candidate_ref)
        return observed

    def public_run(self, args):
        revision = self.state.current_revision_ref
        if self.progress.has_patch and self.progress.syntax == "failed":
            return {**self.syntax({}), "status": "not_executed", "revision": revision}
        if self.progress.behavior_check is None:
            result = self._execute(revision)
        else:
            result = self._verify_behavior(args.get("test"))
            if self.test is None and self.examples:
                result.update(self._test_context())
            result.update(behavior_check=self.progress.behavior_check, public_check=self.progress.public_check,
                          runs_left=self.PUBLIC_LIMIT - self.check_index)
        return {**result, "next_step": self.next_step()}

    def completion_check(self, *, prepared, output):
        if prepared.version_identity != self.state.current_revision_ref:
            raise ValueError("Stale Lite handoff")
        return self.progress.decision(prepared=prepared, output=output)

    def actions(self):
        text = {"type": "string", "minLength": 1}

        def num(limit):
            return {"type": "integer", "minimum": 1, "maximum": limit}

        def action(name, description, role, fields, required, execute, admit=None):
            schema = {
                "type": "object",
                "properties": fields,
                "required": required,
                "additionalProperties": False,
            }
            validator = Draft202012Validator(schema)

            def prepare(args):
                msgs = tuple(e.message[:400] for e in validator.iter_errors(args))
                if msgs:
                    if name == "Run" and self.progress.behavior_check is not None:
                        raise TaskCandidateReadinessError(("invalid_reproduction_arguments",))
                    if role == "candidate_submit":
                        raise TaskCandidateRevisionInputError(msgs)
                    if role in {"source_read", "source_search"}:
                        raise TaskActionInputError(msgs)
                    raise ValueError("; ".join(msgs))
                if name == "Read":
                    args = self._read_args(args)
                    try:
                        self.state.validate_read_request(
                            self.state.current_revision_ref,
                            path=args["path"],
                            root_id="target",
                            start_line=args.get("line", 1),
                            line_count=args.get("lines", 45),
                        )
                    except TaskAgentV2StateError as e:
                        if e.code == "invalid_source_read_window":
                            lines = len(self.state.materialize(self.state.current_revision_ref)[args["path"]].splitlines())
                            raise TaskActionInputError((e.code, f"{args['path']} has {lines} lines. Use a line in this file.")) from e
                        raise TaskActionInputError((e.code,)) from e
                if name == "Finish" and self.progress.blocker:
                    raise TaskCandidateReadinessError((self.progress.blocker,))
                return PreparedTaskAction(
                    admit(args) if admit else args,
                    int(role in {"source_read", "source_search"}),
                    self.state.current_revision_ref,
                )

            return TaskAgentAction(
                AgentToolDefinition(name, description, schema),
                role,
                prepare,
                execute,
                role in {"source_read", "source_search", "finish"},
            )

        examples = self.suggestions()
        read_description = "Read a current file. line is the 1-based start, lines is the count."
        if examples:
            first = examples[0]
            read_description = (f"Read with {{}} opens {first['path']}:{first['line']} ({first['name']}) "
                                "with fixture locations. " + read_description)
        if self.idle >= 2:
            read_description = "No new evidence. Switch to another test, fixture or implementation. " + read_description
        actions = [
            action(
                "Search",
                "Search public source for literal text or a filename. Use returned cursor for more.",
                "source_search",
                {"query": text, "prefix": text, "cursor": text},
                ["query"],
                self.search,
                self.search_input,
            ),
            action(
                "Read",
                read_description,
                "source_read",
                {"path": text, "line": num(1000000), "lines": num(100)},
                [] if self.examples else ["path"],
                self.read,
            ),
            action(
                "Edit",
                "Replace a unique exact snippet from a current Read or error excerpt in an allowed Python file. Returns syntax diagnostics.",
                "candidate_submit",
                {"path": text, "before": text, "after": {"type": "string"}},
                ["path", "before", "after"],
                self.edit,
                self.edit_input,
            ),
            action(
                "Plan",
                "Record your current working hypothesis without changing source or permissions.",
                "upstream",
                {"hypothesis": text},
                ["hypothesis"],
                lambda a: {"plan_ref": self.state.update_plan(a)},
            ),
            action(
                "Check",
                "Check syntax of changed Python files; this does not run behavior tests.",
                "candidate_check",
                {},
                [],
                self.syntax,
            ),
            action(
                "Finish",
                self.progress.requirement,
                "finish",
                {},
                [],
                lambda _: {"candidate_ref": self.state.current_candidate_ref},
            ),
        ]
        if self.public:
            proving = self.progress.behavior_check is not None
            actions.append(
                action(
                    "Run",
                    ("Supply test once: an offline Python script or one pytest test_* function using the selected test's fixtures. "
                     "It must fail on the original. Each Edit then reruns it and, on success, public tests. "
                     "Use Run without arguments to retry the frozen test." if proving else
                     "Execute the registered public check on the current source in an offline container."),
                    "candidate_check",
                    {"test": {"type": "string"}} if proving else {},
                    [],
                    self.public_run,
                )
            )
        return actions


def solve_snapshot(args, *, client=None):
    state = TaskAgentV2State(args.snapshot / "store", args.contract_ref)
    issue = state.contract.get("swebench_instance")
    if not issue or issue["instance_id"] != state.contract["task_id"] or state.current_candidate_ref:
        raise ValueError("Solver needs a pristine SWE-bench issue snapshot")
    if not (
        1 <= args.max_calls <= 128 and 1 <= args.wall_seconds <= 7200 and 1 <= args.observation_bytes <= 2**20
    ):
        raise ValueError("Invalid solver budget")
    if not re.fullmatch("[0-9a-f]{64}", args.model_digest):
        raise ValueError("Expected a SHA-256 local model manifest digest")
    allowed = _load(args.editable_files)
    if not isinstance(allowed, list) or not allowed or not all(isinstance(x, str) for x in allowed):
        raise ValueError("Expected an explicit list of allowed production Python files")
    if not set(allowed) <= set(state.contract["allowed_edit_paths"]):
        raise ValueError("Editable scope exceeds snapshot contract")
    check = _public_check(args.public_check, issue)
    proving = getattr(args, "prove_repair", False)
    if proving and check is None:
        raise ValueError("--prove-repair requires a registered --public-check image")
    out = args.output.resolve()
    _no_links(args.output.absolute())
    if out.is_relative_to(args.snapshot.resolve()) or args.snapshot.resolve().is_relative_to(out):
        raise ValueError("Solver output and snapshot must be separate")
    out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.wall_seconds
    counts = {"calls": 0, "bytes": 0}

    def budget():
        return {
            "policy": "task_total_only",
            "maximum": args.max_calls,
            "consumed": counts["calls"],
            "remaining": args.max_calls - counts["calls"],
            "by_stage": {"patch": {"consumed": counts["calls"]}},
            "count_basis": "reserved_provider_invocations_not_transport_proof",
        }

    def reserve():
        if counts["calls"] >= args.max_calls:
            raise ValueError("Model budget exhausted")
        counts["calls"] += 1

    def charge(*, reads, observation_bytes):
        if counts["bytes"] + observation_bytes > args.observation_bytes:
            return False
        counts["bytes"] += observation_bytes
        return True

    if client is None:
        base = validate_loopback_http_base_url(args.ollama_url)
        identity = _read_ollama_model_identity(base, args.model)
        if identity.get("digest") != args.model_digest:
            raise ValueError("Local model identity changed")
        _save(out / "model.json", identity)

        def send(url, payload, headers):
            turn = counts["calls"]
            _save(out / f"request-{turn:03d}.json", payload)
            reply = _LoopbackHttpJsonSender(timeout_seconds=min(120, max(1, deadline - time.monotonic())))(
                url, payload, headers
            )
            _save(out / f"response-{turn:03d}.json", reply)
            return reply

        client = OllamaChatAgentAdapter(
            base_url=base, model=args.model, max_output_tokens=2048, context_window=65536, request_sender=send
        )
    task = LiteTask(state, set(allowed), check, out, deadline, prove_repair=proving)
    workflow = (
        ("Read({}) opens a related repository test. " if task.examples else "")
        + "Reuse real project APIs and offline fixtures in Run(test). Edit after reproducing the failure. "
        "Six container runs total, including automatic verification after Edit. "
        if proving else ""
    )
    initial = AgentTurnRequest(
        (
            AgentMessage(
                "system",
                "Repair the reported issue in the prepared public repository. "
                "Use the tools to inspect, edit and verify. Reviewable patches change only allowed production Python files. "
                f"{workflow}{task.progress.requirement} Revise on failure. Use Finish to submit, not a text reply. "
                "No outside network or Git history is available.",
            ),
            AgentMessage("user", state.contract["task_requirements"]["original_request"]),
        )
    )
    _save(
        out / "registration.json",
        {
            "instance": issue,
            "contract_ref": args.contract_ref,
            "model": args.model,
            "model_digest": args.model_digest,
            "max_calls": args.max_calls,
            "wall_seconds": args.wall_seconds,
            "observation_bytes": args.observation_bytes,
            "public_check": check,
            "prove_repair": proving,
            "baseline_revision_ref": task.baseline,
            "test_suggestions": task.examples,
            "editable_files_sha256": hashlib.sha256(args.editable_files.read_bytes()).hexdigest(),
            "menu": [a.definition.name for a in task.actions()],
        },
    )
    # One model session owns a snapshot, including when a previous session ended with no edit.
    _save(args.snapshot / "solver-claim.json", {"contract_ref": args.contract_ref, "evidence": str(out)})
    with (out / "events.jsonl").open("x", encoding="utf-8") as stream:

        def event(row):
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
            stream.flush()

        def checkpoint(row):
            # 为什么要有它：只统计已进入历史的回执；在下一次调用预留前停下，保留已消耗的预算和当前版本。
            if row["phase"] == "ready" and not row["terminal"] and not row["completion"]:
                observed = task.evidence(row["model_turns"], row["request"]["tool_results"], row["call_records"])
                if observed:
                    event(observed)

        result = run_task_agent_loop(
            client=client,
            initial_request=initial,
            actions=task.actions(),
            reserve_model_call=reserve,
            budget_snapshot=budget,
            charge_tool_budget=charge,
            completion_check=task.completion_check,
            completion_hint=task.next_step,
            record_event=event,
            checkpoint_callback=checkpoint if proving else None,
            tool_definitions=(lambda: [action.definition for action in task.actions()]) if proving else None,
            stop_check=task.stop_check,
        )
    candidate = state.current_candidate_ref
    if candidate != task.progress.candidate_ref:
        raise ValueError("Unconfirmed candidate transition")
    summary = {
        "instance_id": issue["instance_id"],
        "solver_status": result.status,
        "termination": result.termination,
        "explicit_finish": result.completion is not None,
        "model_turns": result.model_turns,
        "read_units": result.read_units,
        "observation_bytes": result.observation_bytes,
        "usage": result.usage_by_turn,
        "candidate_ref": candidate,
        "official_verdict": None,
        "delivery": task.progress.delivery(explicit_finish=result.completion is not None),
        "verification_history": task.history,
        "progress": {"candidate_ref": candidate, "last_evidence_turn": task.last_evidence_turn,
                     "last_evidence": task.last_evidence, "last_read": task.last_read,
                     "events_sha256": hashlib.sha256((out / "events.jsonl").read_bytes()).hexdigest(),
                     "contract_ref": args.contract_ref, "idle_turns": task.idle,
                     "redirects": task.redirects, "test_path": task.locked_path or task.test_path,
                     "test_sha256": validate_test(task.test) if task.test else None,
                     "remaining_calls": budget()["remaining"], "remaining_public_runs": task.PUBLIC_LIMIT - task.check_index,
                     "remaining_observation_bytes": args.observation_bytes - counts["bytes"]},
        "public_executions": task.check_index,
        "baseline_revision_ref": task.baseline,
        "elapsed_seconds": args.wall_seconds - max(0, deadline - time.monotonic()),
    }
    if task.progress.has_patch:
        summary["prediction"] = export_prediction(
            args.snapshot / "store",
            args.contract_ref,
            candidate,
            "RepoForge/" + args.model.replace(":", "-"),
            out / "prediction.jsonl",
        )
    _save(out / "outcome.json", summary)
    return summary
