"""Registration, execution and result projection for a public reproduction."""

import hashlib
import json
import re
import time
from dataclasses import replace
from pathlib import Path

from src.mod_agent.model_qualification import read_bound_json

_REPORT_FORMATS = {"github_markdown", "atlassian_markdown"}
_ARTIFACTS_TOKEN = "{artifacts_dir}"
_DIAGNOSTIC_CALL = re.compile(r"\b\w*(?:warning|warn|error|exception)\w*\s*\(", re.IGNORECASE)
_MESSAGE_LITERAL = re.compile(r'"([^"\\\n]{12,320})"')


def _captured_lines(run, stage, process_ref):
    from src.mod_agent.task_agent_v2_state import _no_links

    def capture(name, ref, limit, *, window=None):
        path = run / stage / name
        if not ref or Path(ref["path"]) != path:
            return b""
        _no_links(path)
        with path.open("rb") as stream:
            body = stream.read(limit + 1)
            digest = hashlib.sha256(body)
            if len(body) <= limit:
                return body if digest.hexdigest() == ref["sha256"] else b""
            if window is None:
                return b""
            # 为什么要有它：即使只展示文件开头或末尾，也要流式核对整份原件；只解析窗口内的完整行。
            while chunk := stream.read(65536):
                digest.update(chunk)
                if window == "tail":
                    body = (body + chunk)[-(limit + 1):]
        if digest.hexdigest() != ref["sha256"]:
            return b""
        if window == "tail":
            before, tail = body[0], body[1:]
            if before in b"\r\n":
                return tail
            newline = re.search(rb"[\r\n]", tail)
            return tail[newline.end():] if newline else b""
        head, after = body[:-1], body[-1]
        if after in b"\r\n":
            return head
        return head[:max(head.rfind(b"\n"), head.rfind(b"\r")) + 1]

    try:
        process = json.loads(capture("process.json", process_ref, 65536))
        exit_code = process.get("exit_code")
        if process.get("status") != "exited" or type(exit_code) is not int or (exit_code == 0) != (stage == "operation"):
            return []
        lines = []
        for name in ("stdout", "stderr"):
            raw = capture(name + ".bin", process.get(name + "_ref"), 131072,
                          window="tail" if stage == "operation" else "head")
            lines.extend(line for line in raw.decode("utf-8", errors="replace").splitlines()
                         if 12 <= len(line) <= 1000)
        return lines
    except (ValueError, OSError, KeyError, TypeError):
        return []


def diagnostic_source_matches(run, process_ref, files):
    """Find source locations whose diagnostic text appeared in the registered process output."""
    lines = _captured_lines(run, "operation", process_ref)
    if not lines:
        return []
    text = "\n".join(lines)
    matches = []
    for path, source in files.items():
        if not path.endswith(".cs"):
            continue
        for number, line in enumerate(source.splitlines(), 1):
            if len(line) > 800 or '"' not in line:
                continue
            call = _DIAGNOSTIC_CALL.search(line)
            if not call:
                continue
            for literal in _MESSAGE_LITERAL.findall(line[call.end():]):
                # 为什么要有它：只公开已授权源码中的固定文本和位置，运行时填入的值及原始日志仍留在原进程记录。
                parts = [part for part in re.split(r"\{[^{}]*\}", literal) if part]
                if not parts:
                    continue
                anchor = max(parts, key=len)
                if len(anchor.strip()) < 12 or len(anchor.split()) < 2 or anchor not in text:
                    continue
                if any(anchor in output and _ordered_fragments(output, parts) for output in lines):
                    matches.append((sum(map(len, parts)), path, number, anchor.strip()[:160]))
                    break
    return [{"path": path, "line": number, "matched_source_text": anchor}
            for _, path, number, anchor in sorted(matches, key=lambda row: (-row[0], *row[1:]))[:3]]


def _ordered_fragments(line, parts):
    offset = 0
    for part in parts:
        index = line.find(part, offset)
        if index < 0:
            return False
        offset = index + len(part)
    return True


def reproduction_compiler_error(run, process_ref, files):
    """Locate a public compiler error in the same isolated source tree that was built."""
    from src.mod_agent.build.adapter import BuildErrorClassifier

    lines = _captured_lines(run, "build", process_ref)
    _, diagnostics = BuildErrorClassifier().classify("\n".join(lines))
    for diagnostic in diagnostics:
        if diagnostic.severity != "error" or not diagnostic.file or not diagnostic.line:
            continue
        path = Path(diagnostic.file)
        if path.is_absolute() and path.is_relative_to(run / "s"):
            path = path.relative_to(run / "s")
        if path.as_posix() in files:
            return {"code": diagnostic.code, "file": path.as_posix(), "line": diagnostic.line,
                    "column": diagnostic.column, "message": diagnostic.message.split(" [", 1)[0][:280]}
    return None


def _registered_path(value, extension):
    return (isinstance(value, str) and len(value) <= 240 and value.endswith(extension)
            and all(part not in {".", ".."} and not part.endswith(".")
                    and re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in value.split("/")))


def _console_registration_valid(registration):
    if set(registration) != {"kind", "operation", "project_path", "assembly_name", "arguments", "measurement", "reports"}:
        return False
    operation, arguments, reports = (registration[name] for name in ("operation", "arguments", "reports"))
    if not (isinstance(operation, str) and operation.strip() and len(operation) <= 200 and operation.isprintable()
            and _registered_path(registration["project_path"], ".csproj")
            and all(isinstance(registration[name], str)
                    and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", registration[name])
                    for name in ("assembly_name", "measurement"))
            and isinstance(arguments, list) and 1 <= len(arguments) <= 16
            and arguments.count(_ARTIFACTS_TOKEN) == 1
            and all(isinstance(arg, str) and 0 < len(arg) <= 240 and arg.isprintable()
                    and (arg == _ARTIFACTS_TOKEN or ("{" not in arg and "}" not in arg)) for arg in arguments)
            and isinstance(reports, list) and 1 <= len(reports) <= 4):
        return False
    return (all(isinstance(row, dict) and set(row) == {"path", "format"}
                and _registered_path(row["path"], ".md") and isinstance(row["format"], str)
                and row["format"] in _REPORT_FORMATS for row in reports)
            and len({row["path"].casefold() for row in reports}) == len(reports))


def validate_public_reproduction(profile):
    registration = profile["public_reproduction"]
    if isinstance(registration, dict) and registration.get("kind") == "dotnet_console":
        return _console_registration_valid(registration)
    if not isinstance(registration, dict) or not (
        {"test", "operation"} <= set(registration) <= {"test", "operation", "passing_assertions"}
    ):
        return False
    test = registration["test"]
    operation = registration["operation"]
    if not isinstance(test, str) or not re.fullmatch(r"[\w.]+", test):
        return False
    if not isinstance(operation, str) or not operation.strip() or len(operation) > 200 or not operation.isprintable():
        return False
    assertions = registration.get("passing_assertions", {})
    if not isinstance(assertions, dict) or len(assertions) > 12 or not all(
        isinstance(key, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", key)
        and (value is None or type(value) in (bool, int) or (isinstance(value, str) and len(value) <= 200))
        for key, value in assertions.items()
    ):
        return False
    command = profile["test_command"]
    if not isinstance(command, list) or any(not isinstance(arg, str) for arg in command):
        return False
    filters = [i for i, arg in enumerate(command) if arg.lower().startswith("--filter")]
    return (profile["test_report"]["format"] == "trx" and command[:2] == ["test", "{test_project}"]
            and len(filters) == 1 and command[filters[0]:filters[0]+2] == ["--filter", "FullyQualifiedName=" + test]
            and "--" not in command and not any("testcasefilter" in arg.lower() for arg in command))


def console_runner_identity(backend):
    from src.mod_agent.domain.full_project_compilation import _ref
    from src.service_layer import execute

    return {"kind": "registered_dotnet_console", "profile_ref": backend.profile.reference,
            "repository_backend": backend.verification_identity(),
            "reproduction_owner_sha256": _ref(__file__)["sha256"],
            "process_owner_sha256": _ref(execute.__file__)["sha256"]}


def _markdown_observation(text, report_format, measurement):
    lines = text.splitlines()
    atlassian = report_format == "atlassian_markdown"
    delimiter = "||" if atlassian else "|"
    fence = "{noformat}" if atlassian else "```"
    if lines.count(fence) < 2:
        return False, False
    for index, line in enumerate(lines[:-1]):
        line = line.strip()
        if not (line.startswith(delimiter) and line.endswith(delimiter)) or (not atlassian and line.startswith("||")):
            continue
        headers = [field.strip() for field in line[len(delimiter):-len(delimiter)].split(delimiter)]
        if "Method" not in headers or "Mean" not in headers:
            continue
        method_index, mean_index = headers.index("Method"), headers.index("Mean")
        first_result = index + 1
        if not atlassian:
            separator = lines[first_result].strip()
            if not (separator.startswith("|") and separator.endswith("|")):
                continue
            fields = separator[1:-1].split("|")
            if len(fields) != len(headers) or not all(re.fullmatch(r":?-{3,}:?", value.strip()) for value in fields):
                continue
            first_result += 1
        for result in lines[first_result:]:
            result = result.strip()
            if not (result.startswith("|") and result.endswith("|")) or result.startswith("||"):
                break
            fields = [field.strip() for field in result[1:-1].split("|")]
            if (len(fields) == len(headers) and fields[method_index] == measurement
                    and re.fullmatch(r"[0-9][0-9.,]*\s+(?:ns|[μµu]s|ms|s)", fields[mean_index])):
                return True, True
        return True, False
    return False, False


def _collect_reports(output, registration):
    from src.mod_agent.domain.full_project_compilation import _ref
    from src.mod_agent.task_agent_v2_state import _no_links

    reports = []
    for report in registration["reports"]:
        path = output / report["path"]
        _no_links(path)
        if not path.exists():
            continue
        if not path.is_file() or path.stat().st_size > 262_144:
            raise ValueError("PUBLIC_REPRODUCTION_REPORT_UNREADABLE")
        reference = _ref(path)
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = ""
        if _ref(path) != reference:
            raise ValueError("PUBLIC_REPRODUCTION_REPORT_CHANGED")
        matches, measured = _markdown_observation(text, report["format"], registration["measurement"])
        reports.append({"name": path.name, "format": report["format"], "format_matches": matches,
                        "measurement_present": measured, "artifact_ref": reference})
    return reports


def run_console_reproduction(backend, *, registration, source, run, deadline_utc):
    """Execute the registered entry point in the caller's fresh, source-bound workspace."""
    from src.mod_agent.build import nuget
    from src.mod_agent.domain.csharp_repository_backend import (
        _test_build_outputs,
        _within,
        expected_test_build_command,
        test_output_capture_targets,
    )
    from src.mod_agent.domain.full_project_compilation import _ref, _save
    from src.mod_agent.task_agent_v2_state import _no_links
    from src.service_layer.execute import execute_process

    data = backend.profile.data
    deadline = time.monotonic() + data["timeout_seconds"]
    if deadline_utc is not None:
        deadline = min(deadline, time.monotonic() + deadline_utc - time.time())
    project = str(_within(source, registration["project_path"]))
    profile = backend.profile.create_nuget_profile(backend.workspace_root, source)
    restore_properties = tuple(f"-p:{name}={value}" for name, value in sorted(data.get("build_properties", {}).items()))
    targets = run / "output.targets"
    targets.write_bytes(test_output_capture_targets())
    capture = run / "outputs.txt"
    console_project = {**data, "test_project_path": registration["project_path"]}
    # 为什么要有它：MSBuild 的实际输出位置保留每个项目的设置，依赖项目仍能在原有目录生成其资源。
    profile = replace(profile, restore_command=(*profile.restore_command[:2], project,
                     *profile.restore_command[3:], *restore_properties, "-m:1"),
                      build_command=expected_test_build_command(console_project, source, targets, capture))
    environment = nuget._prepare_nuget_isolated_environment(profile)
    stages = {}

    def execute(stage, argv):
        directory = run / stage
        evidence = execute_process(list(argv), cwd=source, output=directory, deadline=deadline,
                                   environment=environment)
        native = directory / "process.json"
        stages[stage] = _ref(native) if native.is_file() else _save(
            run / (stage + ".json"), {"argv": list(argv), **evidence})
        return evidence

    def outcome(status, reason, *, started=None, reports=None, exit_code=None, assembly_ref=None):
        return {"status": status, "reason": reason, "command_started": started, "reports": reports,
                "application_exit_code": exit_code, "process_refs": stages, "assembly_ref": assembly_ref}

    for stage, command in (("restore", profile.restore_command), ("build", profile.build_command)):
        evidence = execute(stage, command)
        if evidence["status"] != "exited" or evidence["started"] is not True:
            return outcome("unknown", stage + "_" + evidence["status"], started=False)
        if evidence["exit_code"] != 0:
            return outcome("build_failed", stage + "_failed", started=False)

    try:
        build_outputs = _test_build_outputs(console_project, source, targets, capture)
    except (OSError, ValueError) as error:
        return outcome("unknown", "registered_assembly_capture_unavailable_" + type(error).__name__, started=False)
    artifacts = [row["artifact_ref"] for row in build_outputs["outputs"]
                 if Path(row["target_path"]).name == registration["assembly_name"] + ".dll"]
    if len(artifacts) != 1:
        return outcome("unknown", "registered_assembly_missing_or_ambiguous", started=False)
    assembly_ref, = artifacts
    assembly = Path(assembly_ref["path"])
    _no_links(assembly)
    output = run / "artifacts"
    output.mkdir(exist_ok=False)
    # 为什么要有它：运行前输出目录为空，每次进程只能在自己的观察中贡献报告；历史结果不能替代本次生成。
    arguments = [str(output) if arg == _ARTIFACTS_TOKEN else arg for arg in registration["arguments"]]
    evidence = execute("operation", (data["dotnet_ref"]["path"], str(assembly), *arguments))
    if _ref(assembly) != assembly_ref:
        return outcome("unknown", "registered_assembly_changed", assembly_ref=assembly_ref)
    if evidence["status"] != "exited" or evidence["started"] is not True:
        return outcome("unknown", "operation_" + evidence["status"], assembly_ref=assembly_ref,
                       started=False if evidence["status"] == "deadline_exhausted_before_start" else None)
    try:
        reports = _collect_reports(output, registration)
    except (OSError, ValueError) as error:
        return outcome("unknown", "report_observation_unavailable_" + type(error).__name__,
                       exit_code=evidence["exit_code"], assembly_ref=assembly_ref)
    if evidence["exit_code"] != 0:
        return outcome("unknown", "operation_exit_nonzero", reports=reports,
                       started=True if any(row["measurement_present"] for row in reports) else None,
                       exit_code=evidence["exit_code"], assembly_ref=assembly_ref)
    observed = outcome("observed", None, started=True, reports=reports,
                       exit_code=evidence["exit_code"], assembly_ref=assembly_ref)
    found = {Path(row["artifact_ref"]["path"]).relative_to(output.resolve()).as_posix() for row in reports}
    # 为什么要有它：只有操作确实结束并且完成了文件观察，才能指出登记的输出中缺少哪些文件。
    observed["missing_registered_reports"] = [
        {"name": Path(row["path"]).name, "format": row["format"]} for row in registration["reports"]
        if row["path"] not in found]
    return observed


def console_reproduction_feedback(receipt, *, result_ref=None):
    observation = receipt["observations"]
    reports = observation["reports"]
    result_ref = result_ref or receipt.get("result_ref")
    status = observation["status"]
    if status == "observed":
        result = f"Generated {len(reports)} report{'s' if len(reports) != 1 else ''}."
    elif status == "build_failed":
        result = "Restore or compilation failed. The command did not start. Business behavior was not tested."
    else:
        result = "The operation result is unknown. Check the recorded blocking reason."
    return {"version_ref": observation["source_revision_ref"], "operation": observation["operation"],
            "command_started": observation["command_started"], "status": status, "result": result,
            "reason": observation["reason"], "report_count": len(reports) if reports is not None else None,
            "reports": [{key: row[key] for key in ("name", "format", "format_matches", "measurement_present")}
                        for row in reports] if reports is not None else None,
            **({"missing_registered_reports": observation["missing_registered_reports"]}
               if "missing_registered_reports" in observation else {}),
            **({"compiler_error": observation["compiler_error"]} if observation.get("compiler_error") else {}),
            **({"diagnostic_source_matches": observation["diagnostic_source_matches"],
                "public_reproduction_inputs": observation.get("public_reproduction_inputs", []),
                "diagnostic_hint": "Inspect the public input and Read around the matched line. Trace what happens "
                    "after the diagnostic before explaining the result."}
               if observation.get("diagnostic_source_matches") else {}),
            "result_ref": result_ref, "grants_acceptance": False}


def public_reproduction_result(registration, source_ref, discovery):
    """Only the bound test's native outcome may describe the user's operation."""
    receipt = discovery.get("discovery_receipt", discovery)
    result = {"version_ref": source_ref, "operation": registration["operation"], "command_started": None,
              "status": "unknown", "result": "No verified operation outcome.", "grants_acceptance": False}
    observed = receipt.get("observations", {})
    if not isinstance(observed, dict) or observed.get("source_revision_ref") != source_ref:
        return result
    ref = observed.get("verification_ref")
    if not ref or receipt.get("executed") is not True:
        return result
    report = read_bound_json(ref)
    result["verification_ref"] = ref
    build = report.get("build_execution") or {}
    execution = report.get("test_execution") or {}
    test_build = execution.get("build") or {}
    # 为什么要有它：构建或还原失败会阻止操作启动，不能由此推断回调次数或运行时异常。
    for stage in (build, test_build):
        if any(type(stage.get(k)) is int and stage[k] != 0 for k in ("restore_exit_code", "build_exit_code")):
            return {**result, "status": "build_failed", "command_started": False,
                    "result": "Build or restore failed; the command did not start."}
    if execution.get("status") != "executed":
        if execution.get("reason") == "PUBLIC_REPRODUCTION_WALL_BUDGET_EXHAUSTED":
            return {**result, "command_started": False, "reason": execution["reason"],
                    "result": "The wall budget expired before the command started."}
        return result
    rows = report.get("checks") or []
    if len(rows) != 1:
        return result
    row = rows[0]
    if (row.get("name") != registration["test"] or not execution.get("report_ref")
            or row.get("report_ref") != execution["report_ref"]):
        return result
    actual = row.get("actual")
    if actual == "Passed" and row.get("passed") is True:
        assertions = registration.get("passing_assertions", {})
        flag = assertions.get("command_started")
        has_exit = type(assertions.get("app_exit_code")) is int
        started = flag if type(flag) is bool else (True if has_exit else None)
        if flag is False and has_exit:
            started = None
        return {**result, "status": "passed", "command_started": started,
                "result": {"test_outcome": actual, "basis": "registered test assertions", "assertions": assertions}}
    if actual == "Failed" and row.get("passed") is False:
        detail = (row.get("details") or "").splitlines()
        first = detail[0][:600] if detail else ""
        marker = registration["operation"] + ": "
        started = None
        if first.startswith(marker):
            # 为什么要有它：用例自身可能在准备阶段就失败，操作名和失败状态不能单独证明命令已运行。
            fields = dict(part.strip().split("=", 1) for part in first[len(marker):].split(",") if "=" in part)
            flag = fields.get("command_started", "").lower()
            has_exit = re.fullmatch(r"-?\d+", fields.get("app_exit_code", "")) is not None
            if flag == "false":
                started = None if has_exit else False
            elif flag == "true" or has_exit:
                started = True
        return {**result, "status": "failed", "command_started": started,
                "result": {"test_outcome": actual, "basis": "public test failure", "detail": first}}
    return result
