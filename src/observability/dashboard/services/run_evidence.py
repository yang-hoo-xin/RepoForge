"""Read-only joins over retained run evidence, shared by CLI and Dashboard.

为什么要有它：精确引用与实际请求决定关联，目录邻近或时间顺序不证明采纳或成功。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from src.mod_agent.evaluation.context_chain import _json_equal, _payloads
from src.mod_agent.evaluation.independent_check_costs import (
    cost_reference_identity,
    read_independent_check_cost,
)

from .run_records import RunRecordBrowser, _AccessError, _sanitize

MAX_BYTES = 8 * 1024 * 1024
MAX_RECORDS = 1500
MAX_ENTRIES = 20000
MAX_TOTAL_BYTES = 64 * 1024 * 1024
_V2 = re.compile(r"v2/[a-z][a-z0-9_-]*/([0-9a-f]{64})\.json")


class _EvidenceBrowser(RunRecordBrowser):
    """Preserve precise file grants without granting their sibling directories.

    为什么要有它：宿主可授予一个固定判定文件；其父目录并不因此成为额外可读范围。
    """
    def __init__(self, roots):
        self.access_roots = list(roots)
        self.directories, self.files = [], []
        parents = []
        for value in roots:
            path = Path(value)
            if path.is_file():
                self.files.append(path.absolute())
                parents.append(path.parent)
            else:
                self.directories.append(path.absolute())
                parents.append(path)
        super().__init__(parents)
        for path in self.files:
            try:
                locator = self._locator(path)
                if locator is None:
                    raise _AccessError("forbidden", "Explicit file is outside valid roots")
                self._decode(locator)
            except (OSError, ValueError) as error:
                self.issues.append({"status": getattr(error, "status", "forbidden"), "message": str(error)})

    def _allowed(self, path):
        return path in self.files or any(path.is_relative_to(root) for root in self.directories)

    def _locator(self, path):
        return super()._locator(path) if self._allowed(path.absolute()) else None

    def _decode(self, locator):
        value = super()._decode(locator)
        if not self._allowed(value[2]):
            raise _AccessError("forbidden", "Reference is not the explicitly selected file")
        return value


def _preview(value, limit=2000):
    text = json.dumps(value, ensure_ascii=False)
    return value if len(text) <= limit else {"preview": text[:limit], "truncated": True, "total_chars": len(text)}


class EvidenceReader:
    """Reuse browser path/byte checks; references never expand selected roots."""

    def __init__(self, root, evidence_roots=()):
        self.root = root
        self.browser = _EvidenceBrowser([root, *evidence_roots])
        self.records, self.values, self.links, self.issues = {}, {}, [], []
        self.issues.extend(self.browser.issues)
        self.expanded = set()
        self.total_bytes = 0

    def store_for(self, path):
        for root in self.browser.roots.values():
            store = _store_for(path, root)
            if store is not None:
                return store
        return None

    def read(self, path, expected=None):
        path = Path(path)
        key = str(path.absolute())
        cache = (key, expected)
        if expected is None:
            bound = [(value, self.records[k]) for k, value in self.values.items() if k[0] == key and k[1] is not None]
            if bound:
                failed = next(((v, r) for v, r in bound if r["status"] != "verified"), None)
                return failed or bound[0]
        if cache in self.values:
            return self.values[cache], self.records[cache]
        if len(self.records) >= MAX_RECORDS:
            issue = {"status": "truncated", "reason": "Evidence reference count limit reached"}
            if issue not in self.issues:
                self.issues.append(issue)
            return None, issue
        row = {"path": key, "expected_sha256": expected, "status": "unknown"}
        self.records[cache] = row
        value = None
        try:
            if len(self.records) > MAX_RECORDS:
                raise _AccessError("truncated", "Evidence reference count limit reached")
            locator = self.browser._locator(path)
            if locator is None:
                row["path"] = "[outside_selected_run]"
                raise _AccessError("forbidden", "Reference does not grant access outside selected run")
            _, _, selected = self.browser._decode(locator)
            row["record_id"] = locator
            row["size_bytes"] = selected.stat().st_size
            if row["size_bytes"] > MAX_BYTES:
                raise _AccessError("truncated", "File exceeds bounded inspection; original not modified")
            if self.total_bytes + row["size_bytes"] > MAX_TOTAL_BYTES:
                raise _AccessError("truncated", "Cumulative evidence read limit reached")
            _, raw, digest = self.browser._read(locator, expected)
            self.total_bytes += len(raw)
            row.update(sha256=digest, status="verified" if expected else "indexed_unbound")
            if selected.suffix == ".json":
                value = json.loads(raw)
                if not isinstance(value, dict):
                    value = None
                    raise ValueError("Evidence record must contain a JSON object")
            row["binding"] = "expected_byte_hash" if expected else "current_bytes_only_not_authenticity"
        except (OSError, ValueError, UnicodeError) as error:
            row.update(status=getattr(error, "status", "unreadable"), reason=str(error))
            self.issues.append(dict(row))
        self.values[cache] = value
        return value, row

    def reference(self, ref, origin, store=None):
        if isinstance(ref, str) and _V2.fullmatch(ref) and store is not None:
            path, expected = store / ref, _V2.fullmatch(ref).group(1)
        elif isinstance(ref, dict) and isinstance(ref.get("path"), str) and "artifact_hash" in ref:
            path = Path(ref["path"])
            path = path if path.is_absolute() else origin.parent / path
            value, row = self.read(path)
            if value is not None:
                relations = self.browser._references(ref, source_id=self.browser._locator(origin),
                    source_path=origin, run_root=self.root)
                verified = next((r for r in relations if r.get("integrity") == "verified_artifact_semantics"), None)
                if verified:
                    return self.read(path, verified["actual_sha256"])
            issue = {"status": "unconfirmed", "reason": "Artifact context semantic identity not verified", "path": row.get("path")}
            self.issues.append(issue)
            return None, issue
        elif isinstance(ref, dict) and isinstance(ref.get("path"), str) and isinstance(ref.get("sha256"), str):
            path = Path(ref["path"])
            path = path if path.is_absolute() else origin.parent / path
            expected = ref["sha256"]
        else:
            issue = {"status": "missing", "reason": "Expected bound reference absent", "source": str(origin)}
            if issue not in self.issues:
                self.issues.append(issue)
            return None, issue
        return self.read(path, expected)

    def expand(self, value, origin, store=None):
        store = store or self.store_for(origin)
        identity = (str(origin), str(store) if store else None)
        if (not isinstance(value, dict) or identity in self.expanded
                or value.get("schema_version", value.get("schema")) == "run_outcome_summary_v1"):
            return
        self.expanded.add(identity)
        pending = [(value, "")]
        children = []
        while pending:
            if len(self.links) >= MAX_RECORDS * 8:
                issue = {"status": "truncated", "reason": "Reference edge limit reached"}
                if issue not in self.issues:
                    self.issues.append(issue)
                break
            item, pointer = pending.pop()
            if isinstance(item, dict) and isinstance(item.get("path"), str) and "artifact_hash" in item:
                # 为什么要有它：产品ArtifactStore语义哈希不是字节哈希，沿用浏览器原校验而不混用两种身份。
                target = Path(item["path"])
                target = target if target.is_absolute() else origin.parent / target
                bounded, record = self.read(target)
                if bounded is None:
                    self.links.append({"source": str(origin), "pointer": pointer, "target": record.get("path"),
                        "status": record["status"], "relation": "artifact_semantic_reference", "integrity": "unconfirmed"})
                    continue
                relations = self.browser._references(item, source_id=self.browser._locator(origin), source_path=origin, run_root=self.root)
                for relation in relations:
                    self.links.append({"source": str(origin), "pointer": pointer, "target": relation["target_path"],
                        "status": relation["status"], "relation": "artifact_semantic_reference", "integrity": relation["integrity"]})
                    if relation["integrity"] == "verified_artifact_semantics":
                        child, row = self.read(Path(relation["target_path"]), relation["actual_sha256"])
                        if child:
                            children.append((child, Path(row["path"]), store))
                    else:
                        self.issues.append({"status": relation["status"], "reason": "Product artifact reference not verified", "source": str(origin)})
                continue
            is_ref = isinstance(item, dict) and isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str)
            if is_ref and not Path(item["path"]).is_absolute() and not any(
                    part.endswith(("_ref", "_refs", "_record")) for part in pointer.split("/")):
                # 为什么要有它：源码清单中的相对文件身份不是相对报告目录的可读引用，不能凭猜测拼接路径。
                self.links.append({"source": str(origin), "pointer": pointer, "target": item["path"],
                    "status": "identity_only", "relation": "relative_source_identity_not_resolved_as_record"})
                continue
            is_v2 = isinstance(item, str) and _V2.fullmatch(item) and store is not None
            if is_ref or is_v2:
                child, row = self.reference(item, origin, store)
                self.links.append({"source": str(origin), "pointer": pointer, "target": row.get("path"),
                    "status": row["status"], "relation": "explicit_reference_not_causal_claim"})
                if child and row["status"] == "verified":
                    children.append((child, Path(row["path"]), store))
                continue
            if isinstance(item, dict):
                pending.extend((v, pointer + "/" + str(k).replace("~", "~0").replace("/", "~1"))
                    for k, v in item.items() if not k.startswith("outcome_summary_")
                    and k not in {"private_result_ref", "trx_refs"})
            elif isinstance(item, list):
                pending.extend((v, pointer + "/" + str(i)) for i, v in enumerate(item))
        for child, path, child_store in children:
            if len(self.records) <= MAX_RECORDS:
                self.expand(child, path, child_store)


def _resolve(browser, run_id):
    matches, issues, visited = {}, list(browser.issues), 0
    pending = list(browser.roots.values())
    while pending:
        root = pending.pop()
        visited += 1
        if visited > MAX_ENTRIES:
            issues.append({"status": "truncated", "reason": "Run discovery limit reached; uniqueness unconfirmed"})
            break
        try:
            locator = browser._locator(root)
            browser._decode(locator)
            signature = browser._signature(root)
            if signature:
                if signature.get("recorded_run_id") == run_id or root.name == run_id:
                    matches[str(root)] = signature
                # 为什么要有它：子候选、恢复和嵌套原件不是另一业务运行，不能按最新文件重新选主任务。
                continue
            pending.extend(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
        except (OSError, ValueError) as error:
            issues.append({"status": getattr(error, "status", "unreadable"), "reason": str(error)})
    issues.extend(row for row in browser.issues if row not in issues)
    return list(matches.values()), issues


def _store_for(path, root):
    for parent in path.parents:
        if not parent.is_relative_to(root):
            break
        if (parent / "v2").is_dir():
            return parent
    return None


def _tool_outputs(request):
    output = list(request.get("tool_results") or [])
    for exchange in request.get("historical_tool_exchanges") or []:
        output.extend(exchange.get("tool_results") or [])
    return output


def _provider_contains(provider, name, output):
    for message in provider.get("messages") or []:
        if message.get("role") != "tool" or message.get("tool_name", message.get("name")) != name:
            continue
        try:
            value = json.loads(message["content"])
        except (ValueError, TypeError, KeyError):
            continue
        if _json_equal(value, output):
            return True
    return False


def _provider_turn(reader, event, path, store):
    request, request_ref = reader.reference(event.get("request_ref"), path, store)
    provider, provider_ref = reader.reference(event.get("provider_request_ref"), path, store)
    response, response_ref = reader.reference(event.get("response_ref"), path, store)
    dispatch, dispatch_ref = reader.reference(event.get("dispatch_ref"), path, store)
    row = {"turn": event.get("turn"), "reservation_id": event.get("reservation_id"),
        "request_ref": request_ref, "provider_request_ref": provider_ref, "response_ref": response_ref,
        "request_prepared": bool(request), "dispatch_intent_recorded": bool(dispatch),
        "send_attempt_observed": True if provider and provider_ref.get("status") == "verified"
            and event.get("provider_request_capture_boundary") == "loopback_httpx_request_event" else None,
        "send_attempt_basis": event.get("provider_request_capture_boundary"),
        "response_observed": bool(response), "usage": (response or {}).get("usage"),
        "requested_actions": [{"call_id": c.get("call_id"), "name": c.get("name"), "arguments": _preview(c.get("arguments"))}
            for c in (response or {}).get("tool_calls", [])],
        "payload_types": [p.get("message_type") for _, p in _payloads(request)],
        "understanding_or_adoption": "not_inferred"}
    return row, request, provider, response


def _native_chain(reader, native, path):
    store = reader.store_for(path)
    reader.expand(native, path, store)
    loop, _ = reader.reference(native.get("loop_result_ref"), path, store)
    calls = (loop or {}).get("call_records", {})
    turns, actions, feedback = [], [], []
    response_turns = {}
    for event in native.get("provider_turns", []):
        row, request, provider, response = _provider_turn(reader, event, path, store)
        request_ref, provider_ref, response_ref = (row[key] for key in
            ("request_ref", "provider_request_ref", "response_ref"))
        if response:
            response_turns.setdefault(response_ref.get("sha256"), []).append(row)
        turns.append(row)
        for observed in _tool_outputs(request or {}):
            name, call_id, output = observed.get("name"), observed.get("call_id"), observed.get("output")
            if name not in {"candidate_check", "check_feedback_read"}:
                continue
            result = calls.get(call_id, {}).get("result")
            equal = isinstance(result, dict) and _json_equal(result, observed)
            if not equal:
                reader.issues.append({"status": "unconfirmed", "reason": "Feedback in request lacks matching result in selected execution",
                    "call_id": call_id, "turn": event.get("turn")})
            value = output.get("value", {}) if isinstance(output, dict) else {}
            item = {"turn": event.get("turn"), "call_id": call_id, "name": name,
                **{key: value.get(key) for key in ("candidate_ref", "candidate_source_id", "check_ref", "feedback_ref", "status")},
                "request_ref": request_ref, "matches_recorded_tool_result": equal,
                "included_in_prepared_request": True,
                "included_in_provider_request": _provider_contains(provider or {}, name, output) if provider else None,
                "provider_request_ref": provider_ref, "projection": _preview(output),
                "related_requested_actions": [{"call_id": c.get("call_id"), "name": c.get("name")}
                    for c in row["requested_actions"]], "adoption_or_repair_proven": False}
            feedback.append(item)
    for call in native.get("completed_tool_records", []):
        result, result_ref = reader.reference(call.get("result_ref"), path, store)
        receipt, receipt_ref = reader.reference(call.get("execution_receipt_ref"), path, store)
        response, response_ref = reader.reference(call.get("response_ref"), path, store)
        arguments, arguments_ref = reader.reference(call.get("arguments_ref"), path, store)
        matches = [c for c in (response or {}).get("tool_calls", []) if c.get("call_id") == call.get("call_id")
            and c.get("name") == call.get("name") and _json_equal(c.get("arguments"), call.get("arguments"))]
        options = response_turns.get(response_ref.get("sha256"), [])
        exact = [row for row in options if row["response_ref"].get("path") == response_ref.get("path")]
        options = exact or options
        turn = options[0] if len(options) == 1 else None
        if len(options) > 1:
            reader.issues.append({"status": "ambiguous", "reason": "Identical response copies do not uniquely identify a turn",
                "call_id": call.get("call_id")})
        loop_call = calls.get(call.get("call_id"), {})
        output_equal = bool(result) and _json_equal(result, loop_call.get("result", {}).get("output"))
        receipt_equal = bool(receipt) and _json_equal(receipt.get("output"), (result or {}).get("value"))
        origin = (receipt or {}).get("origin", {})
        origin_equal = all(_json_equal(origin.get(k), call.get(k)) for k in ("call_id", "name", "arguments", "response_ref"))
        verified = (len(matches) == 1 and arguments is not None and _json_equal(arguments, call.get("arguments"))
            and output_equal and receipt_equal and origin_equal and loop_call.get("status") == "completed")
        actions.append({"call_id": call.get("call_id"), "name": call.get("name"),
            "turn": turn["turn"] if turn else None, "status": "executed_bound" if verified else "unconfirmed",
            "action_kind": "plan_update_not_code_edit" if call.get("name") == "plan_update" else "tool_action",
            "arguments": _preview(call.get("arguments")), "arguments_ref": arguments_ref,
            "result": _preview(result), "result_ref": result_ref, "receipt_ref": receipt_ref,
            "response_ref": response_ref, "match_basis": "call_id_name_arguments_response_hash_and_execution_receipt"})
        if not verified:
            reader.issues.append({"status": "unconfirmed", "reason": "Tool origin/result binding incomplete", "call_id": call.get("call_id")})
    return {"native_ref": reader.read(path)[1], "status": native.get("status"),
        "task_contract_ref": native.get("task_contract_ref"), "candidate_ref": native.get("candidate_ref"),
        "source_identity": _preview(native.get("source_before")), "model_identity": _preview(native.get("expected_model_identity")),
        "budget_after": native.get("budget_after"), "turns": turns, "actions": actions, "feedback_links": feedback,
        "uncompleted_actions": [{"call_id": key, "name": row.get("name"), "status": row.get("status"),
            "claim": "not_a_confirmed_execution"} for key, row in calls.items() if row.get("status") != "completed"]}


def _checkpoint_chain(reader, pointer, path, run_id, manifest):
    """Project only the selected run's current, hash-bound session checkpoint.

    为什么要有它：暂停尚无终态execution；已保存响应仍有成本，但外部context或旧检查点不证明本次执行。
    """
    from src.mod_agent.model_qualification import canonical_hash

    store = reader.store_for(path)
    if store is None or path.parent != store / "v2" / "session-checkpoints":
        return None
    checkpoint, ref = reader.reference(pointer.get("checkpoint_ref"), path, store)
    if not checkpoint or ref.get("status") != "verified":
        return None
    if checkpoint.get("schema") != "task-agent-session-checkpoint.v2":
        return None
    contract_ref = checkpoint.get("task_contract_ref")
    details, loop = checkpoint.get("details"), checkpoint.get("loop")
    host, host_ref = reader.reference(checkpoint.get("host_config_ref"), path, store)
    contract, contract_record = reader.reference(contract_ref, path, store)
    head, _ = reader.read(store / "v2" / "heads" / (canonical_hash(contract_ref) + ".json"))
    graph = (host or {}).get("graph_state", {})
    valid = (isinstance(details, dict) and isinstance(loop, dict) and isinstance(graph, dict)
        and path.stem == canonical_hash(contract_ref)
        and pointer.get("host_config_ref") == checkpoint.get("host_config_ref")
        and host_ref.get("status") == "verified" and contract_record.get("status") == "verified"
        and (host or {}).get("schema") == "task-agent-host-recovery-config.v2"
        and (contract or {}).get("schema") == "task-agent-contract.v2"
        and host.get("task_contract_ref") == contract_ref
        and isinstance(host.get("artifact_store_root"), str)
        and Path(host["artifact_store_root"]).absolute() == store.absolute()
        and details.get("run_id") == graph.get("run_id") == run_id
        and isinstance(details.get("request_id"), str)
        and details["request_id"] == graph.get("request_id") == (manifest or {}).get("request_id")
        and isinstance(head, dict) and head.get("contract_ref") == contract_ref
        and not head.get("superseded_by_contract_ref") and head == checkpoint.get("task_head")
        and loop.get("schema") == "task-agent-loop-checkpoint.v2"
        and isinstance(details.get("provider_turns"), list)
        and all(isinstance(turn, dict) for turn in details["provider_turns"]))
    if not valid:
        reader.issues.append({"status": "identity_conflict", "reason": "Checkpoint does not match selected run and current task head",
            "path": str(path)})
        return None
    checkpoint_path = Path(ref["path"])
    turns = [_provider_turn(reader, event, checkpoint_path, store)[0] for event in details["provider_turns"]]
    return {"execution_kind": "retained_session_checkpoint", "checkpoint_ref": ref,
        "run_id": run_id, "task_contract_ref": contract_ref,
        "status": "suspended" if isinstance(loop.get("suspension"), dict) else "checkpoint_observed",
        "budget_after": loop.get("model_budget"), "turns": turns,
        "claim": "retained_responses_not_terminal_execution_or_resume_proof"}


def _baseline_build_cost(manifest, manifest_ref):
    """Keep recorded baseline SDK work separate from overlapping task elapsed time.

    为什么要有它：模型暂停不抹去前置构建，构建分段耗时也不能再加到已包含它的任务总耗时。
    """
    baseline = (manifest or {}).get("baseline_build")
    if not isinstance(baseline, dict):
        return {}
    profile = baseline.get("build_profile")
    profile = profile if isinstance(profile, dict) else {}
    stages = {}
    for stage in ("restore", "build"):
        code, executed = baseline.get(stage + "_exit_code"), baseline.get(stage + "_executed")
        command = profile.get(stage + "_command")
        if executed is False and code is None:
            stages[stage] = "not_executed"
        elif (isinstance(command, list) and len(command) >= 2 and command[1] == stage
                and type(code) is int and code >= 0 and (stage == "restore" or executed is True)):
            stages[stage] = "recorded_command_return"
        else:
            # 为什么要有它：负退出码可能是启动失败哨兵；仅有整数不能证明SDK命令实际执行。
            stages[stage] = "unknown"
    duration = baseline.get("duration_ms")
    return {"baseline_build": {"manifest_ref": manifest_ref,
        "known_sdk_commands": sum(value == "recorded_command_return" for value in stages.values()),
        "stages": stages, "unknown_stages": [stage for stage, value in stages.items() if value == "unknown"],
        "restore_exit_code": baseline.get("restore_exit_code"), "build_exit_code": baseline.get("build_exit_code"),
        "duration_ms": duration if type(duration) is int and duration >= 0 else None,
        "scope": "recorded_baseline_restore_and_build_not_all_task_sdk_work", "add_to_task_elapsed": False}}


_CONTEXT_REFS = {"native_execution_ref", "original_native_ref", "original_execution_ref",
    "repaired_checker_replay_ref", "independent_diagnostic_ref", "supersedes_aggregate_ref",
    "started_ref", "original_started_ref", "public_feedback_ref", "report_ref", "process_receipt_ref",
    "service_start_ref", "service_result_ref", "code_snapshot_ref", "task_timing_origin_ref",
    "timing_observation_ref", "task_timing_ref", "original_terminal_ref", "receipt_ref", "delivery_receipt_ref",
    "resumed_from_checkpoint_ref", "input_checkpoint_ref", "resumed_from_delivery_receipt_ref", "execution_trace_ref",
    "independent_verdict_ref", "independent_result_ref"}


def _restrict_independent_verification_reads(roots):
    """Constrain trusted validator data access in its disposable Python process.

    Scope: Python read-only validation, not an OS isolation or untrusted-code sandbox.
    为什么要有它：验收owner直接读取派生路径；复用它不能越过查询允许根或触发执行副作用。
    """
    browser = _EvidenceBrowser(roots)
    if browser.issues:
        raise ValueError("INDEPENDENT_EVIDENCE_ROOTS_INVALID")
    trusted_code = {os.path.normcase(str(Path(module.__file__).absolute())) for module in tuple(sys.modules.values())
        if isinstance(getattr(module, "__file__", None), str)}
    inspected, total = set(), [0]

    def audit(event, arguments):
        if (event.startswith(("subprocess.", "socket.", "os.exec", "os.spawn"))
                or event in {"os.system", "os.fork", "os.forkpty", "os.mkdir", "os.remove", "os.rmdir",
                    "os.rename", "os.link", "os.symlink", "os.chmod", "os.chown", "os.utime", "os.truncate"}):
            raise PermissionError("INDEPENDENT_EVIDENCE_EFFECT_FORBIDDEN")
        if event not in {"open", "os.scandir", "os.listdir"}:
            return
        if event == "open":
            mode, flags = arguments[1:3]
            if ((isinstance(mode, str) and any(char in mode for char in "wax+"))
                    or isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)):
                raise PermissionError("INDEPENDENT_EVIDENCE_EFFECT_FORBIDDEN")
        if not isinstance(arguments[0], (str, bytes, os.PathLike)):
            raise PermissionError("INDEPENDENT_EVIDENCE_ACCESS_FORBIDDEN")
        raw = os.fsdecode(arguments[0])
        if os.name == "nt" and raw.startswith("\\\\?\\"):
            raw = raw[4:]
        path = Path(raw).absolute()
        identity = os.path.normcase(str(path))
        if event == "open" and identity in trusted_code:
            return
        locator = browser._locator(path)
        if locator is None:
            raise PermissionError("INDEPENDENT_EVIDENCE_ACCESS_FORBIDDEN")
        _, _, selected = browser._decode(locator)
        if event != "open":
            return
        if (selected.name.lower() == ".env" or selected.name.lower().startswith(".env.")
                or selected.suffix.lower() in {".key", ".p12", ".pfx"}
                or selected.name.lower() in {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}):
            raise PermissionError("INDEPENDENT_EVIDENCE_ACCESS_FORBIDDEN")
        if identity not in inspected:
            size = selected.stat().st_size
            if len(inspected) >= MAX_RECORDS or size > MAX_BYTES or total[0] + size > MAX_TOTAL_BYTES:
                raise ValueError("INDEPENDENT_EVIDENCE_READ_LIMIT")
            inspected.add(identity)
            total[0] += size

    sys.addaudithook(audit)


def _independent_verifier_main():
    # Scope: import the fixed verifier dependencies before constraining data reads.
    # 为什么要有它：受信代码清单来自实际加载的模块，不以文件后缀或验收输入提供的代码路径授予权限。
    import encodings.utf_8_sig  # noqa: F401

    from scripts import run_repository_independent_acceptance as acceptance
    from src.mod_agent import (  # noqa: F401
        product_executor,
        public_failure_feedback,
        reviewed_patch_continuation,
        task_agent_v2_semantic_state,
        task_agent_v2_tools,
    )
    from src.mod_agent.artifacts.registry import default_artifact_contracts
    from src.mod_agent.build import baseline_repair  # noqa: F401
    from src.mod_agent.domain import repository_diagnostics  # noqa: F401
    from src.mod_agent.evaluation import (
        strategy_repository_evaluator,
        strategy_restricted_evaluator,
    )
    from src.mod_agent.task_agent_v2_delivery import read_completed_v2_delivery

    payload = json.load(sys.stdin)
    try:
        owner = None
        if payload.get("kind") == "delivery":
            # 为什么要有它：交付核验需要随包的固定契约，预加载它可保留原有任务读取范围，无须开放源码目录。
            default_artifact_contracts()
        if payload.get("kind", "acceptance") == "acceptance":
            import hashlib
            import types
            configuration = payload["configuration"]
            supported = {strategy_repository_evaluator.SCHEMA: (strategy_repository_evaluator, "validate_repository_strategy_verdict"),
                strategy_restricted_evaluator.SCHEMA: (strategy_restricted_evaluator, "validate_restricted_strategy_verdict")}
            current, validator_name = supported[configuration["schema_version"]]
            selected = configuration["adoption_adapter_ref"]
            browser = _EvidenceBrowser(payload["roots"])
            locator = browser._locator(Path(selected["path"]))
            if locator is None:
                raise ValueError("INDEPENDENT_EVIDENCE_OWNER_UNAVAILABLE")
            _, raw, digest = browser._read(locator, selected["sha256"])
            if digest != hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest():
                raise ValueError("INDEPENDENT_EVIDENCE_OWNER_UNSUPPORTED")
            owner = types.ModuleType("_qualified_independent_evidence_owner")
            owner.__file__ = selected["path"]
            exec(compile(raw, selected["path"], "exec"), owner.__dict__)
            sys.modules[owner.__name__] = owner
        _restrict_independent_verification_reads(payload["roots"])
        if owner is not None:
            if payload["verdict"].get("verdict_kind") == "compilation_failed":
                if current is not strategy_repository_evaluator:
                    raise ValueError("INDEPENDENT_EVIDENCE_COMPILE_FAILURE_OWNER_UNSUPPORTED")
                result = acceptance.validate_compilation_failure(payload["verdict"], owner=owner)
            else:
                result = getattr(owner, validator_name)(payload["verdict"])
        else:
            value = read_completed_v2_delivery(**payload["delivery"])
            result = {"status": "verified_delivery", "value": value}
    except Exception as error:
        reason = str(error)
        result = {"status": "unconfirmed", "reason": reason if reason.startswith(
            ("INDEPENDENT_EVIDENCE_", "STRATEGY_REPOSITORY_", "STRATEGY_RESTRICTED_")) else type(error).__name__}
    print(json.dumps(result))


def _verify_originals(reader, **payload):
    code_root = Path(__file__).resolve().parents[4]
    program = ("import sys;sys.path.insert(0," + repr(str(code_root)) + ");"
        "from src.observability.dashboard.services.run_evidence import _independent_verifier_main;"
        "_independent_verifier_main()")
    completed = subprocess.run([sys.executable, "-I", "-B", "-c", program],
        input=json.dumps({**payload, "roots": [str(root) for root in reader.browser.access_roots]}),
        capture_output=True, text=True, timeout=60, check=False)
    return json.loads(completed.stdout) if completed.returncode == 0 else {}


def _verified_independent_acceptance(reader, fact, contexts, native_facts):
    """Normalize qualified verdict originals, never copied acceptance flags."""
    value, reference = fact["value"], fact["ref"]
    fact["verification"] = {"status": "unconfirmed"}
    try:
        compile_failure = (value.get("verdict_kind") == "compilation_failed"
            and value.get("task_success") is False and "preservation_passed" in value
            and value["preservation_passed"] is None and value.get("tests_executed") is False)
        if (value.get("independent") is not True or value.get("batch_complete") is not True
                or type(value.get("task_success")) is not bool
                or (type(value.get("preservation_passed")) is not bool and not compile_failure)):
            raise ValueError("INDEPENDENT_EVIDENCE_VERDICT_INCOMPLETE")
        export, row = reader.reference(value.get("execution_ref"), Path(reference["path"]))
        if not export or row.get("status") != "verified":
            raise ValueError("INDEPENDENT_EVIDENCE_EXECUTION_UNAVAILABLE")
        native_ref, candidate_id = export.get("native_execution_ref"), value.get("candidate_source_id")
        natives = [item["value"] for item in native_facts if _ref_identity(item["ref"]) == _ref_identity(native_ref)]
        candidate_ref = export.get("candidate_state", {}).get("candidate_ref")
        if (len(natives) != 1 or not candidate_id or candidate_id != export.get("candidate_source_id")
                or natives[0].get("candidate_source_id") not in (None, candidate_id)
                or candidate_ref != natives[0].get("candidate_ref")):
            raise ValueError("INDEPENDENT_EVIDENCE_CANDIDATE_OR_RUN_CHANGED")
        for context in contexts:
            selected_record = context["value"]
            selected_run_id = selected_record.get("run_id")
            selected = (selected_record.get("result", {})
                if selected_record.get("schema") == "run_outcome_boundary_v1" else selected_record)
            selected_verdict = selected.get("independent_verdict_ref")
            verdict_matches = _ref_identity(selected_verdict) == _ref_identity(reference)
            same_subject = (_ref_identity(selected.get("native_execution_ref")) == _ref_identity(native_ref)
                and selected.get("candidate_source_id") == candidate_id)
            authoritative_record = (context.get("authoritative_run_binding") is True
                and selected_run_id == natives[0].get("run_id"))
            binding_declared = (selected.get("selected_judge_ref") is not None or selected_verdict is not None)
            # Scope: selection checks use only the manifest-bound terminal or listed outcome boundaries.
            # 为什么要有它：显式evidence-context即使复制run/native/candidate，也只能提供证据，不能授予裁判选择权。
            if not authoritative_record or not binding_declared:
                continue
            if (_ref_identity(selected.get("selected_judge_ref")) != _ref_identity(value.get("evaluator_ref"))
                    or not same_subject or selected_verdict is not None and not verdict_matches):
                raise ValueError("INDEPENDENT_EVIDENCE_SELECTED_BINDING_CHANGED")
        configuration, row = reader.reference(value.get("evaluator_ref"), Path(reference["path"]))
        if not configuration or row.get("status") != "verified":
            raise ValueError("INDEPENDENT_EVIDENCE_EVALUATOR_UNAVAILABLE")
        owner, row = reader.reference(configuration.get("adoption_adapter_ref"), Path(row["path"]))
        # Owner source is a non-JSON file: the bound row, not its parsed value, proves availability.
        if row.get("status") != "verified":
            raise ValueError("INDEPENDENT_EVIDENCE_OWNER_UNAVAILABLE")
        verified = _verify_originals(reader, verdict=value, configuration=configuration)
        if verified.get("status") not in {"verified_repository_csharp", "verified_restricted_csharp"}:
            raise ValueError(verified.get("reason", "INDEPENDENT_EVIDENCE_ORIGINALS_UNCONFIRMED"))
        accepted = {"native_execution_ref": native_ref, "candidate_source_id": candidate_id,
            "candidate_ref": candidate_ref, "independent_acceptance_passed": value["task_success"],
            "preservation_suite_passed": value["preservation_passed"],
            "tests_executed": not compile_failure,
            **({"acceptance_failure_kind": "compilation_failed"} if compile_failure else {}),
            "judge_ref": value["evaluator_ref"], "qualification_ref": verified["qualification_ref"],
            "independent_verdict_ref": reference, "independent_execution_ref": value["execution_ref"],
            "model_calls": 0, "measurement_scope": "deterministic_csharp_judge_only_not_total_cost"}
        return {"ref": reference, "value": accepted, "verification": {
            "status": "verified_independent_acceptance", "native_execution_ref": native_ref,
            "candidate_source_id": candidate_id, "judge_ref": value["evaluator_ref"],
            "qualification_ref": verified["qualification_ref"], "verdict_ref": reference,
            "evaluator_evidence": verified}}
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        fact["verification"]["reason"] = str(error)
        reader.issues.append({"status": "unconfirmed_independent_acceptance", "reason": str(error), "ref": reference})
        return None


def _bound_ref(row):
    return {"path": row["path"], "sha256": row["sha256"]}


def _ref_identity(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
        return None
    return (str(Path(ref["path"]).absolute()).casefold(), ref.get("sha256"))


def _context_references(value):
    # 为什么要有它：开发汇总只消费明确的元数据引用，不把隐藏测试或原文递归装入输出。
    if value.get("schema_version") == "independent_strategy_verdict_v1" and isinstance(value.get("execution_ref"), dict):
        yield value["execution_ref"]
    for key, child in value.items():
        if key in _CONTEXT_REFS and isinstance(child, dict):
            yield child
        elif key in {"diagnostic_process_evidence", "result", "process"} and isinstance(child, dict):
            yield from _context_references(child)
        elif key == "call_receipts" and isinstance(child, list):
            for receipt in child:
                if isinstance(receipt, dict) and isinstance(receipt.get("response_ref"), dict):
                    yield receipt["response_ref"]


def _collect_context(reader, inputs, native_facts, selected_run, *, authoritative_refs=()):
    facts, linked = [], []
    seen, pending = set(), [(item, reader.root / "run_manifest.json", False) for item in inputs]
    known = {_ref_identity(row["ref"]) for row in native_facts}
    # Scope: provenance for the manifest-bound terminal and listed outcome boundaries only.
    # 为什么要有它：显式evidence-context可以提供证据，但不能定义任务运行的裁判选择或扩大任务权限。
    authoritative = {_ref_identity(ref) for ref in authoritative_refs if _ref_identity(ref) is not None}
    run_ids = {selected_run}
    configurations = set()
    for native in native_facts:
        path = Path(native["ref"]["path"])
        pending.extend((ref, path, True) for ref in _context_references(native["value"])
                       if _ref_identity(ref) not in known)
        pending.extend((str(p), path, True) for p in path.parent.glob("terminal-learning-receipt-*.json"))
    for key, value in list(reader.values.items()):
        row = reader.records[key]
        if (isinstance(value, dict) and row.get("status") == "verified"
                and value.get("schema", value.get("schema_version")) in
                {"task-agent-delivery-receipt.v2", "run_outcome_boundary_v1", "independent_strategy_verdict_v1", "task-agent-technical-input-audit.v2", "task-agent-host-recovery-config.v2",
                 "task-agent-time-observation.v2"}):
            pending.append((_bound_ref(row), Path(row["path"]), True))
        elif (isinstance(value, dict) and row.get("status") == "verified"
                and (isinstance(value.get("execution_observations"), dict) or isinstance(value.get("stages"), list))):
            pending.append((_bound_ref(row), Path(row["path"]), True))
    deferred = []
    while pending:
        item, origin, inherited = pending.pop(0)
        if isinstance(item, str):
            if not Path(item).is_absolute():
                reader.issues.append({"status": "forbidden", "reason": "Evidence context must be an absolute path"})
                continue
            value, row = reader.read(item)
            if value is not None and row.get("sha256"):
                value, row = reader.read(item, row["sha256"])
        else:
            value, row = reader.reference(item, origin, reader.store_for(origin))
        if not value or row.get("status") != "verified":
            continue
        identity = _ref_identity(_bound_ref(row))
        if identity in seen or value.get("schema_version", value.get("schema")) == "run_outcome_summary_v1":
            continue
        native_refs = [value.get(k) for k in ("native_execution_ref", "original_native_ref", "original_execution_ref")
                       if isinstance(value.get(k), dict)]
        if value.get("schema_version") == "independent_strategy_verdict_v1":
            export, _ = reader.reference(value.get("execution_ref"), Path(row["path"]))
            if export:
                native_refs.append(export.get("native_execution_ref"))
        elif (value.get("schema") == "task-agent-delivery-receipt.v2" and value.get("status") == "built"
                and value.get("whole_task_delivered") is True):
            # Scope: a typed receipt under its actual store can identify its native execution through a bound checkpoint.
            # 为什么要有它：历史交付回执没有顶层运行ID；该关系只准入后续owner验真，不替代交付验证或增加读取权限。
            path = Path(row["path"])
            checkpoint, checkpoint_row = reader.reference(value.get("checkpoint_ref"), path, reader.store_for(path))
            if (checkpoint and checkpoint_row.get("status") == "verified"
                    and checkpoint.get("schema") == "task-agent-delivery-checkpoint.v2"):
                native_refs.append(checkpoint.get("handoff", {}).get("execution_ref"))
        related = inherited or value.get("run_id") in run_ids or any(_ref_identity(ref) in known for ref in native_refs)
        if not related and isinstance(value.get("allocated_config"), str):
            configuration, configuration_ref = reader.read(value["allocated_config"])
            args = (configuration or {}).get("arguments", [])
            if "--run-id" in args and args.index("--run-id") + 1 < len(args):
                configured_id = args[args.index("--run-id") + 1]
                related = configured_id in run_ids
                if related:
                    reader.links.append({"source": row["path"], "target": configuration_ref.get("path"),
                        "relation": "explicit_allocated_configuration_identity", "status": configuration_ref.get("status")})
        process = value.get("process", value)
        argv = process.get("argv", []) if isinstance(process, dict) else []
        related = related or ("--execution-config" in argv and argv.index("--execution-config") + 1 < len(argv)
            and str(Path(argv[argv.index("--execution-config") + 1]).absolute()).casefold() in configurations)
        observations = value.get("execution_observations", value.get("observations", {}))
        if isinstance(observations, dict):
            related = related or any(isinstance(obs, dict) and (obs.get("attributes", {}).get("product_run_id") in run_ids
                or obs.get("attributes", {}).get("intervention", {}).get("run_id") in run_ids)
                for obs in observations.values())
        if isinstance(value.get("stages"), list):
            related = related or any(isinstance(stage, dict) and stage.get("data", {}).get("attributes", {})
                .get("intervention", {}).get("run_id") in run_ids for stage in value["stages"])
        if isinstance(value.get("native_execution_ref"), dict) and _ref_identity(value["native_execution_ref"]) not in known:
            related = False
        if not related:
            deferred.append((item, origin, inherited))
            continue
        seen.add(identity)
        schema = value.get("schema_version", value.get("schema"))
        if schema == "task-agent-product-execution.v2":
            if identity not in known:
                native_facts.append({"ref": _bound_ref(row), "value": value})
                known.add(identity)
                run_ids.add(value.get("run_id"))
                linked.append(_native_chain(reader, value, Path(row["path"])))
                pending.extend((str(p), Path(row["path"]), True)
                               for p in Path(row["path"]).parent.glob("terminal-learning-receipt-*.json"))
        else:
            fact_ref = dict(item) if isinstance(item, dict) and "artifact_hash" in item else _bound_ref(row)
            fact = {"ref": fact_ref, "value": value,
                "authoritative_run_binding": identity in authoritative}
            if (schema == "task-agent-delivery-receipt.v2" and value.get("status") == "built"
                    and value.get("whole_task_delivered") is True):
                fact["verification"] = {"status": "unconfirmed"}
                store = reader.store_for(Path(row["path"]))
                checkpoint, _ = reader.reference(value.get("checkpoint_ref"), Path(row["path"]), store)
                execution_ref = (checkpoint or {}).get("handoff", {}).get("execution_ref")
                if store:
                    for native in native_facts:
                        if _ref_identity(native["ref"]) != _ref_identity(execution_ref):
                            continue
                        try:
                            # Scope: validate this receipt's originals within exact grants, independently of unrelated index issues.
                            # 为什么要有它：其它日志缺失不应否定实际交付，但其owner的全部派生读取仍须受原查询权限约束。
                            verified = _verify_originals(reader, kind="delivery", delivery={"artifact_store_root": str(store),
                                "receipt_ref": str(Path(row["path"]).relative_to(store)).replace("\\", "/"),
                                "native_execution_ref": native["ref"]})
                            fact["verification"] = verified
                            if verified.get("status") != "verified_delivery":
                                reader.issues.append({"status": "unconfirmed_delivery", "ref": fact_ref,
                                    "reason": verified.get("reason", "DELIVERY_ORIGINALS_UNCONFIRMED")})
                            break
                        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                            fact["verification"] = {"status": "unconfirmed", "reason": str(error)}
            facts.append(fact)
            if isinstance(value.get("allocated_config"), str):
                configurations.add(str(Path(value["allocated_config"]).absolute()).casefold())
        pending.extend((ref, Path(row["path"]), True) for ref in _context_references(value)
                       if _ref_identity(ref) != identity)
        if deferred:
            pending.extend(deferred)
            deferred = []
    for item, _, _ in deferred:
        reader.issues.append({"status": "unrelated_context", "reason": "Context has no verified relation to the selected run",
            "context": item if isinstance(item, str) else item.get("path")})
    for fact in list(facts):
        if fact["value"].get("schema_version") == "independent_strategy_verdict_v1":
            accepted = _verified_independent_acceptance(reader, fact, facts, native_facts)
            if accepted:
                fact.update(accepted)
    return facts, linked


def _initial_public_feedback(reader, executions, native_facts, contexts):
    for fact in contexts:
        launch = fact["value"]
        if not (launch.get("new_task") is True and launch.get("original_task_resumed") is False
                and launch.get("public_feedback_ref") and launch.get("original_native_ref")
                and launch.get("starting_candidate_source_id")):
            continue
        original = next((row for row in native_facts if _ref_identity(row["ref"]) == _ref_identity(launch["original_native_ref"])), None)
        if not original or original["value"].get("candidate_ref") != launch.get("starting_candidate_ref"):
            continue
        candidate, candidate_ref = reader.reference(original["value"]["candidate_ref"], Path(original["ref"]["path"]),
            reader.store_for(Path(original["ref"]["path"])))
        if not candidate or candidate_ref.get("status") != "verified" or candidate.get("candidate_source_id") != launch["starting_candidate_source_id"]:
            continue
        source, source_ref = reader.reference(launch["public_feedback_ref"], Path(fact["ref"]["path"]))
        if not source or source_ref.get("status") != "verified":
            continue
        expected = {"public_check": {"summary": source.get("verification_summary"), "observations": source.get("observations")}}
        for execution in executions:
            if (not execution.get("turns") or "native_ref" not in execution
                    or execution["native_ref"]["path"] == original["ref"]["path"]):
                continue
            turn = execution["turns"][0]
            provider, _ = reader.reference(_bound_ref(turn["provider_request_ref"]), Path(fact["ref"]["path"])) if turn["provider_request_ref"].get("sha256") else (None, None)
            if not provider or not turn.get("send_attempt_observed") or not turn.get("response_observed"):
                continue
            matched = False
            for message in provider.get("messages", []):
                if message.get("role") != "user":
                    continue
                content = message.get("content")
                try:
                    content = json.loads(content) if isinstance(content, str) else content
                    text = content.get("task_requirements", {}).get("original_request", "")
                    tail = text[text.rfind('\n{"public_check":'):].strip()
                    matched = matched or _json_equal(json.loads(tail), expected)
                except (ValueError, TypeError, AttributeError):
                    continue
            if matched:
                observations = expected["public_check"]["observations"] or []
                fields = {"test_name": ("name", "test_name"), "assertion_details": ("details", "assertion_details"),
                    "location": ("location", "source_location")}
                missing = [field for field, aliases in fields.items() if not observations or not all(
                    isinstance(obs, dict) and any(obs.get(key) or (obs.get("observed") or {}).get(key)
                        for key in aliases) for obs in observations)]
                execution["feedback_links"].append({"turn": turn["turn"], "name": "initial_public_check",
                    "origin": "explicit_exposed_diagnostic_launch", "launch_ref": fact["ref"],
                    "feedback_ref": launch["public_feedback_ref"], "candidate_ref": launch["starting_candidate_ref"],
                    "candidate_source_id": launch["starting_candidate_source_id"], "request_ref": turn["request_ref"],
                    "provider_request_ref": turn["provider_request_ref"], "included_in_provider_request": True,
                    "response_observed": True, "observation_count": len(observations),
                    "diagnostic_details": "incomplete" if missing else "fields_present_not_semantic_sufficiency",
                    "missing_fields": missing,
                    "adoption_or_repair_proven": False})


def query_run_evidence(*, allowed_roots, run_id, evidence_context=(), evidence_roots=()):
    """Developer/CI read-only view. Not a product-model tool or authorization."""
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) is None:
        raise ValueError("EVIDENCE_RUN_ID_INVALID")
    if not all(isinstance(items, (tuple, list)) for items in (evidence_context, evidence_roots)):
        raise ValueError("EVIDENCE_CONTEXT_AND_ROOTS_REQUIRE_EXPLICIT_LISTS")
    browser = RunRecordBrowser(allowed_roots)
    matches, issues = _resolve(browser, run_id)
    report = {"schema_version": "run_evidence_v1", "run_id": run_id, "view": "developer_evidence",
        "read_only": True, "query_effects": {"model_calls": 0, "builds": 0, "tests": 0, "recoveries": 0, "writes": 0},
        "issues": issues, "complete": False, "executions": [], "records": [], "links": [],
        "completeness_scope": "bounded_index_and_reference_checks_not_task_acceptance",
        "delivery_qualification": "not_evaluated_use_original_acceptance_and_authorization",
        "limits": ["Associations do not prove understanding, adoption, correctness or delivery.",
            "No timestamp-only causal links. Developer view is not supplied to product models.",
            "Integrity is hash/reference consistency, not external authenticity or independent business grading."]}
    if len(matches) != 1 or issues:
        report.update(status="ambiguous" if len(matches) > 1 else "incomplete_index" if issues else "not_found",
            matches=matches)
        return _sanitize(report, [])
    root = Path(matches[0]["run_root"])
    reader = EvidenceReader(root, evidence_roots)
    manifest, manifest_ref = reader.read(root / "run_manifest.json")
    terminal = (manifest or {}).get("terminal_record")
    result, result_ref = reader.reference(terminal, root / "run_manifest.json") if terminal else reader.read(root / "run_result.json")
    if any(v.get("run_id") != run_id for v in (manifest, result) if v is not None):
        report.update(status="identity_conflict", issues=[{"status": "identity_conflict", "reason": "Manifest/result business identity mismatch"}])
        return _sanitize(report, [])
    for value, ref in ((manifest, manifest_ref), (result, result_ref)):
        if value:
            reader.expand(value, Path(ref["path"]), root / "a" if (root / "a" / "v2").is_dir() else None)
    if not terminal:
        reader.issues.append({"status": "missing", "reason": "No manifest-bound terminal record; terminal is indexed only"})
    selected = []
    for i, (path, directory, issue) in enumerate(reader.browser._walk(root)):
        if i >= MAX_ENTRIES:
            reader.issues.append({"status": "truncated", "reason": "Run index scan limit reached"})
            break
        if issue:
            reader.issues.append({**issue, "path": str(path)})
        if directory or issue:
            continue
        if (path.name in {"execution.json", "integrity-error.json"} or path.name.endswith("-fact.json")
                or path.parent.name in {"session-checkpoints", "delivery-receipts"}
                or path.name.startswith("provider-outcome-")):
            selected.append(path)
    executions, facts, lineage, native_facts = [], [], [], []
    for key in ("resumed_from_checkpoint_ref", "resumed_from_delivery_receipt_ref", "resumed_from_rebase_ref", "original_execution_ref", "parent_run_ref"):
        if (result or {}).get(key):
            value, ref = reader.reference(result[key], root / "run_result.json", root / "a")
            lineage.append({"kind": key, "ref": ref, "status": "reference_verified" if value else "unconfirmed",
                "claim": "explicit_recorded_lineage_not_new_execution_or_success"})
    for path in selected:
        value, ref = reader.read(path)
        if not value:
            continue
        schema = value.get("schema_version", value.get("schema"))
        if schema == "task-agent-product-execution.v2":
            if value.get("run_id") != run_id:
                lineage.append({"kind": "separate_run_not_merged", "run_id": value.get("run_id"), "ref": ref})
                continue
            executions.append(_native_chain(reader, value, path))
            bound = reader.read(path)[1]
            if bound.get("status") == "verified":
                native_facts.append({"ref": _bound_ref(bound), "value": value})
        elif schema in {"csharp_repository_stage_fact_v1", "csharp_repository_integrity_v1"}:
            reader.expand(value, path, _store_for(path, root))
            facts.append({"ref": ref, "schema": schema, "stage": value.get("stage"), "status": value.get("status"),
                "candidate_ref": value.get("context", {}).get("candidate_ref"),
                "candidate_source_id": value.get("context", {}).get("candidate_source_id"),
                "execution": _preview(value.get("execution")), "checks": value.get("checks"),
                "claim": "recorded_execution_fact_not_acceptance"})
        elif path.parent.name in {"session-checkpoints", "delivery-receipts"}:
            checkpoint = _checkpoint_chain(reader, value, path, run_id, manifest)
            if checkpoint is not None:
                executions.append(checkpoint)
            reader.expand(value, path, _store_for(path, root))
            lineage.append({"kind": "recovery_or_delivery_reference", "ref": ref,
                "claim": "checkpoint_presence_does_not_prove_resume", "fields": list(value)})
    terminal_context = [_bound_ref(result_ref)] if result_ref.get("status") == "verified" else []
    outcome_boundaries = (manifest or {}).get("outcome_boundaries") or []
    authoritative_contexts = [*(terminal_context if terminal else []), *outcome_boundaries]
    contexts, linked = _collect_context(reader, [*terminal_context, *evidence_context, *outcome_boundaries],
        native_facts, run_id, authoritative_refs=authoritative_contexts)
    _initial_public_feedback(reader, executions, native_facts, contexts)
    # Only a verified acceptance subject may associate its original native-check measurement.
    # 为什么要有它：补成本沿用同一身份和读取边界，缺计量不改变已验证的验收结果。
    cost_binding_keys = {cost_reference_identity(ref) for ref in [*(terminal_context if terminal else []),
        *((manifest or {}).get("outcome_boundaries") or [])]}
    cost_binding_keys.discard(None)
    cost_result_keys = set()
    for context in contexts:
        if cost_reference_identity(context["ref"]) not in cost_binding_keys:
            continue
        binding = context["value"]
        binding = binding.get("result", {}) if binding.get("schema") == "run_outcome_boundary_v1" else binding
        result_key = cost_reference_identity(binding.get("independent_result_ref"))
        if result_key is not None:
            cost_result_keys.add(result_key)
    cost_contexts = [row["value"] for row in contexts if cost_reference_identity(row["ref"]) in cost_result_keys]
    for fact in contexts:
        verification = fact.get("verification", {})
        if (verification.get("status") != "verified_independent_acceptance"
                or verification.get("evaluator_evidence", {}).get("status") != "verified_repository_csharp"):
            continue
        verdict, row = reader.reference(fact["ref"], root / "run_manifest.json")
        if not verdict or row.get("status") != "verified":
            continue
        measurement, issues = read_independent_check_cost(verdict=verdict, verdict_ref=fact["ref"],
            authoritative_contexts=cost_contexts, subject=fact["value"],
            read_reference=lambda reference: reader.reference(reference, Path(fact["ref"]["path"])))
        reader.issues.extend(issues)
        if measurement is not None:
            fact["value"]["independent_cost"] = measurement
    # 为什么要有它：恢复的累计原件可能重复包含旧调用，只按准确请求引用去重，不把预算或缓存输入再加一次。
    unique, disputed = {}, set()
    for execution in executions:
        for turn in execution["turns"]:
            identity = (turn["request_ref"].get("path"), turn["request_ref"].get("sha256"), turn.get("reservation_id"))
            if identity[1]:
                if identity in disputed:
                    continue
                old = unique.get(identity)
                if old and old["response_ref"].get("sha256") and turn["response_ref"].get("sha256") != old["response_ref"]["sha256"]:
                    reader.issues.append({"status": "ambiguous", "reason": "One request identity has conflicting response records"})
                    unique[identity] = {**old, "usage": None}
                    # 为什么要有它：第三份恢复或checkpoint副本不能消除已观察到的响应冲突。
                    disputed.add(identity)
                    continue
                unique[identity] = turn
    cost = {"scope": "unique_v2_technical_requests_only_not_whole_task_or_single_context", "requests": len(unique),
        "identity_basis": "request_path_sha256_and_reservation_id_not_content_only",
        "recorded_run_budget": (result or {}).get("model_call_budget", (manifest or {}).get("model_call_budget")),
        "whole_task_cost_complete": False, "money": None, "human_help": "not_inferred",
        **_baseline_build_cost(manifest, manifest_ref)}
    if cost["recorded_run_budget"] is None:
        checkpoint_budgets = [row["budget_after"] for row in executions
            if row.get("execution_kind") == "retained_session_checkpoint" and isinstance(row.get("budget_after"), dict)]
        if len(checkpoint_budgets) == 1:
            cost["recorded_run_budget"] = checkpoint_budgets[0]
    for key in ("input_tokens", "output_tokens", "cached_input_tokens"):
        amounts = [(turn.get("usage") or {}).get(key) for turn in unique.values()]
        known = [n for n in amounts if type(n) is int and n >= 0]
        cost[key] = {"known_sum": sum(known), "unknown_requests": len(amounts) - len(known)}
    projections = []
    for (path, _), value in list(reader.values.items()):
        if not isinstance(value, dict):
            continue
        if value.get("schema") in {"task-agent-candidate.v2", "task-agent-check.v2", "task-agent-public-check-feedback.v2", "task-agent-delivery-receipt.v2", "task-agent-delivery-checkpoint.v2"}:
            projections.append({"path": path, "schema": value["schema"], "candidate_source_id": value.get("candidate_source_id"),
                "candidate_ref": value.get("candidate_ref"), "parent_revision_ref": value.get("parent_revision_ref"),
                "status": value.get("status"), "changes": _preview(value.get("changes")),
                "delivered_artifact_refs": value.get("delivered_artifact_refs"),
                "claim": "indexed_original_not_new_acceptance"})
    if not native_facts:
        reader.issues.append({"status": "missing", "reason": "No v2 native execution indexed; legacy manifest references remain available"})
    terminal = {key: _preview((result or {}).get(key)) for key in (
        "run_id", "status", "whole_task_delivered", "current_stage", "completion_classification", "task_agent_outcome", "delivery_ref",
    )}
    if (result or {}).get("status") == "explained":
        terminal["explanation_ref"] = _preview(result.get("explanation_ref"))
        explanation = result.get("explanation")
        reproduction = explanation.get("reproduction") if isinstance(explanation, dict) else None
        if isinstance(reproduction, dict):
            terminal["verification_status"] = explanation.get("verification_status")
            terminal["reproduction"] = {key: reproduction.get(key) for key in (
                "attempted", "command_started", "feedback_delivered", "initiator", "status",
            )}
    report.update(status="partial" if reader.issues else "ok", complete=not reader.issues,
        run_root=str(root), manifest_ref=manifest_ref, result_ref=result_ref,
        terminal=terminal,
        executions=executions, stage_facts=facts, lineage=lineage, artifacts=projections, cost=cost,
        records=list(reader.records.values()), links=reader.links, issues=reader.issues)
    report["linked_executions"] = linked
    from src.mod_agent.evaluation.benchmark_outcome_ledger import project_native_outcome
    report["outcome"] = project_native_outcome({"report": report, "native_facts": native_facts, "context_facts": contexts})
    return _sanitize(report, [])


def render_evidence_markdown(report):
    lines = [f"# 运行证据：{report['run_id']}", "", f"状态：{report['status']}；索引及引用检查完整：{report.get('complete', False)}（非任务验收）。只读查询，不执行任务。", "",
        "关联只证明记录之间的联系，不证明模型理解、采纳或业务成功。", ""]
    for execution in report.get("executions", []):
        checkpoint = execution.get("execution_kind") == "retained_session_checkpoint"
        title = "暂停检查点请求/用量投影" if checkpoint else "实际请求与行动"
        lines += [f"## {title}", "", "| 轮次 | 请求准备 | 发送尝试 | 响应 | 请求动作 |", "|---|---|---|---|---|"]
        for turn in execution["turns"]:
            names = ", ".join(c.get("name", "unknown") for c in turn["requested_actions"])
            lines.append(f"| {turn['turn']} | {turn['request_prepared']} | {turn['send_attempt_observed']} | {turn['response_observed']} | {names} |")
        if checkpoint:
            lines += ["", "动作/反馈未展开；此处只投影已保存请求和用量，不表示没有执行动作或反馈。", ""]
            continue
        lines += ["", "已执行动作（不将计划内容当作代码修改）：", "```json", json.dumps([
            {key: row.get(key) for key in ("turn", "call_id", "name", "status", "action_kind", "result_ref")}
            for row in execution["actions"]], ensure_ascii=False, indent=2), "```", "",
            "公开反馈进入请求（不证明采纳）：", "```json", json.dumps([
                {key: row.get(key) for key in ("turn", "call_id", "matches_recorded_tool_result", "included_in_provider_request", "request_ref")}
                for row in execution["feedback_links"]], ensure_ascii=False, indent=2), "```", ""]
    for title, key in (("任务结果与已知成本", "outcome"), ("累计成本与口径", "cost"), ("阶段事实", "stage_facts"), ("恢复或另开诊断", "lineage"),
                       ("缺口", "issues"), ("原件索引", "records"), ("精确引用关联", "links")):
        value = report.get(key)
        if isinstance(value, list) and len(value) > 30:
            value = {"items": value[:30], "display_truncated": True, "total_items": len(value),
                "full_index": "same command with --format json"}
        lines += [f"## {title}", "", "```json", json.dumps(value, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)
