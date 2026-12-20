"""Read a finished solver record and an explicitly selected, trusted evaluator slot."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .patch_worker_json import _parse_object
from .swebench_snapshot import public_instance_identity
from .task_agent_v2_state import _no_links
from .task_completion import RepairProgress, with_independent_result


def _require(ok, message):
    if not ok:
        raise ValueError(f"SWE-bench review: {message}")


def _read(path: Path, ref: dict | None = None) -> bytes:
    # 为什么要有它：由调用方选择本机原件，只核对回执中的路径，不跟随其中任意的读取请求。
    _no_links(path.absolute())
    raw = path.read_bytes()
    if ref is not None:
        _require(ref == {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()},
                 f"file identity mismatch: {path.name}")
    return raw


def _bound(path: Path, ref: dict) -> dict:
    _require(isinstance(ref, dict), f"missing reference for {path.name}")
    return _parse_object(_read(path, ref))


def _behavior(path: Path, out: dict) -> str:
    from .swebench_proof import behavior_state, observe, validate_test

    reg = _parse_object(_read(path.with_name("registration.json")))
    baseline = reg["baseline_revision_ref"]
    _require(reg["prove_repair"] is True and baseline == out["baseline_revision_ref"]
             and reg["instance"]["instance_id"] == out["instance_id"], "wrong behavior registration")
    events = out["verification_history"]
    executions = [e for e in events if e["event"] in ("reproduction", "run")]
    _require(len(executions) == out["public_executions"] <= 6, "public budget mismatch")
    # 为什么要有它：只能从当前评分目录重新读取已绑定的脚本和日志，不能只信求解器给出的通过标记。
    for index, event in enumerate(executions, 1):
        log = path.with_name(f"public-{index}.log")
        _require(event["image_id"] == reg["public_check"]["image_id"] and log.name == event["log"],
                 "different verification environment")
        if event["status"] != "completed":
            continue
        raw = _read(log)
        _require(hashlib.sha256(raw).hexdigest() == event["log_sha256"], "changed public log")
        if event["event"] == "reproduction":
            digest = event["test_sha256"]
            _require(re.fullmatch("[0-9a-f]{64}", digest), "invalid test identity")
            test = _read(path.with_name(f"test-{digest}.txt")).decode("utf8")
            _require(validate_test(test) == digest, "changed reproduction")
            facts = observe({**event, "public_output_tail": raw[-5000:].decode("utf8", "replace")}, test)
            _require(facts["assertion"] == event["assertion"] and facts.get("failed_at") == event["failed_at"]
                     and facts.get("reached", []) == event["reached"], "unconfirmed assertion")
            if "test_suggestions" in reg or facts.get("runner") == "pytest":
                _require(event.get("runner") in {"script", "pytest"}, "missing test context")
                if facts.get("runner"):
                    _require(facts["runner"] == event["runner"] and facts.get("test_path") == event["test_path"]
                             and facts.get("fixtures", []) == event["fixtures"]
                             and facts.get("api_calls", []) == event["api_calls"], "test context changed")
    if out["delivery"]["public_check"] == "passed":
        _require(executions and executions[-1]["event"] == "run" and "example" not in executions[-1]
                 and executions[-1]["status"] == "completed" and executions[-1]["exit_code"] == 0
                 and executions[-1]["revision"] == out["candidate_ref"], "missing final regression pass")
    return behavior_state(events, baseline, out["candidate_ref"])


def _solver(path: Path, out: dict) -> dict:
    candidate = out["candidate_ref"]
    finish = out["explicit_finish"]
    changed = bool(out.get("prediction"))
    _require(type(finish) is bool and (not changed or re.fullmatch(r"v2/candidate/[a-f0-9]{64}\.json", candidate)),
             "invalid solver result")
    _require(out.get("official_verdict") is None, "solver cannot supply an official verdict")
    registration = path.with_name("registration.json")
    if registration.exists():
        mode = _parse_object(_read(registration)).get("prove_repair", False)
        _require(mode is ("behavior_check" in out.get("delivery", {})), "behavior evidence mode mismatch")
    if "delivery" not in out:
        # 为什么要有它：旧记录没有逐版检查状态，不能依据存在预测文件补写通过。
        return dict(candidate_ref=candidate, has_patch=changed, syntax="unknown", public_check="unknown",
                    ready_for_review=False, explicit_finish=finish, independent="not_evaluated")
    status = out["delivery"]
    proof = _behavior(path, out) if "behavior_check" in status else None
    current = RepairProgress(candidate, changed, status["syntax"], status["public_check"], proof)
    expected = current.delivery(explicit_finish=finish)
    _require(status == expected, "solver delivery does not match the current patch")
    return expected


def _match_solver(path: Path, out: dict, binding: dict, receipt: dict) -> None:
    reg = _bound(path.with_name("registration.json"), binding["registration"])
    instance = public_instance_identity(reg["instance"], reg["instance"]["split"])
    prediction = out.get("prediction")
    _require(isinstance(prediction, dict) and instance["split"] == "test", "expected a test prediction")
    _require(all(prediction[k] == v for k, v in instance.items()), "prediction version mismatch")
    _require(instance["instance_id"] == out["instance_id"] == receipt["case"] == binding["instance_id"]
             and instance["base_commit"] == receipt["base_commit"] == binding["base_commit"],
             "wrong issue or base commit")
    _require(reg["contract_ref"] == binding["contract_ref"] == prediction["contract_ref"]
             and re.fullmatch(r"v2/contract/[a-f0-9]{64}\.json", reg["contract_ref"])
             and out["candidate_ref"] == binding["candidate_ref"] == prediction["candidate_ref"]
             and binding["explicit_finish"] is out["explicit_finish"]
             and binding["solver_status"] == out["solver_status"], "wrong contract, candidate or handoff")
    ref = binding["prediction"]
    _require(ref == receipt["prediction_ref"] and ref["path"] == prediction["output"]
             and ref["sha256"] == binding["prediction_sha256"] == prediction["sha256"],
             "prediction binding mismatch")
    submitted = _bound(path.with_name("prediction.jsonl"), ref)
    patch = submitted["model_patch"]
    _require(submitted["instance_id"] == receipt["case"]
             and submitted["model_name_or_path"] == "RepoForge/" + reg["model"].replace(":", "-")
             and isinstance(patch, str) and patch.strip()
             and hashlib.sha256(patch.encode()).hexdigest() == binding["patch_sha256"] == receipt["patch_sha256"],
             "wrong prediction content")


def _official(slot: Path, binding: dict, receipt: dict) -> tuple[dict, bool | None]:
    case = receipt["case"]
    _require(receipt["arm"] == "repoforge" and receipt["run_id"] == slot.name
             and re.fullmatch("[a-z0-9-]{1,64}", slot.name), "wrong evaluator slot")
    _require(all(binding[key] == receipt[key] for key in (
        "image_id", "dataset_sha256", "harness", "official_summary", "official_instance"
    )) and receipt["harness"] == "swebench 5.0.2", "inconsistent evaluator identity")
    summary = _bound(slot / f"repoforge.{slot.name}.json", receipt["official_summary"])
    _require(summary["submitted_ids"] == [case] and all(
        summary[key] in ([], [case]) for key in ("resolved_ids", "unresolved_ids")
    ), "wrong official summary")
    decisions = [k for k in ("resolved", "unresolved") if case in summary[k + "_ids"]]
    _require(len(decisions) <= 1, "contradictory official summary")
    verdict = decisions[0] if decisions else None
    _require(verdict == binding["official_resolution"], "wrong official result")
    run = slot / "logs/run_evaluation" / slot.name / "repoforge" / case
    counts = {}
    if receipt["official_instance"] is not None:
        report = _bound(run / "report.json", receipt["official_instance"])
        _require(set(report) == {case}, "wrong official instance")
        fields = report[case]
        for group, tests in fields.pop("tests_status", {}).items():
            _require(set(tests) == {"success", "failure"} and all(
                isinstance(names, list) and all(isinstance(n, str) and n.strip() for n in names)
                for names in tests.values()
            ), "invalid test results")
            counts[group] = {kind: len(names) for kind, names in tests.items()}
        _require(fields == receipt["official_fields"], "official detail mismatch")
    else:
        fields = {}
    _require(counts == receipt["checks"] and counts.get("FAIL_TO_PASS") == binding["target"]
             and counts.get("PASS_TO_PASS") == binding["preservation"], "inconsistent test counts")
    target, preserved = counts.get("FAIL_TO_PASS"), counts.get("PASS_TO_PASS")
    output = _read(run / "test_output.txt", receipt["test_output"]) if receipt.get("test_output") else b""
    transfers = {}
    for ref in receipt["transferred"]:
        dest = ref["dst"]
        _require(dest in ("/tmp/patch.diff", "/eval.sh") and dest not in transfers, "unexpected transfer")
        _read(run / Path(dest).name, {"path": ref["path"], "sha256": ref["sha256"]})
        transfers[dest] = ref["sha256"]
    if "/tmp/patch.diff" in transfers:
        _require(transfers["/tmp/patch.diff"] == receipt["patch_sha256"], "different patch sent for evaluation")
    qualified = binding["controls_qualified"]
    _require(type(qualified) is bool and binding["harness_disposition"] == receipt["disposition"],
             "invalid qualification or disposition")
    # 为什么要有它：官方汇总可能在测试进程未启动时仍列出未解决，未执行不能说成行为检查通过或失败。
    tested = bool(verdict and target and preserved and output
                  and target["success"] + target["failure"] and preserved["success"] + preserved["failure"]
                  and summary["completed_ids"] == [case] and not summary["error_ids"]
                  and not summary.get("infra_failure_ids") and fields.get("infra_failure") is False
                  and fields.get("patch_exists") is True and fields.get("patch_successfully_applied") is True
                  and len(transfers) == 2)
    if tested:
        _require(fields.get("resolved") is (verdict == "resolved") and receipt["disposition"] == verdict,
                 "conflicting official decision")
    if verdict == "resolved":
        _require(tested and not target["failure"] and not preserved["failure"], "missing passing tests")
    decision = verdict == "resolved" if qualified and tested else None
    if tested:
        _require(binding["business_decision"] == (verdict if qualified else "unconfirmed_control_mismatch"),
                 "control assessment disagrees with independent decision")
    reason = "controls_unqualified" if not qualified else verdict if tested else "unconfirmed"
    return dict(official_verdict=verdict, controls_qualified=qualified, target=target,
                preservation=preserved, reason=reason, receipt_ref=binding["receipt"]), decision


def _task_status(delivery: dict) -> str:
    # 为什么要有它：求解会话结束只证明不再请求模型，维护者的任务结论由当前补丁和独立证据决定。
    if not delivery["has_patch"]:
        return "no_patch"
    if delivery["independent"] != "not_evaluated":
        return {"passed": "verified", "failed": "needs_revision",
                "unconfirmed": "independent_unconfirmed"}[delivery["independent"]]
    if (delivery["syntax"] == "failed" or delivery["public_check"] == "failed"
            or delivery.get("behavior_check") == "failed"):
        return "needs_revision"
    return "awaiting_independent_check" if delivery["ready_for_review"] else "candidate_only"


def review_outcome(outcome: Path, receipt: Path | None = None) -> dict:
    """Return a new review projection. Only an evaluator-owned receipt can add independent evidence."""
    try:
        binding = None
        if receipt is not None:
            receipt = receipt.absolute()
            _require(receipt.name == "receipt.json", "select the independent receipt.json")
            binding_path = receipt.with_name("binding.json")
            if binding_path.exists():
                binding = _parse_object(_read(binding_path))
                raw = _bound(receipt, binding["receipt"])
                out = _bound(outcome, binding["outcome"])
            else:
                raw = _parse_object(_read(receipt))
                out = _parse_object(_read(outcome))
                _require("delivery" not in out and raw["arm"] == "repoforge"
                         and raw["case"] == out["instance_id"] and raw["base_commit"] == out["prediction"]["base_commit"]
                         and raw["prediction_ref"]["sha256"] == out["prediction"]["sha256"],
                         "missing independent binding")
        else:
            out = _parse_object(_read(outcome))
        delivery = _solver(outcome, out)
        evidence = dict(official_verdict=None, controls_qualified=None, target=None, preservation=None,
                        reason="not_evaluated", receipt_ref=None)
        if receipt is not None:
            decision = None
            if binding is not None:
                _match_solver(outcome, out, binding, raw)
                evidence, decision = _official(receipt.parent, binding, raw)
            else:
                evidence["reason"] = "legacy_binding_unavailable"
            delivery = with_independent_result(delivery, resolved=decision)
        progress = out.get("progress")
        if progress:
            # 为什么要有它：预算截止时也应能按原调用记录查验读到哪里，不能把中间版本当成交付。
            events = _read(outcome.with_name("events.jsonl"))
            _require(hashlib.sha256(events).hexdigest() == progress["events_sha256"]
                     and progress["candidate_ref"] == out["candidate_ref"], "changed progress evidence")
        return {key: out[key] for key in ("instance_id", "solver_status", "candidate_ref", "explicit_finish")} | {
            "task_status": _task_status(delivery), "delivery": delivery, **evidence,
            **({"progress": progress, "termination": out["termination"]} if progress else {}),
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed SWE-bench evidence") from exc
