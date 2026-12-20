"""Export a local, hash-checked handoff bundle from the existing review entry."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts import dsh_run_request as bridge
from scripts.dsh_repository_review import review
from src.mod_agent.domain.csharp_repository_backend import (
    CSharpRepositoryProfile,
    validate_candidate_report_v2,
)
from src.mod_agent.model_qualification import read_bound_json
from src.mod_agent.task_agent_execution import _read
from src.mod_agent.task_agent_v2_state import TaskAgentV2State, _no_links


def _file_digest(path, destination=None):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
            if destination is not None:
                destination.write(block)
    return digest.hexdigest()


def _verified_build_files(report, run_root):
    verification = _read(report["verification_ref"], run_root)
    compilation = _read(report["validation_results"]["full_compilation"]["report_ref"], run_root)
    profile = CSharpRepositoryProfile(report["profile_ref"])
    source = Path(verification["source_root"])
    _no_links(source)
    refs = compilation["built_artifact_refs"]
    if (
        source.parent.parent != profile.task_work_root(run_root) / "c"
        or source.name != "s"
        or compilation["status"] != "passed"
        or compilation.get("all_required_files_compiled") is not True
        or verification["build_execution"].get("build_executed") is not True
        or any(
            verification["build_execution"].get(k) != 0
            for k in ("build_exit_code", "restore_exit_code")
        )
        or compilation["build_execution"] != verification["build_execution"]
        or verification["build_result"]["artifact_verification"]["status"] != "verified"
        or not refs
        or refs != verification["built_artifact_refs"]
    ):
        raise ValueError("No verified build artifacts for this exact candidate")
    # 为什么要有它：构建通过后公开测试仍可能失败；只允许导出同一候选签收且在项目配置中声明的产物。
    declared = profile.data["expected_artifacts"]
    by_path = {Path(row["path"]): row["sha256"] for row in refs}
    if len(by_path) != len(refs) or set(by_path) != {source / name for name in declared}:
        raise ValueError("Build artifact paths differ from the registered outputs")
    files = {}
    for name in declared:
        path = source / name
        _no_links(path)
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Build artifact path changed")
        files["build/" + name] = (path, by_path[path])
    return files


def package_review(output, *, include_build_artifacts=False, **selection):
    evidence = review(**selection)
    card = evidence["review"]
    output = Path(output).absolute()
    _no_links(output)
    if (
        output.suffix.lower() != ".zip"
        or not output.parent.is_dir()
        or output.resolve().is_relative_to(Path(selection["workspace"]).resolve())
    ):
        raise ValueError(
            "Choose a local ZIP outside the reviewed repository in an existing directory"
        )
    summary = {
        k: card[k]
        for k in (
            "run_id",
            "candidate_ref",
            "candidate_source_id",
            "baseline_ref",
            "public_check_status",
        )
    }
    independent = evidence["independent"]
    summary["maintainer"] = card["maintainer"]
    summary["investigation"] = (evidence.get("historical_baseline") or {}).get("investigation")
    summary["independent"] = {
        k: independent[k] for k in ("status", "passed", "total") if k in independent
    }
    for key in ("source", "trx_ref"):
        if key in independent:
            summary["independent"][key + "_sha256"] = independent[key]["sha256"]
    native = read_bound_json(card["native_execution_ref"])
    if (
        native.get("run_id") != card["run_id"]
        or (not card.get("historical_candidate") and native.get("candidate_ref") != card["candidate_ref"])
    ):
        raise ValueError("Native execution differs from the selected candidate")
    summary["native_execution_sha256"] = card["native_execution_ref"]["sha256"]
    summary["execution_status"] = native["status"]
    build_files = {}
    check_ref = card.get("check_ref", native.get("check_ref"))
    if check_ref:
        _, _, _, _, store = bridge._task_run_location(
            bridge._file_ref(Path(selection["execution_config"]))
        )
        state = TaskAgentV2State(store, native["task_contract_ref"])
        check = state.load(check_ref)
        if (
            check.get("candidate_ref") == card["candidate_ref"]
            and check.get("candidate_source_id") == card["candidate_source_id"]
        ):
            checked = validate_candidate_report_v2(
                check["report"], context=_read(check["request_ref"], store), require_pass=False
            )
            if "counts" in checked.get("test_execution_metadata", {}):
                summary["public_counts"] = checked["test_execution_metadata"]["counts"]
            if include_build_artifacts:
                if (
                    checked["candidate_ref"] != card["candidate_ref"]
                    or checked["candidate_source_id"] != card["candidate_source_id"]
                    or checked["task_contract_ref"] != native["task_contract_ref"]
                ):
                    raise ValueError("Build artifacts belong to another candidate")
                build_files = _verified_build_files(checked, store.parent)
    if include_build_artifacts:
        if not build_files:
            raise ValueError("No verified build artifacts for this exact candidate")
        summary["build_artifacts"] = [
            {"member": member, "path": member.removeprefix("build/"), "sha256": sha}
            for member, (_path, sha) in build_files.items()
        ]
    members = {}
    diff = read_bound_json(card["diff_ref"])
    members["candidate.diff"] = diff["unified_diff"].encode("utf-8")
    slots = {slot: card["reports"][slot] for slot in ("before", "after")}
    if independent.get("public_reproduction"):
        slots["acceptance_public_reproduction"] = independent["public_reproduction"]
    if evidence.get("historical_baseline"):
        history = evidence["historical_baseline"]
        slots[
            "parent_repair_before"
            if history.get("origin") == "parent_repair_before"
            else "prior_investigation"
        ] = history
    summary["observations"] = {}
    for slot, observation in slots.items():
        item = {
            k: observation[k]
            for k in (
                "run_id",
                "status",
                "source_revision_ref",
                "operation",
                "result",
                "command_started",
            )
            if k in observation
        }
        if slot in {"parent_repair_before", "acceptance_public_reproduction"}:
            item.update(
                {
                    k: observation[k]
                    for k in ("origin", "route_id", "repair_baseline_ref", "registered_report_checks_passed")
                    if k in observation
                }
            )
        if observation.get("receipt_ref"):
            item["receipt_sha256"] = observation["receipt_ref"]["sha256"]
        item["files"] = []
        for number, report in enumerate(observation.get("reports") or []):
            reference = report["artifact_ref"]
            path = Path(reference["path"])
            _no_links(path)
            if (
                path.name != report["name"]
                or any(c in path.name for c in ("/", "\\", ":"))
                or path.name in (".", "..")
            ):
                raise ValueError("Report name changed")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
                raise ValueError("Report bytes changed")
            member = f"reports/{slot}/{number}/{path.name}"
            members[member] = raw
            item["files"].append(
                {
                    "member": member,
                    "sha256": reference["sha256"],
                    **{
                        k: report[k]
                        for k in ("format", "format_matches", "measurement_present")
                        if k in report
                    },
                }
            )
        summary["observations"][slot] = item
    summary["diff_sha256"] = hashlib.sha256(members["candidate.diff"]).hexdigest()
    members["review.json"] = json.dumps(summary, ensure_ascii=False, indent=2).encode()
    lines = [
        "# 仓库补丁审阅",
        "",
        f"任务 `{card['run_id']}` · 执行状态 `{summary['execution_status']}`",
        "",
        f"公开检查 `{card['public_check_status']}`",
        f"独立验收 `{independent['status']}`",
    ]
    if "total" in independent:
        lines.append(f"独立测试通过 {independent['passed']}/{independent['total']}")
    details = summary["maintainer"]
    if details.get("reported_problem"):
        lines.extend(["", "## 原始委托", "", details["reported_problem"]])
    lines.extend(["", "## 变更意图", "", details["intent"] or "待补充", "", "## 根因与依据", ""])
    investigation = summary["investigation"]
    lines.append(investigation["answer"] if investigation else "尚无可关联到本基线的调查结论。")
    for stage in details.get("stages", []):
        if stage["status"] == "unverified_hypothesis":
            lines.append(f"待验证猜测 · {stage['statement']} · {stage['evidence_ref']}")
    if investigation:
        lines.extend(f"- {s['path']}:{s['line_window']['start_line']}" for s in investigation["evidence"])
    for group in details["groups"]:
        lines.extend(["", f"## {group['label']}（增删行 {group['changed_lines']}）", ""])
        for row in group["examples"]:
            side = "改前" if row["side"] == "before" else "改后"
            lines.append(f"- {side} {row['path']}:{row['line']} · {row['text']}")
    lines.extend(["", "## 影响范围与未验证项", "", *[f"- 修改文件 {p}" for p in details["changed_paths"]]])
    for row in details["possible_references"]:
        lines.append(f"- 可能相关的基线源码位置 {row['path']}:{row['line']}")
    lines.extend(f"- {note}" for note in details["unverified"])
    for slot, item in summary["observations"].items():
        label = {
            "before": "本次改前",
            "after": "最终补丁",
            "prior_investigation": "同一会话先前调查",
            "parent_repair_before": "同一会话中父修复任务的改前报告",
            "acceptance_public_reproduction": "验收方在当前最终候选上复现",
        }[slot]
        if slot == "parent_repair_before" and item.get("run_id"):
            label += " · " + item["run_id"]
        lines.extend(["", f"## {label}", "", item.get("result") or item.get("status", "未确认")])
        lines.extend(f"- [{Path(f['member']).name}]({quote(f['member'])})" for f in item["files"])
    if build_files:
        lines.extend(["", "## 候选构建产物", ""])
        for artifact in summary["build_artifacts"]:
            lines.append(
                f"- [{artifact['path']}]({quote(artifact['member'])}) · SHA-256 `{artifact['sha256']}`"
            )
    lines.extend(["", "[完整补丁](candidate.diff) · [源码版本、检查和文件哈希](review.json)", ""])
    members["README.md"] = "\n".join(lines).encode("utf-8")
    # 为什么要有它：先完整构建并校验交接包，再原子发布到新的文件名；本机既有交付件不可被覆盖。
    fd, temporary = tempfile.mkstemp(dir=output.parent, suffix=".zip.tmp")
    os.close(fd)
    try:
        with ZipFile(temporary, "w") as archive:
            for name, data in sorted(members.items()):
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
            for name, (source, sha) in sorted(build_files.items()):
                _no_links(source)
                info = ZipInfo(name)
                info.compress_type = ZIP_DEFLATED
                with archive.open(info, "w", force_zip64=True) as member:
                    if _file_digest(source, member) != sha:
                        raise ValueError("Build artifact bytes changed")
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive verification failed")
        with open(temporary, "r+b") as stream:
            os.fsync(stream.fileno())
        digest = _file_digest(Path(temporary))
        replayed = False
        try:
            os.link(temporary, output)
        except FileExistsError:
            _no_links(output)
            if not output.is_file() or _file_digest(output) != digest:
                raise ValueError("Existing ZIP differs from this verified review") from None
            replayed = True
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"path": str(output), "sha256": digest, "replayed": replayed, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-build-artifacts",
        action="store_true",
        help="Include the verified outputs of the selected candidate build",
    )
    for key in ("execution-config", "workspace", "run-id", "output"):
        parser.add_argument("--" + key, required=True)
    for key in ("conversation-id", "route-id", "registration-path", "registration-sha256", "candidate-ref"):
        parser.add_argument("--" + key)
    print(json.dumps(package_review(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
