"""RepoForge command line parsing and lightweight, read-only entry points."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .planning import ModPlanningBriefBuilder, RequestPlanner


def __dir__():
    """Include the pre-split API when an interactive caller requests the whole namespace."""
    from . import _cli_execution

    return sorted(set(globals()) | (set(vars(_cli_execution)) - {"cli", "run"}))


def __getattr__(name):
    """Keep legacy command imports and caller overrides available on the public CLI."""
    if name == "__all__":
        return [key for key in __dir__() if not key.startswith("_")]
    if name.startswith("__") or name in {"cli", "run"}:
        raise AttributeError(name)
    from . import _cli_execution

    try:
        value = getattr(_cli_execution, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    globals()[name] = value
    return value


@dataclass(frozen=True)
class PlanRequestResult:
    """Structured no-write planning result returned by plan-request."""

    status: str
    command: str
    request: str
    execution_mode: str
    writes_performed: bool
    stopped_before: str
    request_planning_report: dict[str, object]
    mod_planning_brief: dict[str, object]


def _task_agent_edit_paths(value):
    if value is None:
        return ()
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not parsed or any(type(item) is not str for item in parsed):
        raise ValueError("RUN_REQUEST_TASK_AGENT_EDIT_SCOPE_INVALID")
    return tuple(parsed)


def _add_execution_trace_arguments(parser):
    parser.add_argument("--trace-environment", default="local",
        help="Deployment label for measured execution observations; default local.")
    parser.add_argument("--langfuse-metadata", action="store_true",
        help="Explicitly export allowlisted execution metadata to the configured Langfuse project; no source, prompts or raw replies.")


def _strict_cli_bool(value: str) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("value must be exactly true or false")


def plan_request(
    description: str,
    *,
    target_game: str | None = None,
    target_mod: str | None = None,
) -> PlanRequestResult:
    """Run request planning and stop before feature specification."""

    request_plan = RequestPlanner().plan(description, target_mod=target_mod)
    planning_brief = ModPlanningBriefBuilder().build_planning_only(
        request_plan,
        target_game=target_game,
    )
    return PlanRequestResult(
        status=planning_brief.decision,
        command="plan-request",
        request=description,
        execution_mode="planning_only",
        writes_performed=False,
        stopped_before="feature_spec",
        request_planning_report=request_plan.to_artifact_payload(),
        mod_planning_brief=planning_brief.to_artifact_payload(),
    )


# 为什么要有它：解析和转交共用各操作的参数清单，新增参数不能意外传到别的审批路径。
_STAGGER_RUN = ("--artifact-store-root", "--feature-id", "--run-id")
_STAGGER_EVIDENCE = (
    *_STAGGER_RUN, "--feature-spec-path", "--feature-spec-hash",
    "--runtime-evidence-path", "--runtime-evidence-hash",
)
_STAGGER_TARGET = (
    "--source-root", "--canonical-target-path", "--target-symbol",
    "--target-start-line", "--target-end-line",
)
_STAGGER_EDIT = (
    *_STAGGER_EVIDENCE, "--implementation-plan-path", "--implementation-plan-hash",
    "--patch-proposal-path", "--patch-proposal-hash", *_STAGGER_TARGET, "--proposed-operation",
)
_STAGGER_REAUTHORIZATION = (
    *_STAGGER_EVIDENCE,
    "--predecessor-implementation-plan-path", "--predecessor-implementation-plan-hash",
    "--patch-proposal-path", "--patch-proposal-hash",
    "--current-implementation-plan-path", "--current-implementation-plan-hash",
    "--existing-binding-resolution-path", "--existing-binding-resolution-hash", *_STAGGER_TARGET,
)
_STAGGER_OBSERVATION = (
    *_STAGGER_EVIDENCE, "--current-implementation-plan-path", "--current-implementation-plan-hash",
    "--patch-proposal-path", "--patch-proposal-hash",
    "--existing-binding-resolution-path", "--existing-binding-resolution-hash",
    "--existing-edit-authority-approval-path", "--existing-edit-authority-approval-hash",
    "--evidence-pack-path", "--evidence-pack-hash", "--source-root", "--build-dependency-root",
    "--unity-core-module-hash", "--modules-asm-hash", "--il2cpp-interop-runtime-hash",
)
_STAGGER_DIAGNOSTIC = (
    *_STAGGER_RUN, "--edit-authority-approval-path", "--edit-authority-approval-hash",
    "--evidence-pack-path", "--evidence-pack-hash",
    "--implementation-plan-path", "--implementation-plan-hash", "--source-root",
)
_STAGGER_REVIEW = (
    "--artifact-store-root", "--feature-id", "--request-path",
    "--request-artifact-hash", "--authority-request-hash",
)


def _add_stagger_arguments(parser: argparse.ArgumentParser, flags: tuple[str, ...]) -> None:
    for flag in flags:
        if flag in ("--target-start-line", "--target-end-line"):
            parser.add_argument(flag, required=True, type=int)
        else:
            parser.add_argument(flag, required=True)


def build_parser(
    *,
    _prepare_continuation: bool = False,
) -> argparse.ArgumentParser:
    """Build the command line parser."""

    parser = argparse.ArgumentParser(
        prog="repoforge-agent",
        description="RepoForge Agent CLI for evidence-grounded work in existing repositories",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    from . import swebench_lite
    swebench_lite.add_arguments(subparsers.add_parser(
        "swebench-lite", help="Prepare Python snapshots and export SWE-bench Lite predictions."
    ))
    retained_handoff = subparsers.add_parser("resume-retained-task-agent-handoff",
        help="Recover an already checked native candidate to exact approval without models, Build or Apply.")
    retained_handoff.add_argument("--execution-config", required=True)
    retained_handoff.add_argument("--run-root", required=True)
    retained_handoff.add_argument("--run-id", required=True)
    retained_handoff.add_argument("--execution-path", required=True)
    retained_handoff.add_argument("--execution-sha256", required=True)
    retained_handoff.add_argument("--attempt-id", required=True)

    plan_parser = subparsers.add_parser(
        "plan-request",
        help="Create a no-write request plan and planning brief.",
    )
    plan_parser.add_argument("description", help="Natural-language request description.")
    plan_parser.add_argument("--target-game")
    plan_parser.add_argument("--target-mod")

    prepare_entry_parser = subparsers.add_parser(
        "prepare-sealed-entry-preflight",
        help=(
            "Derive the next identities and atomically seal one five-file "
            "preflight-only Entry packet."
        ),
    )
    explicit_required = not _prepare_continuation
    prepare_entry_parser.add_argument("--packet-root", required=True)
    prepare_entry_parser.add_argument(
        "--run-family-continuation-profile",
        help=(
            "Use one typed finite-anchor profile; when present, all explicit "
            "identity, lineage, platform, source, model, and configuration "
            "arguments are forbidden."
        ),
    )
    prepare_entry_parser.add_argument("--packet-date", required=explicit_required)
    prepare_entry_parser.add_argument("--task-id", required=explicit_required)
    prepare_entry_parser.add_argument("--request-text", required=explicit_required)
    prepare_entry_parser.add_argument("--identity-series", required=explicit_required)
    prepare_entry_parser.add_argument(
        "--identity-sequence",
        required=explicit_required,
        type=int,
    )
    prepare_entry_parser.add_argument("--configuration-id", required=explicit_required)
    prepare_entry_parser.add_argument("--route", required=explicit_required)
    prepare_entry_parser.add_argument(
        "--main-ollama-timeout-seconds",
        required=explicit_required,
        type=float,
    )
    prepare_entry_parser.add_argument("--timeout-owner", required=explicit_required)
    prepare_entry_parser.add_argument(
        "--repair-ollama-timeout-seconds",
        type=float,
    )
    prepare_entry_parser.add_argument(
        "--repair-timeout-selection",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--projection-contract-checkpoint",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--model-projection-field",
        action="append",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--model-relations-authorized",
        required=explicit_required,
        type=_strict_cli_bool,
    )
    prepare_entry_parser.add_argument(
        "--deterministic-relation-completion",
        required=explicit_required,
        type=_strict_cli_bool,
    )
    prepare_entry_parser.add_argument(
        "--deterministic-relation-rule",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--deterministic-post-change-only-unaccounted",
        required=explicit_required,
        type=_strict_cli_bool,
    )
    prepare_entry_parser.add_argument(
        "--deterministic-post-change-required-before-patch-policy",
        required=explicit_required,
        type=_strict_cli_bool,
    )
    prepare_entry_parser.add_argument(
        "--deterministic-post-change-allowed-disposition",
        action="append",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--deterministic-post-change-all-other-omissions",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--initial-projection-attempts",
        required=explicit_required,
        type=int,
    )
    prepare_entry_parser.add_argument(
        "--maximum-correction-attempts-after-initial",
        required=explicit_required,
        type=int,
    )
    prepare_entry_parser.add_argument(
        "--provider-fallback",
        required=explicit_required,
        type=_strict_cli_bool,
    )
    prepare_entry_parser.add_argument(
        "--automatic-retry",
        required=explicit_required,
        type=_strict_cli_bool,
    )
    prepare_entry_parser.add_argument(
        "--external-disclosure",
        required=explicit_required,
        type=_strict_cli_bool,
    )
    prepare_entry_parser.add_argument("--platform-root", required=explicit_required)
    prepare_entry_parser.add_argument(
        "--allowed-dirty-path",
        action="append",
        default=[],
    )
    prepare_entry_parser.add_argument("--source-root", required=explicit_required)
    prepare_entry_parser.add_argument("--target-project", required=explicit_required)
    prepare_entry_parser.add_argument("--project-file", required=explicit_required)
    prepare_entry_parser.add_argument(
        "--primary-source",
        action="append",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument("--git-executable", required=explicit_required)
    prepare_entry_parser.add_argument("--ollama-base-url", required=explicit_required)
    prepare_entry_parser.add_argument("--ollama-model", required=explicit_required)
    prepare_entry_parser.add_argument(
        "--ollama-context-window",
        required=explicit_required,
        type=int,
    )
    prepare_entry_parser.add_argument(
        "--ollama-output-budget",
        required=explicit_required,
        type=int,
    )
    prepare_entry_parser.add_argument(
        "--preflight-lineage-packet",
        action="append",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--predecessor-receipt",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--predecessor-receipt-manifest",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--actual-lineage-packet",
        action="append",
        required=explicit_required,
    )
    prepare_entry_parser.add_argument(
        "--rejected-preflight-identity-reservation",
        action="append",
        nargs=3,
        default=[],
        metavar=("PACKET", "RECEIPT", "RECEIPT_MANIFEST"),
    )

    prepare_actual_parser = subparsers.add_parser(
        "prepare-sealed-actual",
        help="Compile a ready Entry receipt into a sealed, preparation-only Actual spec.",
    )
    prepare_actual_parser.add_argument("--accepted-preflight-packet", required=True)
    prepare_actual_parser.add_argument(
        "--accepted-preflight-packet-sha256", required=True
    )
    prepare_actual_parser.add_argument(
        "--accepted-preflight-manifest-sha256", required=True
    )
    prepare_actual_parser.add_argument(
        "--accepted-payload-manifest-sha256", required=True
    )
    prepare_actual_parser.add_argument("--accepted-receipt", required=True)
    prepare_actual_parser.add_argument("--accepted-receipt-sha256", required=True)
    prepare_actual_parser.add_argument("--accepted-receipt-manifest", required=True)
    prepare_actual_parser.add_argument(
        "--accepted-receipt-manifest-sha256", required=True
    )
    prepare_actual_parser.add_argument("--workspace-root", required=True)
    prepare_actual_parser.add_argument("--settings", required=True)
    prepare_actual_parser.add_argument(
        "--completion-classification",
        action="append",
        nargs=2,
        default=[],
        metavar=("NAME", "TRUE_OR_FALSE"),
    )
    prepare_actual_parser.add_argument(
        "--objective-verification-argument", action="append", default=[]
    )
    prepare_actual_parser.add_argument("--game-folder-build-binding-file")
    prepare_actual_parser.add_argument(
        "--compiled-artifact-inspection-profile-file"
    )

    execute_actual_parser = subparsers.add_parser(
        "execute-sealed-actual",
        help="Execute one sealed Actual spec after separate explicit authorization.",
    )
    execute_actual_parser.add_argument("--packet-root", required=True)
    execute_actual_parser.add_argument("--expected-packet-sha256", required=True)
    execute_actual_parser.add_argument("--expected-seal-sha256", required=True)
    execute_actual_parser.add_argument(
        "--authorize-actual-execution", action="store_true"
    )

    evidence_parser = subparsers.add_parser(
        "evidence-request",
        help="Read the approved GTFO R8 snapshot and stop before implementation planning.",
    )
    evidence_parser.add_argument("description", help="Natural-language Mod request.")
    evidence_parser.add_argument("--evidence-root", required=True)
    evidence_parser.add_argument("--artifact-root", default="artifacts/evidence_only")
    evidence_parser.add_argument("--target-mod", default="WallCrawler")
    evidence_parser.add_argument("--assembly-path")
    evidence_parser.add_argument("--current-interop-path")
    evidence_parser.add_argument("--enemy-animation-fix-path")
    evidence_parser.add_argument("--stuck-enemy-fix-path")

    fresh_coverage_parser = subparsers.add_parser(
        "fresh-coverage",
        help=(
            "Run requirement projection, current-source rg retrieval, findings, "
            "and deterministic coverage resolution, then stop."
        ),
    )
    fresh_coverage_parser.add_argument("--feature-spec", required=True)
    fresh_coverage_parser.add_argument("--workspace-root", required=True)
    fresh_coverage_parser.add_argument("--search-root", required=True)
    fresh_coverage_parser.add_argument("--artifact-root", required=True)
    fresh_coverage_parser.add_argument(
        "--settings", default="config/settings.yaml"
    )
    fresh_coverage_parser.add_argument(
        "--local-ollama",
        action="store_true",
        help=(
            "Explicitly select loopback-only Ollama execution; external model "
            "disclosure is not admitted by fresh-coverage."
        ),
    )
    fresh_coverage_parser.add_argument(
        "--ollama-base-url", default="http://127.0.0.1:11434"
    )
    fresh_coverage_parser.add_argument("--ollama-model")
    fresh_coverage_parser.add_argument(
        "--ollama-context-window", type=int
    )
    fresh_coverage_parser.add_argument(
        "--ollama-output-budget", type=int, default=4096
    )
    fresh_coverage_parser.add_argument(
        "--ollama-timeout-seconds", type=float
    )
    fresh_coverage_parser.add_argument(
        "--api-selection-mode",
        choices=("autonomous", "assisted_explicit"),
        help=(
            "Explicitly select model-driven or operator-selected API symbol "
            "resolution. Requires --api-source-registry and --api-source-id."
        ),
    )
    fresh_coverage_parser.add_argument(
        "--api-source-registry",
        help=(
            "Enable same-run read-only API evidence augmentation from this "
            "existing source registry. Requires --api-source-id."
        ),
    )
    fresh_coverage_parser.add_argument(
        "--api-source-id",
        help=(
            "Exact decompiled_api source_id selected for Fresh augmentation. "
            "Requires --api-source-registry."
        ),
    )
    fresh_coverage_parser.add_argument(
        "--api-symbol",
        action="append",
        default=[],
        help=(
            "One exact API method symbol selected by the operator. Repeat for "
            "assisted_explicit mode; forbidden in autonomous mode."
        ),
    )

    pretransport_parser = subparsers.add_parser("continue-pretransport-patch",
        help="Resume an exact terminal Patch pre-transport failure within its inherited task budget.")
    pretransport_parser.add_argument("--run-root", required=True)
    pretransport_parser.add_argument("--run-id", required=True)
    pretransport_parser.add_argument("--execution-config", required=True)
    pretransport_parser.add_argument("--recovery-config", required=True)
    pretransport_parser.add_argument("--prepare-only", action="store_true")
    planning_continuation_parser = subparsers.add_parser(
        "continue-fresh-planning",
        help=(
            "Consume exact Fresh Artifact revisions through implementation "
            "planning and stop before patch generation."
        ),
    )
    planning_continuation_parser.add_argument("--artifact-root", required=True)
    planning_continuation_parser.add_argument("--workspace-root", required=True)
    planning_continuation_parser.add_argument("--feature-id", required=True)
    planning_continuation_parser.add_argument(
        "--feature-spec-path", required=True
    )

    patch_continuation_parser = subparsers.add_parser(
        "continue-fresh-patch",
        help=(
            "Consume exact Fresh and ImplementationPlan revisions through one "
            "local Patch call, deterministic Review, and no-write Dry-run."
        ),
    )
    patch_continuation_parser.add_argument("--artifact-root", required=True)
    patch_continuation_parser.add_argument("--workspace-root", required=True)
    _add_execution_trace_arguments(patch_continuation_parser)
    patch_continuation_parser.add_argument("--feature-id", required=True)
    patch_continuation_parser.add_argument("--feature-spec-path", required=True)
    patch_continuation_parser.add_argument("--feature-spec-hash", required=True)
    patch_continuation_parser.add_argument("--evidence-pack-path", required=True)
    patch_continuation_parser.add_argument("--evidence-pack-hash", required=True)
    patch_continuation_parser.add_argument(
        "--implementation-plan-path", required=True
    )
    patch_continuation_parser.add_argument(
        "--implementation-plan-hash", required=True
    )
    patch_continuation_parser.add_argument(
        "--ollama-base-url",
        default=None,
    )
    patch_continuation_parser.add_argument("--ollama-model")
    patch_continuation_parser.add_argument(
        "--qualified-model-routing", help="Optional exact local role-profile selection from bound task qualification evidence.",
    )
    patch_continuation_parser.add_argument(
        "--ollama-context-window",
        type=int,
    )
    patch_continuation_parser.add_argument(
        "--ollama-output-budget",
        type=int,
        default=None,
    )
    patch_continuation_parser.add_argument(
        "--ollama-timeout-seconds",
        type=float,
    )
    patch_continuation_parser.add_argument(
        "--patch-agent-loop",
        action="store_true",
        help=(
            "Require a bounded Plan-binding source inspection loop before "
            "the final structured Patch response."
        ),
    )
    patch_continuation_parser.add_argument(
        "--patch-worker-config",
        help=("Explicit local worker JSON configuration. Overrides the legacy loop defaults; "
              "its hash-pinned evaluator factory is trusted local Python code executed by the host, not a model tool."),
    )
    patch_continuation_parser.add_argument(
        "--patch-upstream-config",
        help=("Optional local Evidence/Planning provider configuration for the existing Repair return. "
              "All provider calls share this attempt's model budget; it grants no additional edit or apply authority."),
    )
    patch_repair_selection = patch_continuation_parser.add_mutually_exclusive_group()
    patch_repair_selection.add_argument(
        "--repair-inputs", help="JSON object containing the five existing exact Repair references.",
    )
    patch_repair_selection.add_argument(
        "--repair-from-verification",
        help=("JSON containing source_attempt_ref and verification_result_ref; "
              "the product binds the current failed output and formal ancestry automatically."),
    )
    patch_repair_selection.add_argument(
        "--reassemble-saved-patch",
        help=("Exact source_attempt_ref and logical_budget_ref JSON for no-model "
              "reassembly of a verified saved Patch through Review and Dry-run."),
    )
    patch_continuation_parser.add_argument(
        "--attempt-id", help="Stable attempt ID; requires --patch-worker-config and is mandatory for Repair.",
    )
    planning_continuation_parser.add_argument(
        "--feature-spec-hash", required=True
    )
    planning_continuation_parser.add_argument(
        "--evidence-pack-path", required=True
    )
    planning_continuation_parser.add_argument(
        "--evidence-pack-hash", required=True
    )
    planning_continuation_parser.add_argument(
        "--planning-target-evidence-id",
        action="append",
        default=[],
        help=(
            "Repeat for each human-assisted Planning edit target selected "
            "from the complete change-support evidence pool."
        ),
    )

    intelligent_evidence_parser = subparsers.add_parser(
        "intelligent-evidence-request",
        help="Let the Evidence specialist select read-only assembly tools and stop after evidence.",
    )
    intelligent_evidence_parser.add_argument(
        "description", help="Natural-language evidence request."
    )
    intelligent_evidence_parser.add_argument("--source-registry", required=True)
    intelligent_evidence_parser.add_argument(
        "--artifact-root", default="artifacts/intelligent_evidence_only"
    )
    intelligent_evidence_parser.add_argument("--settings", default="config/settings.yaml")
    intelligent_evidence_parser.add_argument("--target-domain", default="gtfo")
    intelligent_evidence_parser.add_argument("--target-mod", default="WallCrawler")
    intelligent_evidence_parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    intelligent_evidence_parser.add_argument(
        "--base-url-env", default="DASHSCOPE_BASE_URL"
    )
    intelligent_evidence_parser.add_argument(
        "--allow-evidence-disclosure",
        action="store_true",
        help=(
            "Approve this run to send the natural-language request, path-hidden source "
            "views, and metadata/IL tool observations to the configured model."
        ),
    )
    intelligent_evidence_parser.add_argument(
        "--local-ollama",
        action="store_true",
        help=(
            "Use Ollama through a literal loopback endpoint; no external model "
            "disclosure is authorized."
        ),
    )
    intelligent_evidence_parser.add_argument(
        "--ollama-base-url", default="http://127.0.0.1:11434"
    )
    intelligent_evidence_parser.add_argument(
        "--ollama-model", default="qwen3:4b-instruct"
    )
    intelligent_evidence_parser.add_argument(
        "--ollama-max-output-tokens", type=int, default=4096
    )
    intelligent_evidence_parser.add_argument(
        "--ollama-context-window", type=int
    )
    intelligent_evidence_parser.add_argument(
        "--ollama-request-timeout-seconds", type=float, default=180.0
    )

    apply_parser = subparsers.add_parser(
        "apply-patch",
        help="Apply a reviewed exact diff in isolation, or explicitly continue its checkpoint through Build.",
    )
    apply_parser.add_argument("--confirm", action="store_true", help="Request confirmed apply.")
    for name in ("artifact-store-root", "workspace-root", "feature-id", "run-id", "isolated-root"):
        apply_parser.add_argument("--" + name)
    apply_mode = apply_parser.add_mutually_exclusive_group()
    apply_mode.add_argument("--human-decision-stdin", action="store_true",
        help="Consume the displayed binding and existing human semantic decision from JSON stdin.")
    apply_mode.add_argument("--continue-build", action="store_true",
        help="Consume the existing Apply checkpoint and ResumePayload for a separately authorized Build; does not repeat Apply.")
    apply_mode.add_argument("--resume-approval", action="store_true",
        help="Resume a deferred product diff in its existing isolated workspace using the original checkpoint and exact human decision.")
    apply_parser.add_argument("--checkpoint-path")
    apply_parser.add_argument("--checkpoint-hash")
    apply_parser.add_argument("--resume-payload", help="JSON file containing the existing exact ResumePayload fields.")
    apply_parser.add_argument("--build-profile", help="JSON file containing the existing BuildProfile fields; its working_directory must be this Apply's isolated workspace.")
    apply_parser.add_argument("--human-semantic-decision", help="JSON file containing the existing exact human_semantic_decision_v1 decision.")
    apply_parser.add_argument("--v2-delivery-checkpoint", help="Exact v2 delivery checkpoint, or Apply receipt for the build action.")
    apply_parser.add_argument("--v2-delivery-action", choices=("prepare", "apply", "build", "request-changes"), default="prepare")
    apply_parser.add_argument("--v2-review-feedback", help="JSON containing reviewer, reason and displayed candidate_ref for request-changes.")
    apply_parser.add_argument("--v2-displayed-binding", help="JSON file containing the exact v2 displayed_binding returned by prepare.")
    apply_parser.add_argument("--task-delegation-ref", help="Existing host-authorized v2 task delegation reference; never a model approval.")
    apply_parser.add_argument("--operation-id", help="Stable v2 delivery operation identity for retries and reconciliation.")
    apply_parser.add_argument("--allow-build", action="store_true",
        help="Explicitly authorize this Build continuation only; Runtime needs its own existing authorization.")
    _add_execution_trace_arguments(apply_parser)

    repository_qualification = subparsers.add_parser("qualify-repository-evaluator",
        help="Validate retained independent SDK-project control reports; does not execute code or models.")
    repository_qualification.add_argument("--input-record", required=True)
    repository_qualification.add_argument("--output-root", required=True)
    repository_verdict = subparsers.add_parser("evaluate-repository-strategy",
        help="Verify a retained independent repository report against native candidate evidence.")
    repository_verdict.add_argument("--evaluator-record", required=True)
    repository_verdict.add_argument("--execution-record", required=True)
    repository_verdict.add_argument("--evidence-record", required=True)
    repository_verdict.add_argument("--output", required=True)

    strategy_export_parser = subparsers.add_parser("export-strategy-execution",
        help="Export retained native Task Agent evidence for strategy evaluation without running a model.")
    strategy_export_parser.add_argument("--execution-record", required=True, help="Original native execution.json.")
    strategy_export_parser.add_argument("--call-id", required=True, help="Actual completed decision/tool call to examine.")
    strategy_export_parser.add_argument("--output-root", required=True)
    strategy_export_parser.add_argument("--artifact-store-root")
    strategy_export_parser.add_argument("--protocol-record", help="Legacy diagnostic protocol; cannot establish pre-run freezing.")
    strategy_export_parser.add_argument("--task-id", help="Legacy diagnostic label; pre-bound trials derive this from native evidence.")
    strategy_export_parser.add_argument("--arm", choices=("B", "B+"))
    strategy_export_parser.add_argument("--attempt", type=int)
    strategy_export_parser.add_argument("--learning-receipt", help="Original terminal learning receipt, if retained.")
    strategy_export_parser.add_argument("--delivery-receipt", help="Exact completed v2 delivery receipt reference, if available.")

    run_parser = subparsers.add_parser(
        "run-request",
        help="Run one controlled request against an isolated copy of a real target project.",
    )
    run_parser.add_argument("description", nargs="?", help="Natural-language request; omitted only for an exact v2 resume.")
    run_parser.add_argument("--target-project")
    run_parser.add_argument("--resume-task-agent", help="Exact persisted v2 task checkpoint reference; restores the original task and resources.")
    run_parser.add_argument("--artifact-store-root", help="Original store for --resume-task-agent; never a new task store.")
    run_parser.add_argument("--repository-profile",
        help="Explicit SDK-style C# repository build/test profile; keeps the existing product workflow and disables game scope.")
    run_parser.add_argument("--registered-task-binding",
        help="Exact prepared Windows/.NET task agreement shared by initial v2 execution and recovery.")
    run_parser.add_argument("--game-folder-build-binding", help="JSON with the existing exact read-only GameFolder binding.")
    run_parser.add_argument("--external-patch-profile", help="Explicit existing external Qwen worker profile JSON.")
    run_parser.add_argument("--run-id", help="Explicit identity for one new product invocation.")
    run_parser.add_argument("--request-id", help="Logical request identity; supplied together with --run-id.")
    run_parser.add_argument(
        "--workspace-root",
        default="workspaces/v2_codegen_real_001",
    )
    run_parser.add_argument("--settings", default="config/settings.yaml")
    run_parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    run_parser.add_argument("--base-url-env", default="DASHSCOPE_BASE_URL")
    run_parser.add_argument(
        "--local-ollama",
        action="store_true",
        help=(
            "Use Ollama through a literal loopback endpoint for this run; "
            "no external source disclosure is authorized."
        ),
    )
    run_parser.add_argument(
        "--ollama-base-url", default="http://127.0.0.1:11434"
    )
    run_parser.add_argument("--ollama-model")
    run_parser.add_argument("--ollama-timeout-seconds", type=float)
    run_parser.add_argument(
        "--ollama-max-output-tokens", type=int, default=4096
    )
    run_parser.add_argument("--ollama-context-window", type=int)
    run_parser.add_argument("--source-retrieval", choices=("rg_live", "indexed_source"), default="rg_live",
        help="Select current-source retrieval for initial Evidence and every reassessment; rg_live remains the default.")
    run_parser.add_argument("--reuse-query-observations", action=argparse.BooleanOptionalAction, default=True,
        help="Reuse identical source-bound queries within a batch; disable for a recorded online comparison.")
    run_parser.add_argument("--compress-findings-input", action=argparse.BooleanOptionalAction, default=True,
        help="Use reversible Findings input text references; disable for a recorded online comparison.")
    run_parser.add_argument("--patch-worker-config",
        help="Explicit existing PatchWorkerConfiguration JSON for the shared worker and optional evaluator.")
    run_parser.add_argument("--defer-approval", action="store_true",
        help="Persist the completed exact Dry-run and pause before asking for or performing Apply; resume through apply-patch --resume-approval.")
    run_parser.add_argument("--task-model-call-limit", type=int,
        help="Positive total model-call limit shared across this product task.")
    run_parser.add_argument("--model-call-budget-policy", choices=("task_total_only", "stage_and_total", "meter_only"),
        default="task_total_only", help="meter_only counts resources without quotas; other policies reproduce bounded runs.")
    run_parser.add_argument("--technical-executor", choices=("workflow", "task_agent"), default="workflow",
        help="Explicit experimental technical executor; workflow remains the default.")
    run_parser.add_argument("--constraint-policy", choices=("source_priority_v1",),
        help="Separate model-derived preservation hints from user and platform constraints.")
    run_parser.add_argument("--task-agent-edit-paths",
        help="JSON list of operator-authorized project-relative existing files; required only for task_agent.")
    run_parser.add_argument("--task-agent-candidate-mode", choices=("baseline", "current"), default="baseline",
        help="Experimental task_agent revision base; baseline preserves the existing candidate protocol.")
    run_parser.add_argument("--task-agent-protocol", choices=("v1", "v2"), default="v1",
        help="Explicit task-agent protocol; v2 separates authority, technical plans and file bindings.")
    run_parser.add_argument("--delivery-goal", choices=("explain", "repair"),
        help="Host-selected delivery goal for the repository Task Agent.")
    run_parser.add_argument("--task-agent-experience-config", help="Hash-bound host strategy snapshot and terminal learning configuration for v2.")
    run_parser.add_argument("--task-agent-semantic-state", choices=("enabled", "disabled"), default="enabled",
        help="Maintain model-authored evidence and hypotheses alongside normal v2 actions; disabled retains the legacy decision view.")
    run_parser.add_argument("--task-agent-repeated-return-guidance-policy",
        choices=("early_repeated_return_guidance_v1",),
        help="Opt in to earlier advisory guidance after the first exact repeated return; suspension thresholds are unchanged.")
    run_parser.add_argument("--stage-model-call-limits",
        help="JSON object with the existing requirement_projection, requirement_findings, planning, initial_patch and repair call limits.")
    run_parser.add_argument("--dependency-api-config", help="Explicit hash-bound metadata/IL inspector configuration for the run-local GameFolder copy.")
    run_parser.add_argument("--knowledge-evidence-config", help="Explicit source/hash/budget-bound read-only MCP document knowledge configuration.")
    run_parser.add_argument("--resume-initial-findings", help="Exact original execution configuration for one same-task Findings continuation.")
    run_parser.add_argument("--findings-stage-allocation", help="Separate reviewed stage-allocation/time configuration; original limits stay unchanged.")
    run_parser.add_argument("--findings-approval-stdin", action="store_true")
    _add_execution_trace_arguments(run_parser)
    run_parser.add_argument(
        "--allow-source-disclosure",
        action="store_true",
        help=(
            "Explicitly allow this run to send retrieved local source excerpts "
            "and binding context to the configured external LLM. OpenAI Task Agent runs also send "
            "their generated patches and public verification feedback."
        ),
    )
    run_parser.add_argument("--confirm-isolated-write", action="store_true")
    run_parser.add_argument("--allow-build", action="store_true")
    run_parser.add_argument(
        "--planning-target-evidence-id",
        action="append",
        default=[],
        help=(
            "Repeat for each precomputed human-assisted Planning edit target "
            "from an already-known current Fresh EvidencePack identity."
        ),
    )
    run_parser.add_argument(
        "--run-gtfo-runtime",
        action="store_true",
        help=(
            "Continue the admitted run after Build through configured GTFO Runtime "
            "Verification, Evaluation, and Terminal Record."
        ),
    )
    run_parser.add_argument(
        "--allow-game-launch",
        action="store_true",
        help=(
            "Authorize this run only to launch GTFO through the configured Runtime "
            "profile; requires --run-gtfo-runtime."
        ),
    )
    run_parser.add_argument(
        "--runtime-plugin-destination",
        help=(
            "Absolute game-directory DLL path for the verified final Build; "
            "requires Runtime and game-directory write approval."
        ),
    )
    run_parser.add_argument(
        "--allow-game-directory-write",
        action="store_true",
        help=(
            "Authorize this run only to deploy the verified final DLL and restore "
            "the destination after Runtime capture."
        ),
    )
    resume_runtime_parser = subparsers.add_parser(
        "resume-runtime",
        help=(
            "Continue a validated successful Build checkpoint through the "
            "existing Runtime, Evaluation, and Terminal graph path."
        ),
    )
    resume_runtime_parser.add_argument("--run-root", required=True)
    resume_runtime_parser.add_argument("--artifact-store-root")
    resume_runtime_parser.add_argument("--feature-id", required=True)
    resume_runtime_parser.add_argument("--checkpoint-path", required=True)
    resume_runtime_parser.add_argument("--checkpoint-hash", required=True)
    resume_runtime_parser.add_argument("--resume-id")
    resume_runtime_parser.add_argument(
        "--recover-accepted-resume",
        action="store_true",
        help=(
            "Reuse the exact accepted ResumeReport for a bounded pre-Runtime "
            "recovery; requires --resume-id and creates no second ResumeReport."
        ),
    )
    resume_runtime_parser.add_argument(
        "--retry-runtime-observation",
        action="store_true",
        help=(
            "Reuse the exact accepted ResumeReport only when the latest "
            "RuntimeEvidence and RepairPlan require a bounded observation retry."
        ),
    )
    resume_runtime_parser.add_argument(
        "--runtime-output-root",
        help=(
            "Absolute empty run-local output directory required for an initial "
            "Stagger repair Runtime and for --retry-runtime-observation."
        ),
    )
    resume_runtime_parser.add_argument("--approved-by", required=True)
    resume_runtime_parser.add_argument("--settings", default="config/settings.yaml")
    resume_runtime_parser.add_argument("--allow-game-launch", action="store_true")
    resume_runtime_parser.add_argument(
        "--runtime-plugin-destination",
        required=True,
    )
    resume_runtime_parser.add_argument(
        "--allow-game-directory-write",
        action="store_true",
    )
    preflight_runtime_parser = subparsers.add_parser(
        "preflight-runtime",
        help=(
            "Read-validate a Build-to-Runtime continuation without writing, "
            "consuming the checkpoint, entering the graph, copying a DLL, or "
            "launching a process."
        ),
    )
    preflight_runtime_parser.add_argument("--run-root", required=True)
    preflight_runtime_parser.add_argument("--artifact-store-root")
    preflight_runtime_parser.add_argument("--feature-id", required=True)
    preflight_runtime_parser.add_argument("--checkpoint-path", required=True)
    preflight_runtime_parser.add_argument("--checkpoint-hash", required=True)
    preflight_runtime_parser.add_argument("--resume-id")
    preflight_runtime_parser.add_argument(
        "--recover-accepted-resume",
        action="store_true",
        help=(
            "Read-validate the exact accepted ResumeReport recovery boundary "
            "without writing or launching."
        ),
    )
    preflight_runtime_parser.add_argument(
        "--retry-runtime-observation",
        action="store_true",
        help=(
            "Read-validate an observation-owned Runtime retry without writing "
            "or launching."
        ),
    )
    preflight_runtime_parser.add_argument(
        "--runtime-output-root",
        help=(
            "Absolute empty run-local output directory required for an initial "
            "Stagger repair Runtime and for --retry-runtime-observation."
        ),
    )
    preflight_runtime_parser.add_argument("--settings")
    preflight_runtime_parser.add_argument("--runtime-plugin-destination")
    stagger_edit_authority_parser = subparsers.add_parser(
        "preflight-stagger-edit-authority",
        help=(
            "Read-validate the current Stagger Runtime failure and emit an "
            "exact no-write Edit Authority proposal."
        ),
    )
    _add_stagger_arguments(stagger_edit_authority_parser, _STAGGER_EDIT)
    request_stagger_edit_authority_parser = subparsers.add_parser(
        "request-stagger-edit-authority",
        help=(
            "Persist one exact technical request without granting Edit "
            "Authority or mutating the Registry."
        ),
    )
    _add_stagger_arguments(request_stagger_edit_authority_parser, _STAGGER_EDIT)
    preflight_existing_binding_parser = subparsers.add_parser(
        "preflight-stagger-existing-binding-reauthorization",
        help=(
            "Read-validate the exact existing Stagger repair binding and "
            "emit a no-write reauthorization request payload."
        ),
    )
    _add_stagger_arguments(preflight_existing_binding_parser, _STAGGER_REAUTHORIZATION)
    request_existing_binding_parser = subparsers.add_parser(
        "request-stagger-existing-binding-reauthorization",
        help=(
            "Persist one no-authority request for the exact existing "
            "Stagger repair binding."
        ),
    )
    _add_stagger_arguments(request_existing_binding_parser, _STAGGER_REAUTHORIZATION)
    preflight_observation_authority_parser = subparsers.add_parser(
        "preflight-stagger-hud-parent-observation-authority",
        help=(
            "Read-validate the complete bounded Stagger HUD parent "
            "diagnostic Plan and emit a no-write authority proposal."
        ),
    )
    _add_stagger_arguments(preflight_observation_authority_parser, _STAGGER_OBSERVATION)
    request_observation_authority_parser = subparsers.add_parser(
        "request-stagger-hud-parent-observation-authority",
        help=(
            "Persist one no-authority Request for the complete bounded "
            "Stagger HUD parent diagnostic Plan."
        ),
    )
    _add_stagger_arguments(request_observation_authority_parser, _STAGGER_OBSERVATION)
    stagger_diagnostic_diff_parser = subparsers.add_parser(
        "preflight-stagger-hud-parent-diagnostic-exact-diff",
        help=(
            "Generate the exact four-change Stagger HUD diagnostic diff "
            "without writing source or Artifacts."
        ),
    )
    _add_stagger_arguments(stagger_diagnostic_diff_parser, _STAGGER_DIAGNOSTIC)
    preflight_stagger_review_parser = subparsers.add_parser(
        "preflight-stagger-edit-authority-review",
        help=(
            "Enter the exact Graph review interrupt without writing a "
            "checkpoint, ResumeReport, Approval, or BindingResolution."
        ),
    )
    _add_stagger_arguments(preflight_stagger_review_parser, _STAGGER_REVIEW)

    resume_stagger_edit_authority_parser = subparsers.add_parser(
        "resume-stagger-edit-authority-review",
        help=(
            "Carry one exact human decision through the existing LangGraph "
            "Edit Authority interrupt/resume gate."
        ),
    )
    _add_stagger_arguments(resume_stagger_edit_authority_parser, _STAGGER_REVIEW)
    resume_stagger_edit_authority_parser.add_argument("--resume-id", required=True)
    resume_stagger_edit_authority_parser.add_argument("--decision", required=True, choices=("approve", "reject"))
    resume_stagger_edit_authority_parser.add_argument("--approved-by", required=True)
    resume_stagger_edit_authority_parser.add_argument("--approved-at", required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local controlled-development CLI."""

    # JSON results and exact diff displays must preserve every source character,
    # including when redirected under a Windows legacy console encoding.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")

    selected_argv = tuple(sys.argv[1:] if argv is None else argv)
    prepare_continuation = (
        "prepare-sealed-entry-preflight" in selected_argv
        and "--run-family-continuation-profile" in selected_argv
    )
    parser = build_parser(_prepare_continuation=prepare_continuation)
    args = parser.parse_args(selected_argv)

    # Scope: opt-in host resource grant, never an authorization to build or edit.
    # 为什么要有它：普通CLI与冻结入口必须遵守同一构建总额，不能绕过父进程批准的资源上限。
    from src.mod_agent.build.execution_budget import BuildBudgetError, install_build_budget_from_environment
    try:
        install_build_budget_from_environment()
    except (BuildBudgetError, OSError, ValueError) as error:
        print(json.dumps({"status": "BLOCKED", "command": args.command,
            "code": str(error) if isinstance(error, BuildBudgetError) else "BUILD_BUDGET_CONFIGURATION_NOT_ADMITTED",
            "process_launched": False, "source_modified": False}, ensure_ascii=False))
        return 2

    if args.command == "swebench-lite":
        from . import swebench_lite
        return swebench_lite.run(args)

    if args.command == "plan-request":
        result = plan_request(
            args.description,
            target_game=args.target_game,
            target_mod=args.target_mod,
        )
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0

    # 为什么要有它：帮助与只读规划无需启动模型、检索与运行时，实际命令仍经过相同的预算检查。
    from . import _cli_execution

    return _cli_execution.run(args, parser, selected_argv)


if __name__ == "__main__":
    raise SystemExit(main())
