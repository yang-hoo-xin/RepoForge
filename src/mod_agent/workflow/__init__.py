"""Workflow primitives for RepoForge."""

from .._exports import lazy_exports as _lazy_exports


# 为什么要有它：计划、状态和 CLI 帮助不需要加载检查点、LangGraph 执行器和所有节点。
__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    "ArtifactRefMap": "state",
    "CheckpointPolicy": "checkpointing",
    "ExecutionPath": "state",
    "InterruptRequest": "interrupts",
    "ModAgentState": "state",
    "NODE_ARTIFACT_MAP": "nodes",
    "NODE_STAGE_MAP": "nodes",
    "RiskLevel": "state",
    "ResumeDecision": "interrupts",
    "ResumePayload": "interrupts",
    "ResumeReport": "checkpointing",
    "ResumeValidator": "interrupts",
    "StageName": "state",
    "StateOwnershipPolicy": "state",
    "StubNodeResult": "nodes",
    "StubNodeRunner": "nodes",
    "TraceEvent": "nodes",
    "VERIFICATION_ONLY_INPUT_EXECUTION_MODE": "verification_only",
    "VerificationOnlyContinuationInput": "verification_only",
    "VerificationOnlyRuntimeTerminalInput": "verification_only",
    "WorkflowCheckpoint": "checkpointing",
    "WorkflowCheckpointStore": "checkpointing",
    "create_initial_state": "state",
    "resumed_state_from_decision": "checkpointing",
    "preflight_verification_only_continuation": "verification_only",
})
__all__.insert(__all__.index("create_initial_state"), "build_graph")


def build_graph(*args, **kwargs):
    """Build the workflow graph without importing graph during package init."""

    from .graph import build_graph as _build_graph

    return _build_graph(*args, **kwargs)
