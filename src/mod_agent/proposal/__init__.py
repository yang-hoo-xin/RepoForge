"""Patch proposal and review gate primitives."""

from .._exports import lazy_exports as _lazy_exports

__all__, __getattr__, __dir__ = _lazy_exports(globals(), {
    "CRITIC_DIMENSIONS": "critic",
    "CRITIC_POLICY_VERSION": "critic",
    "CRITIC_PASS_THRESHOLD": "critic",
    "CriticAssessment": "critic",
    "CriticFinding": "critic",
    "PatchProposal": "models",
    "PatchProposalBuilder": "builder",
    "ProposalCritic": "critic",
    "ProposalReview": "models",
    "ProposalReviewer": "reviewer",
    "RuleBasedProposalCritic": "critic",
    "ReviewFinding": "models",
    "GeneratedPatch": "code_generator",
    "LLMExactPatchGenerator": "code_generator",
    "PATCH_RESPONSE_CONTRACT_ID": "code_generator",
    "PATCH_RESPONSE_CONTRACT_VERSION": "code_generator",
    "PatchGenerationError": "code_generator",
    "PATCH_SOURCE_INSPECTION_TOOL_NAME": "patch_agent_loop",
    "PatchAgentLoopError": "patch_agent_loop",
    "PatchAgentLoopPolicy": "patch_agent_loop",
    "PatchAgentLoopResult": "patch_agent_loop",
    "PatchSourceObservation": "patch_agent_loop",
    "PlanBoundSourceInspector": "patch_agent_loop",
    "PreparedNativePatchContract": "code_generator",
    "run_patch_agent_loop": "patch_agent_loop",
})
