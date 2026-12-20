"""Public import contracts that also exercise lazy exports in CI."""

from importlib import import_module

import pytest

# 为什么要有它：仅遍历当前 __all__ 无法发现误删的入口。只固定既有公开名称，允许新增和内部迁移。
_PREVIOUS_EXPORTS = {
    "domain": """
        DomainAdapter DomainAdapterRegistry DomainPathDecision DomainProfile DomainReviewPolicy
        DomainRoute EvidenceQuery GTFOAdapter GTFO_DOMAIN_NAME RuntimeProfile
        UnsupportedDomainAdapter VerificationPlan build_gtfo_profile
    """,
    "evaluation": """
        EVALUATOR_SCHEMA_VERSION METRIC_SCHEMA_VERSION REQUIRED_RETRIEVAL_METRICS
        AgentDecisionObservation AgentQualityCase AgentQualityEvaluator AgentQualityReport
        ARM_A_OBSERVATION_SCHEMA_VERSION ARM_A_PROVIDER_ID ARM_A_PROVIDER_VERSION ArmARunResult
        ArmATestHarness CanonicalCorpusSnapshot CaseObservation CollectedRunManifest
        OfficialArmAExecutionAttestation OfficialArmARunner RetrievalObservation
        RankedRetrievalResult RetrievalRegressionRunner RgLiveReadProvider RunBindingSnapshot
        RunManifestCollector QualityGatePolicy RunManifest VersionedAgentQualityCases
        VersionedObservations build_transition_eval_gate_report
        HIDDEN_GOLDEN_CALIBRATION_EVAL_VERSION HiddenGoldenCalibrationError
        evaluate_committed_hidden_golden compare_reports load_agent_quality_cases load_observations
        evaluate_quality_policy
    """,
    "evidence": """
        AGENT_DISCOVERY_ACTUAL_SCHEMA_VERSION AGENT_DISCOVERY_PROMPT_CONTRACT_VERSION
        DenseRetrievalHit DenseRetrievalProvider DenseRetrievalReport DeterministicEvidenceRetriever
        RgLiveEvidenceProvider REQUEST_RELATION_CONTRACT_VERSION request_relation_identity
        REQUIREMENT_COVERAGE_SCHEMA_VERSION RequirementCoverageView
        RequirementCoverageEvidenceProvider StructuredModelRequirementCoverageProvider
        build_requirement_coverage_pack make_requirement_coverage_evidence_provider
        default_feature_requirement_projection materialize_requirement_coverage_projection
        requirement_input_obligation_model_view validated_requirement_coverage_view
        validate_requirement_coverage_evidence_pack requirement_findings_response_schema
        requirement_projection_response_schema DisabledDenseRetrievalProvider EvidenceItem
        EvidencePack EvidenceDiscoveryRequest EvidenceDiscoveryDisclosure
        EvidenceDiscoveryLocalExecution EvidenceDiscoveryAgentModel EvidenceDiscoveryResult
        EvidenceDiscoverySource EvidenceDiscoverySpecialist
        evidence_discovery_source_from_definition IntelligentEvidencePackFactory
        ChatEvidenceDiscoveryModel EVIDENCE_DISCOVERY_DISCLOSURE_DATA_CLASSES MetadataSearchRunner
        GTFOR8EvidenceProvider CommittedCalibrationActual HiddenGoldenActualInput
        HiddenGoldenCalibrationError calibration_summary
        commit_better_hit_feedback_calibration_actual commit_manifest_bound_calibration_actual
        commit_wall_crawler_calibration_actual load_hidden_golden_actual_input
        run_better_hit_feedback_calibration run_wall_crawler_calibration
        LocalAssemblyEvidenceToolExecutor R8EvidenceError BoundILInspectionRunner
        R8ILInspectionError R8ILInspectionRunner EvidenceReadiness EvidenceReadinessClassifier
        HOOK_DISCOVERY_REQUEST_TYPE HOOK_DISCOVERY_SCHEMA_VERSION HookDiscoverySemanticsError
        build_hook_discovery_semantics build_agent_discovery_semantics
        validate_hook_discovery_semantics EvidenceRequest ToolObservation
        validate_agent_discovery_actual FakeDenseRetrievalProvider VectorStoreDenseRetrievalProvider
        create_vector_store_dense_provider
    """,
    "knowledge": """
        BM25Hit BM25IndexResult BM25Indexer CollectionResolution CollectionResolutionError
        CollectionResolver CHUNK_IDENTITY_FIELDS DOCUMENT_IDENTITY_FIELDS EVIDENCE_IDENTITY_FIELDS
        IDENTITY_FIELD_MAPPING IDENTITY_SCHEMA_VERSION IncrementalIndexer Chunk ChunkRecord
        DiscoveredSourceFile Document IndexVersion IndexedFile IndexingReport KnowledgeChunkRecord
        KnowledgeDatabase KnowledgeDocumentRecord KnowledgeSourceSnapshot SourceDefinition
        SourceDiscovery SourceRecord SourceSpan SourceRegistry SymbolIndexEntry SymbolIndexResult
        SymbolIndexer SymbolRecord chunk_from_document chunk_record_from_chunk
        chunk_record_from_knowledge_chunk evidence_identity_from_metadata normalize_bm25_token
        tokenize_bm25
    """,
    "planning": """
        FeatureSpec FeatureSpecBuilder ImplementationPlan ImplementationPlanner ModPlanningBrief
        ModPlanningBriefBuilder RequestPlan RequestPlanner Uncertainty
    """,
    "proposal": """
        CRITIC_DIMENSIONS CRITIC_POLICY_VERSION CRITIC_PASS_THRESHOLD CriticAssessment CriticFinding
        PatchProposal PatchProposalBuilder ProposalCritic ProposalReview ProposalReviewer
        RuleBasedProposalCritic ReviewFinding GeneratedPatch LLMExactPatchGenerator
        PATCH_RESPONSE_CONTRACT_ID PATCH_RESPONSE_CONTRACT_VERSION PatchGenerationError
        PATCH_SOURCE_INSPECTION_TOOL_NAME PatchAgentLoopError PatchAgentLoopPolicy
        PatchAgentLoopResult PatchSourceObservation PlanBoundSourceInspector
        PreparedNativePatchContract run_patch_agent_loop
    """,
    "workflow": """
        ArtifactRefMap CheckpointPolicy ExecutionPath InterruptRequest ModAgentState
        NODE_ARTIFACT_MAP NODE_STAGE_MAP RiskLevel ResumeDecision ResumePayload ResumeReport
        ResumeValidator StageName StateOwnershipPolicy StubNodeResult StubNodeRunner TraceEvent
        VERIFICATION_ONLY_INPUT_EXECUTION_MODE VerificationOnlyContinuationInput
        VerificationOnlyRuntimeTerminalInput WorkflowCheckpoint WorkflowCheckpointStore build_graph
        create_initial_state resumed_state_from_decision preflight_verification_only_continuation
    """,
}


@pytest.mark.parametrize("package", _PREVIOUS_EXPORTS)
def test_public_exports_are_discoverable_and_importable(package: str) -> None:
    module = import_module(f"src.mod_agent.{package}")
    previous = set(_PREVIOUS_EXPORTS[package].split())
    declared = set(module.__all__)
    assert previous <= declared, f"{module.__name__} dropped exports: {sorted(previous - declared)}"
    assert declared <= set(dir(module))
    for name in module.__all__:
        value = getattr(module, name)
        if name in previous and getattr(value, "__module__", "").startswith("src."):
            assert value.__name__ == name, f"{module.__name__}.{name} resolved to {value!r}"
