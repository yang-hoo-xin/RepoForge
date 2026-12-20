"""Versioned guidance for explanations grounded in source and public runtime observations."""

SOURCE_CAUSE_V1 = "source_cause_v1"
OBSERVE_AND_TRACE_V2 = "observe_and_trace_v2"

SOURCE_CAUSE_GUIDANCE = (
    "For a why question, search a stable phrase from the reported diagnostic or a relevant symbol. "
    "Trace the source decision that selects, skips, or changes the behavior. Read its callers, conditions, or "
    "configuration if needed. A declaration or formatter alone does not establish that it ran. "
    "Registered report formats are observation targets. For a completed reproduction, state the reports actually "
    "produced together in that run and any registered targets that did not appear. "
    "Separate observed results, the cause supported by the cited source, and anything still unconfirmed. "
    "If the causal decision is not supported by the source you read, describe the evidence gap."
)

SOURCE_CAUSE_SUBMISSION = (" Separate observed results, source-supported causes, and unconfirmed details. "
    "Cite the source that decides the behavior.")

# 为什么要有它：新任务可采用先观察再追踪的调查顺序；已保存的模型请求仍使用它们自己的提示文本。
GUIDANCE_BY_VERSION = {
    SOURCE_CAUSE_V1: SOURCE_CAUSE_GUIDANCE,
    OBSERVE_AND_TRACE_V2: (
        "When the question concerns an actual failure or output, first try the registered public reproduction "
        "if it covers the reported behavior and is runnable. Honor requests for source-only investigation. "
        "Record what happened, including missing or unexpected outputs. Next search for a stable fragment of the diagnostic "
        "or a relevant symbol. Read the decision and follow its values to the point that determines the result. "
        "Explain which inputs led to which outcome and cite the lines that establish each step. State an author's "
        "design motive only when a source actually documents it. If the reproduction or cause is unavailable, "
        "give the supported part and say what remains unknown."
    ),
}
