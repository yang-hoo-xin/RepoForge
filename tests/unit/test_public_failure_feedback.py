"""Public originals retain diagnostic detail and cannot become arbitrary file reads."""
import json
from copy import deepcopy

import pytest

from src.mod_agent.public_failure_feedback import failed_checks_text, project_failed_checks
from src.mod_agent.task_agent_v2_tools import TaskAgentSessionV2
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_state import state as state  # noqa: F401


def _diagnostic(**changes):
    return {"file": "Library/Arithmetic.cs", "line": 8, "column": 12, "code": "CS0103",
        "severity": "error", "message": "The name 'Missing' does not exist in the current context", **changes}


def _compilation_observation(diagnostics, **extra):
    return {"check_id": "repository_compilation", "expected": "Declared project compiles.",
        "observed": {"status": "failed", "diagnostics": diagnostics, "build_execution": {"exit_code": 1}}, **extra}


@pytest.mark.parametrize("existing_ref", [False, True])
def test_compilation_projection_exact_duplicates_keep_order_counts_and_raw_origin(existing_ref):
    from src.mod_agent.public_failure_feedback import project_compilation_observations

    first, second = _diagnostic(), _diagnostic(code="CS0246", message="Unknown type")
    reordered = dict(reversed(list(first.items())))
    reference = {"path": "verification.json", "sha256": "a" * 64}
    original_ref = {"path": "original-build.json", "sha256": "b" * 64}
    observation = _compilation_observation([first, second, reordered, deepcopy(second), deepcopy(first)])
    if existing_ref:
        observation["raw_report_ref"] = original_ref
    other = {"check_id": "public_test", "observed": {"diagnostics": [first, first]}}
    inputs = [observation, other]
    before = deepcopy(inputs)

    projected = project_compilation_observations(inputs, raw_report_ref=reference)

    assert projected[0]["observed"] == {"status": "failed", "diagnostics": [first, second],
        "build_execution": {"exit_code": 1}, "diagnostic_occurrences": [3, 2], "original_diagnostic_count": 5}
    assert projected[0]["raw_report_ref"] == (original_ref if existing_ref else reference)
    assert projected[0]["expected"] == observation["expected"]
    assert projected[1] == other
    assert inputs == before
    projected[0]["observed"]["diagnostics"][0]["message"] = "changed only in projection"
    projected[0]["raw_report_ref"]["path"] = "changed only in projection"
    projected[1]["observed"]["diagnostics"][0]["line"] = 999
    assert inputs == before
    assert reference == {"path": "verification.json", "sha256": "a" * 64}
    assert original_ref == {"path": "original-build.json", "sha256": "b" * 64}


@pytest.mark.parametrize("difference", [
    {"file": "Library/Other.cs"}, {"line": 9}, {"column": 13}, {"code": "CS0246"},
    {"severity": "warning"}, {"message": "The name 'Missing' does not exist in the current context "},
    {"related": {"line": 8}}, {"message": "the name 'Missing' does not exist in the current context"},
])
def test_compilation_projection_does_not_merge_near_diagnostics(difference):
    from src.mod_agent.public_failure_feedback import project_compilation_observations

    inputs = [_compilation_observation([_diagnostic(), _diagnostic(**difference)])]
    before = deepcopy(inputs)
    projected = project_compilation_observations(inputs, raw_report_ref={"path": "raw", "sha256": "a" * 64})
    assert projected == before
    assert "diagnostic_occurrences" not in projected[0]["observed"]
    assert "original_diagnostic_count" not in projected[0]["observed"]
    projected[0]["observed"]["diagnostics"][0]["line"] = 999
    assert inputs == before


def test_compilation_projection_nested_key_order_does_not_change_identity():
    from src.mod_agent.public_failure_feedback import project_compilation_observations

    first = _diagnostic(properties={"span": {"start": 1, "end": 2}, "tags": ["a", "b"]})
    same = _diagnostic(properties={"tags": ["a", "b"], "span": {"end": 2, "start": 1}})
    different = _diagnostic(properties={"span": {"start": 1, "end": 2}, "tags": ["b", "a"]})
    projected = project_compilation_observations([_compilation_observation([first, same, different])],
        raw_report_ref={"path": "raw", "sha256": "a" * 64})
    assert projected[0]["observed"]["diagnostics"] == [first, different]
    assert projected[0]["observed"]["diagnostic_occurrences"] == [2, 1]
    assert projected[0]["observed"]["original_diagnostic_count"] == 3


@pytest.mark.parametrize("observation", [
    {"check_id": "public_test", "observed": {"diagnostics": [_diagnostic(), _diagnostic()]}},
    {"check_id": "repository_compilation", "observed": "unstructured output"},
    {"check_id": "repository_compilation", "observed": {}},
    _compilation_observation([]), _compilation_observation([_diagnostic()]),
    _compilation_observation([_diagnostic(), "unstructured output", _diagnostic()]),
    _compilation_observation("unstructured output"),
])
def test_compilation_projection_preserves_nonduplicate_or_unknown_shapes(observation):
    from src.mod_agent.public_failure_feedback import project_compilation_observations

    inputs = [deepcopy(observation)]
    projected = project_compilation_observations(inputs, raw_report_ref={"path": "raw", "sha256": "a" * 64})
    assert projected == inputs
    assert projected is not inputs and projected[0] is not inputs[0]


@pytest.mark.parametrize("compiler_summary", [False, True], ids=["retained-contract", "compact-with-details"])
def test_check_tool_deduplicates_model_feedback_without_rewriting_report_or_candidate(session, monkeypatch, compiler_summary):
    """为什么要有它：投影必须发生在模型反馈出口，原检查及候选身份仍保留可追溯的全部诊断。"""
    from src.mod_agent.domain import csharp_repository_backend as backend
    from tests.unit.test_task_agent_v2_state import edit

    candidate = edit(session.state, "A.cs", "1", "3")
    candidate_ref = candidate["candidate_ref"]
    origin = session.owner._save("controlled-response.json", {"origin": "controlled-evaluator-test"})
    session.submission_origins[candidate_ref] = {"response_ref": origin}
    diagnostic = _diagnostic()
    diagnostics = [diagnostic, deepcopy(diagnostic)]
    if compiler_summary:
        session.state.contract["compiler_feedback"] = "first_error_v1"
        diagnostic = _diagnostic(file=str(session.owner.output_root / "A.cs"))
        diagnostics = [_diagnostic(severity="warning"), _diagnostic(file=str(session.owner.output_root.parent / "other.cs")),
                       diagnostic, *[_diagnostic(line=i, message="x" * 300) for i in range(100)]]
    observations = [_compilation_observation(diagnostics)]
    verification_ref = session.owner._save("original-verification.json", {"observations": observations,
        "source_root": str(session.owner.output_root), "source_inputs": [{"path": "A.cs"}]})
    raw_path = session.owner.output_root / "original-verification.json"
    raw_before = raw_path.read_bytes()
    report = {"status": "behavior_failed", "verification_ref": verification_ref,
        "candidate_ref": candidate_ref, "candidate_source_id": candidate["candidate_source_id"],
        "observations": observations, "verification_summary": {"test_command_executed": False}}
    original_report = deepcopy(report)
    validated = []

    class ControlledEvaluator:
        def verification_identity(self):
            return {"runner": "controlled-no-sdk"}

        def __call__(self, context):
            assert context["candidate_ref"] == candidate_ref
            assert context["candidate_source_id"] == candidate["candidate_source_id"]
            return report

    def validate(selected, *, context):
        assert selected == original_report
        assert context["candidate_ref"] == selected["candidate_ref"]
        validated.append(deepcopy(context))

    session.evaluator = ControlledEvaluator()
    monkeypatch.setattr(backend, "validate_candidate_report_v2", validate)
    output = session._check(candidate_ref)

    assert len(validated) == 1
    assert output["status"] == "behavior_failed"
    assert output["candidate_ref"] == session.state.current_candidate_ref == candidate_ref
    assert output["candidate_source_id"] == candidate["candidate_source_id"]
    assert output["check_ref"] == session.current_check
    if compiler_summary:
        first, = output["observations"][0]["observed"]["diagnostics"]
        assert first == {"code": "CS0103", "line": 8, "column": 12, "file": "A.cs",
                         "severity": "error", "message": diagnostic["message"]}
        assert len(json.dumps(output).encode()) < 2048
        assert output["observations"][0]["observed"]["original_diagnostic_count"] == len(diagnostics)
        details = session._feedback_record(output["feedback_ref"])
        assert json.loads(details["text"]) == observations
        assert details["candidate_ref"] == candidate_ref and details["check_ref"] == output["check_ref"]
        forged = session.state.save("public-check-feedback", {**details, "text": "different diagnostics"})
        with pytest.raises(ValueError, match="PUBLIC_FEEDBACK_CONTENT_CHANGED"):
            session._feedback_record(forged)
    else:
        assert output["observations"][0]["observed"]["diagnostics"] == [_diagnostic()]
        assert output["observations"][0]["observed"]["diagnostic_occurrences"] == [2]
        assert output["observations"][0]["observed"]["original_diagnostic_count"] == 2
        assert output["observations"][0]["raw_report_ref"] == verification_ref
        assert output["feedback_ref"] is None
    assert output["observation_count"] == 1 and output["observations_truncated"] is False
    stored = session.state.load(output["check_ref"])
    assert stored["report"] == original_report == report
    assert stored["candidate_ref"] == candidate_ref and stored["status"] == output["status"]
    assert session.public_checks[-1] == stored
    assert raw_path.read_bytes() == raw_before
    assert json.loads(raw_before)["observations"] == observations


def test_original_details_are_bounded_with_actual_source_location(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    file = source / "Test.cs"
    file.write_text("line1\nline2\n")
    details = "Assertion actual=old expected=new\n in " + str(file) + ":line 2\n" + "x" * 2500
    row = {"check_id": "test-hash", "name": "Tests.UpdateExisting", "expected": "Passed", "actual": "Failed",
        "passed": False, "details": details}
    ref = {"path": "public.trx", "sha256": "a" * 64}
    output = project_failed_checks([row], raw_report_ref=ref, source_root=source)[0]
    assert output["test_name"] == row["name"] and output["details"] == details[:2000]
    assert output["details_truncated"] and output["details_total_chars"] == len(details)
    assert output["raw_report_ref"] == ref
    assert output["source_locations"] == [{"path": "Test.cs", "line": 2, "origin": "reported_public_stack_trace"}]
    assert "x" * 2500 in failed_checks_text([row])
    simple = project_failed_checks([{k: v for k, v in row.items() if k not in {"name", "details"}}],
        raw_report_ref=ref, source_root=source)[0]
    assert "test_name" not in simple and "details" not in simple and "source_locations" not in simple


def test_feedback_read_rejects_nonfeedback_and_unobserved_check(session):
    invalid = session.state.save("probe", {"schema": "task-agent-probe.v2", "text": "private data"})
    with pytest.raises(ValueError, match="PUBLIC_FEEDBACK_SCOPE_DENIED"):
        session._feedback_record(invalid)
    fake_check = session.state.save("check", {"schema": "task-agent-check.v2"})
    record = session.state.save("public-check-feedback", {"schema": "task-agent-public-check-feedback.v2",
        "task_contract_ref": session.state.contract_ref, "check_ref": fake_check})
    with pytest.raises(ValueError, match="PUBLIC_FEEDBACK_CHECK_NOT_OBSERVED"):
        session._feedback_record(record)


def test_feedback_reader_returns_exact_bounded_chunk_and_rejects_out_of_range(session, monkeypatch):
    from src.mod_agent.task_agent_loop import TaskActionInputError

    record = {"candidate_ref": "candidate", "candidate_source_id": "identity", "check_ref": "check", "text": "真实失败" * 3000}
    monkeypatch.setattr(session, "_feedback_record", lambda _ref: record)
    monkeypatch.setattr(session, "_origin", lambda *_args: {"call_id": "read"})
    output = session._execute_owned("check_feedback_read", {"feedback_ref": "bound", "offset": 1, "limit": 7})
    assert output["text"] == record["text"][1:8] and output["next_offset"] == 8 and output["truncated"]
    action = next(item for item in TaskAgentSessionV2.actions(session) if item.definition.name == "check_feedback_read")
    with pytest.raises(TaskActionInputError, match="SOURCE_ARGUMENTS_INVALID"):
        action.prepare({"feedback_ref": "bound", "offset": len(record["text"]) + 1})


@pytest.mark.parametrize("extra_in_fixed", [False, True])
def test_saved_projection_rejects_added_tests_against_original_worker_inputs(monkeypatch, extra_in_fixed):
    from types import SimpleNamespace

    from src.mod_agent import public_failure_feedback as feedback
    from src.mod_agent import task_agent_execution

    frozen = {"source_paths": ["A.cs", "PublicTests.cs"]}
    binding = {"configuration_ref": "worker"}
    records = {
        "native": {"schema_version": "task-agent-product-execution.v2", "task_contract_ref": "contract",
            "candidate_ref": "candidate", "worker_binding": binding},
        "worker": {"behavior_evaluator": {"factory_name": "make_csharp_repository_evaluator",
            "kwargs": {"profile_ref": "profile", "expected_fixed_inputs": frozen}}},
    }
    monkeypatch.setattr(feedback, "read_bound_json", records.__getitem__)
    monkeypatch.setattr(task_agent_execution, "_worker_binding", lambda _ref: binding)
    report = {"fixed_inputs": {"source_paths": [*frozen["source_paths"], "HiddenTests.cs"]} if extra_in_fixed else frozen,
        "source_inputs": [{"path": path} for path in [*frozen["source_paths"], "HiddenTests.cs"]]}
    monkeypatch.setattr(feedback, "validated_public_checks", lambda _ref: (report, []))
    current = SimpleNamespace(contract_ref="contract", contract={"execution_profile_ref": "profile"},
        validate_candidate=lambda _ref: {"candidate_source_id": "identity"})
    with pytest.raises(ValueError, match="PUBLIC_FEEDBACK_INPUTS_CHANGED"):
        feedback.project_saved_candidate_failure(report_ref="report", state=current,
            candidate_ref="candidate", original_execution_ref="native")
