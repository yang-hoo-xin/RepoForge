"""The public reproduction is a host-selected capability on the current version."""
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from src.mod_agent.domain.full_project_compilation import _ref
from src.mod_agent.model_call_budget import as_meter_only
from src.mod_agent.task_agent_v2_state import TaskAgentV2State
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_state import state as state


def test_registered_repro_exposes_only_an_intent_and_binds_its_version(session):
    assert "Run" not in {action.definition.name for action in session.actions()}
    fq_name = "ExampleTests.ReportedOperation"
    profile = {"profile_version": "csharp_repository_profile_v1", "test_report": {"format": "trx"},
               "test_command": ["test", "{test_project}", "--filter", f"FullyQualifiedName={fq_name}"],
               "public_reproduction": {"test": fq_name, "operation": "example operation"}}
    session.owner._worker_configuration_ref = session.owner._save("public-worker.json", {
        "behavior_evaluator": {"factory_name": "make_csharp_repository_evaluator", "kwargs": {
            "profile_ref": session.owner._save("public-profile.json", profile)}}})
    run = next(action for action in session.actions() if action.definition.name == "Run")
    assert set(run.definition.parameters["properties"]) == {"target"}
    request = session.owner.prepare_decision_request(session.initial_request(), session)
    session.bind_actual_request(session.owner._save("run-entry-request.json", asdict(request)))
    assert run.prepare({"target": "repro"}).value == {
        "target": "repro", "source_revision_ref": session.state.current_revision_ref}
    for args in ({"target": "shell"}, {"target": "repro", "source_revision_ref": "historical"}):
        with pytest.raises(ValueError):
            run.prepare(args)


@pytest.mark.parametrize("mode", ["named", "console"])
@pytest.mark.parametrize("permission", [True, False])
def test_explanation_offers_only_authorized_reproduction_and_reserves_a_following_turn(session, mode, permission):
    owner, prior = session.owner, session.state
    source = Path(prior.load(prior.contract["baseline_manifest_ref"])["source_root"])
    (source / "Public.csproj").write_text("<Project/>", encoding="utf-8")
    operation = "Public reproduction"
    fq_name = "ExampleTests.ReportedOperation"
    registration = {"test": fq_name, "operation": operation} if mode == "named" else {
        "kind": "dotnet_console", "operation": operation, "project_path": "Public.csproj",
        "assembly_name": "Public", "arguments": ["{artifacts_dir}"], "measurement": "Measure",
        "reports": [{"path": "public.md", "format": "github_markdown"}],
    }
    profile_ref = owner._save("explain-profile.json", {"profile_version": "csharp_repository_profile_v1",
        "test_report": {"format": "trx"}, "test_command": ["test", "{test_project}", "--filter", f"FullyQualifiedName={fq_name}"],
        "public_reproduction": registration})
    owner._worker_configuration_ref = owner._save("explain-worker.json", {"behavior_evaluator": {
        "factory_name": "make_csharp_repository_evaluator", "kwargs": {"profile_ref": profile_ref,
            "source_root": str(source), "expected_fixed_inputs": {"profile_sha256": profile_ref["sha256"],
                "fixed_files": [{"path": "Public.csproj", "sha256": _ref(source / "Public.csproj")["sha256"]}]}}}})
    authority = prior.load(prior.contract["authority_ref"])
    authority.update(allowed_edit_paths=[], isolated_build_allowed=False,
        public_reproduction_allowed=permission, execution_profile_ref=profile_ref, read_roots={"target": str(source)})
    session.state = TaskAgentV2State.create(prior.store_root, "explain-reproduction", source,
        authority_ref=prior.save("authority", authority), contract_fields={"delivery_goal": "explain",
            "explanation_guidance": "source_cause_v1", "execution_profile_ref": profile_ref,
            "resource_policy_ref": prior.save("resource", {})})
    owner._v2_state = session.state

    actions = {action.definition.name: action for action in session.actions()}
    assert ("Run" in actions) is permission
    assert {"submit_explanation", "source_read"} <= actions.keys()
    assert not {"finish", "candidate_submit", "candidate_check", "test_catalog", "probe_submit", "experiment_run"} & actions.keys()
    request = replace(session.initial_request(), tools=tuple(action.definition for action in actions.values()))
    prepared = owner.prepare_decision_request(request, session)
    current = prepared.messages[-1].content["current_task_state"]
    assert current["explanation_guidance"] == "source_cause_v1"
    assert "Trace the source decision" in prepared.messages[0].content
    view = current["experiment_capabilities"]["public_reproduction"]
    assert view["status"] == ("runnable" if permission else "unavailable")
    assert view["operation"] == operation
    assert view.get("registered_report_formats") == (["github_markdown"] if mode == "console" else None)
    assert not {"report_count", "reports", "command_started"} & view.keys()
    if permission:
        session.bind_actual_request(owner._save("explain-request.json", asdict(prepared)))
        assert actions["Run"].prepare({"target": "repro"}).value == {
            "target": "repro", "source_revision_ref": session.state.current_revision_ref}
        budget = {**owner.budget_snapshot(), "maximum": 1, "remaining": 1}
        owner.budget_snapshot = lambda: budget
        current = {action.definition.name: action for action in session.actions()}
        assert current.keys() == actions.keys()
        assert "PUBLIC_REPRODUCTION_MODEL_BUDGET_EXHAUSTED" in current["Run"].definition.description
        owner.policy.max_observation_bytes = None
        owner.budget_snapshot = lambda: as_meter_only(budget)
        assert "Run" in {action.definition.name for action in session.actions()}
