import pytest

from src.mod_agent import repository_navigation_tools as navigation
from src.mod_agent.task_agent_loop import TaskActionInputError
from src.mod_agent.task_agent_v2_state import TaskAgentV2State
from tests.unit.test_task_agent_v2_admission import session as session
from tests.unit.test_task_agent_v2_state import edit, state as state
from tests.unit.test_navigation_task_run_entry import controlled_entry, repository_workspace as repository_workspace


def test_directory_and_diff_are_version_scoped_and_do_not_read_arbitrary_paths(session, tmp_path):
    old = session.state
    source = tmp_path / "source"
    (source / "A.cs").write_text("public class Report {\n    public int Measure() => 1;\n}\n", encoding="utf-8")
    session.state = TaskAgentV2State.create(old.store_root, "navigation", source, {"dep": tmp_path/"dependency"},
        ["A.cs", "B.cs"], old.contract["authority_ref"], contract_fields={"tool_menu_mode":"full"})
    assert navigation.NAMES <= {a.definition.name for a in session.actions()}
    listing = navigation.execute(session, "ListDirectory", {})
    assert navigation.execute(session, "ListDirectory", {"path":"."}) == listing
    assert navigation.execute(session, "ListDirectory", {"path":"/"}) == listing
    assert ".env" not in {r["path"] for r in listing["matches"]}
    for outside in ("../dependency", "/etc", "C:/Windows", "//server/share"):
        with pytest.raises(TaskActionInputError):
            navigation.execute(session, "ListDirectory", {"path":outside})
    found, = navigation.execute(session, "FindDefinition", {"symbol":"Measure"})["matches"]
    assert (found["path"], found["line"]) == ("A.cs", 2)
    assert navigation.execute(session, "FindReferences", {"symbol":"Report"})["matches"][0]["line"] == 1
    assert navigation.execute(session, "FindFiles", {"pattern":"B.*"})["matches"] == [{"path":"B.cs"}]
    assert navigation.execute(session, "InspectCandidateDiff", {})["status"] == "no_current_candidate"
    changed = edit(session.state, "A.cs", "=> 1", "=> 2")
    diff = navigation.execute(session, "InspectCandidateDiff", {})
    assert diff["version"] == changed["candidate_ref"] and any(line.startswith("+") and "=> 2" in line for line in diff["diff_lines"])
    assert navigation.execute(session, "ReadDiagnosticContext", {})["status"] == "no_located_compiler_error"
    assert navigation.execute(session, "CompareReproOutputs", {})["after"]["status"] == "not_observed"


def test_legacy_menu_has_no_extra_navigation_actions(session):
    assert not navigation.NAMES.intersection(a.definition.name for a in session.actions())
    with pytest.raises(TaskActionInputError):
        navigation.execute(session, "FindFiles", {"pattern":"*"})


def test_report_comparison_distinguishes_missing_evidence_from_absent_file():
    def report(name, digest):
        return {"name": name, "format": "markdown", "artifact_ref": {"sha256": digest}}
    before = {"status":"observed", "operation":"emit", "source_revision_ref":"old", "reports":[report("a.md", "X")]}
    after = {**before, "source_revision_ref":"new", "reports":[report("a.md", "Y"), report("b.md", "Z")]}
    result = navigation.compare_reports({"before":before, "after":after})
    assert result["added"] == ["b.md"] and result["changed_bytes"] == ["a.md"] and not result["removed"]
    missing = navigation.compare_reports({"before":before, "after":{"status":"not_observed"}})
    assert missing["status"] == "incomplete" and "removed" not in missing


@pytest.mark.parametrize("mode", ["full", "on_demand"])
def test_model_can_navigate_to_an_actual_declaration_and_read_it(repository_workspace, monkeypatch, mode):
    def choose(turn, _current, previous):
        if mode == "on_demand":
            if turn == 1:
                return "tool_search", {"query": "FindDefinition"}
            turn -= 1
        if turn == 1:
            return "FindDefinition", {"symbol":"Arithmetic"}
        if turn == 2:
            assert [row["path"] for row in previous["matches"]] == ["Library/Arithmetic.cs"]
            return "Read", {"path": previous["matches"][0]["path"]}
        return "SubmitExplanation", {"files":["Library/Arithmetic.cs"], "answer":"The source declares Arithmetic."}
    chosen = {"action":"modify_project","target_id":"configured_project","project_name":"","clarification":"",
              "delivery_goal":"explain"}
    route, requests = controlled_entry(repository_workspace, monkeypatch, tool_surface="intent-v2",
        tool_menu_mode=mode, allow_build=False, next_action=choose, routed_request=("Find the calculation type.", chosen))
    assert route["status"] == "explained"
    assert ("FindDefinition" in {t["function"]["name"] for t in requests[0]["tools"]}) == (mode == "full")
