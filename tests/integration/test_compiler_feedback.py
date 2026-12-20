"""Recover from a failing public compile through the ordinary tool loop."""
import json

from src.mod_agent.build import nuget
from tests.unit.test_navigation_task_run_entry import controlled_entry
from tests.unit.test_navigation_task_run_entry import repository_workspace as repository_workspace


def test_checked_compiler_error_reaches_next_request_and_details_then_review(repository_workspace, monkeypatch):
    path = "Library/Arithmetic.cs"
    valid = "public static class Arithmetic { public static int Double(int value) => value * 2; }"
    failed_version = None

    def decide(turn, current, last):
        nonlocal failed_version
        if turn == 1:
            return "Read", {"path": path}
        if turn == 2:
            return "Edit", {"path": path, "start_line": 1, "end_line": 1, "text": valid.replace("value * 2", "Missing")}
        if turn == 3:
            build = nuget._run_nuget_isolated_build
            def compile_candidate(profile, **options):
                target = profile.working_directory / path
                if "Missing" not in target.read_text(encoding="utf-8"):
                    return build(profile, **options)
                errors = "\n".join(f"{target}(1,{i}): error CS0103: Unknown name Missing" for i in range(1, 150))
                return nuget.NuGetIsolatedBuildExecution(0, 1, "", "", errors, "", 1)
            monkeypatch.setattr(nuget, "_run_nuget_isolated_build", compile_candidate)
            failed_version = current["current_revision_ref"]
            return "Check", {}
        if turn == 4:
            assert last["status"] == "behavior_failed" and last["candidate_ref"] == failed_version
            observed = last["observations"][0]["observed"]
            first, = observed["diagnostics"]
            assert (first["file"], first["line"], first["column"], first["code"]) == (path, 1, 1, "CS0103")
            assert observed["original_diagnostic_count"] >= 149 and len(json.dumps(last).encode()) < 2048
            return "Details", {"ref": last["feedback_ref"], "limit": 1000}
        if turn == 5:
            assert last["candidate_ref"] == failed_version and last["truncated"] and "CS0103" in last["text"]
            return "Read", {"path": path}
        if turn == 6:
            assert "Missing" in last["text"]
            return "Edit", {"path": path, "start_line": 1, "end_line": 1, "text": valid}
        if turn == 7:
            assert current["current_revision_ref"] != failed_version
            return "Check", {}
        assert turn == 8 and last["status"] == "passed"
        return "RequestReview", {}

    outcome, requests = controlled_entry(repository_workspace, monkeypatch, tool_surface="intent-v2", next_action=decide)
    assert len(requests) == 8 and outcome.status == "awaiting_delivery"
