"""Exercise the public SWE-bench Lite handoff against an offline Git repository."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.mod_agent.task_agent_v2_state import TaskAgentV2State

BASE_SOURCE = b"def count():\n    return 1"
CRLF_PATH = "extra counts.py"
CRLF_SOURCE = b"def second():\r\n    return 1\r\n"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def git(repository, *args, stdin=None):
    return subprocess.run(
        ["git", "-C", str(repository), *args], input=stdin, capture_output=True,
        check=True, timeout=30,
    ).stdout


def cli(*args, success=True):
    result = subprocess.run(
        [sys.executable, "-m", "src.mod_agent.swebench_lite", *map(str, args)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=45,
    )
    if success:
        assert result.returncode == 0, result.stderr + result.stdout
        return json.loads(result.stdout)
    assert result.returncode != 0, result.stdout
    assert json.loads(result.stderr)["status"] == "failed", result.stderr


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


@pytest.fixture
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("sw")


@pytest.fixture
def local_issue(workspace):
    repository = workspace / "repo"
    repository.mkdir()
    git(repository, "init", "-q")
    git(repository, "config", "core.autocrlf", "false")
    git(repository, "config", "user.name", "Fixture")
    git(repository, "config", "user.email", "fixture@example.invalid")
    git(repository, "config", "commit.gpgsign", "false")
    # A public clone URL supplies repository identity without making a network call.
    git(repository, "remote", "add", "origin", "https://github.com/example/counter.git")
    source = repository / "counter.py"
    source.write_bytes(BASE_SOURCE)
    (repository / CRLF_PATH).write_bytes(CRLF_SOURCE)
    git(repository, "add", "counter.py", CRLF_PATH)
    git(repository, "commit", "-qm", "Baseline")
    base_commit = git(repository, "rev-parse", "HEAD").decode().strip()
    source.write_bytes(b"# later_commit_marker\n")
    git(repository, "commit", "-qam", "Later revision")
    source.write_bytes(b"# dirty_checkout_marker\n")
    (repository / "untracked.py").write_bytes(b"# untracked_source_marker\n")
    instance = {
        "instance_id": "example__counter-123", "repo": "example/counter",
        "base_commit": base_commit, "problem_statement": "The public count should be two.",
        "patch": "hidden_solution_marker", "test_patch": "hidden_test_marker",
        "PASS_TO_PASS": '["hidden_pass_marker"]', "FAIL_TO_PASS": '["hidden_fail_marker"]',
    }
    return repository, instance


def prepare(workspace, repository, instance):
    source = write_json(workspace / "instance.json", instance)
    snapshot = workspace / "snapshot"
    result = cli("prepare", "--instance", source, "--repository", repository, "--output", snapshot)
    return snapshot, result["contract_ref"]


def test_export_applies_to_requested_git_commit_and_matches_native_candidate(workspace, local_issue):
    repository, instance = local_issue
    git(repository, "replace", instance["base_commit"], "HEAD")
    snapshot, contract = prepare(workspace, repository, instance)
    store = TaskAgentV2State(snapshot / "store", contract)
    baseline = store.materialize(store.contract["baseline_manifest_ref"])
    assert baseline == {"counter.py": BASE_SOURCE.decode(), CRLF_PATH: CRLF_SOURCE.decode()}
    assert store.contract["task_requirements"]["original_request"] == instance["problem_statement"]
    for path in snapshot.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            for marker in (b"hidden_solution_marker", b"hidden_test_marker", b"hidden_pass_marker",
                           b"hidden_fail_marker", b"later_commit_marker", b"dirty_checkout_marker",
                           b"untracked_source_marker"):
                assert marker not in data, path

    edits = write_json(workspace / "edits.json", [
        {"path": "counter.py", "before": "return 1", "after": "return 2"},
        {"path": CRLF_PATH, "before": "return 1", "after": "return 2"},
    ])
    submission = cli("submit", "--snapshot", snapshot, "--contract-ref", contract, "--edits", edits)
    candidate = submission["candidate_ref"]
    output = workspace / "predictions.jsonl"
    args = ("export", "--snapshot", snapshot, "--contract-ref", contract, "--candidate-ref",
            candidate, "--model-name", "fixture", "--output", output)
    receipt = cli(*args)
    harness = receipt["harness_argv"]
    assert harness[:3] == ["python", "-m", "swebench.harness.run_evaluation"]
    assert harness[harness.index("--dataset_name") + 1] == "SWE-bench/SWE-bench_Lite"
    assert harness[harness.index("--split") + 1] == "test"
    assert harness[harness.index("--instance_ids") + 1] == instance["instance_id"]
    assert Path(harness[harness.index("--predictions_path") + 1]) == output.resolve()
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert set(row) == {"instance_id", "model_name_or_path", "model_patch"}
    assert row["instance_id"] == instance["instance_id"]
    assert row["model_name_or_path"] == "fixture"

    # Apply with Git itself to a new tree at the requested revision, including EOF handling.
    target = workspace / "judge"
    git(repository, "--no-replace-objects", "worktree", "add", "-q", "--detach", str(target),
        instance["base_commit"])
    git(target, "apply", "--index", "-", stdin=row["model_patch"].encode("utf-8"))
    expected = {"counter.py": BASE_SOURCE[:-1] + b"2", CRLF_PATH: CRLF_SOURCE.replace(b"1", b"2")}
    assert {path: text.encode() for path, text in store.materialize(candidate).items()} == expected
    assert {path: (target / path).read_bytes() for path in expected} == expected
    assert (repository / "counter.py").read_bytes() == b"# dirty_checkout_marker\n"

    output.write_bytes(b"keep an earlier submission")
    cli(*args, success=False)
    assert output.read_bytes() == b"keep an earlier submission"


def test_reject_untracked_edit_and_baseline_as_candidate(workspace, local_issue):
    repository, instance = local_issue
    snapshot, contract = prepare(workspace, repository, instance)
    store = TaskAgentV2State(snapshot / "store", contract)
    edits = write_json(workspace / "edits.json", [
        {"path": "untracked.py", "before": "# untracked_source_marker", "after": "# change"},
    ])
    cli("submit", "--snapshot", snapshot, "--contract-ref", contract, "--edits", edits, success=False)
    output = workspace / "predictions.jsonl"
    cli("export", "--snapshot", snapshot, "--contract-ref", contract, "--candidate-ref",
        store.contract["baseline_manifest_ref"], "--model-name", "fixture", "--output", output,
        success=False)
    assert not output.exists()


def test_cannot_relabel_valid_candidate_as_a_second_issue(workspace, local_issue):
    repository, instance = local_issue
    snapshot, contract = prepare(workspace, repository, instance)
    edits = write_json(workspace / "edits.json", [
        {"path": "counter.py", "before": "return 1", "after": "return 2"},
    ])
    candidate = cli("submit", "--snapshot", snapshot, "--contract-ref", contract, "--edits", edits)
    other = workspace / "other"
    other.mkdir()
    other_issue = {**instance, "instance_id": "example__counter-456"}
    other_snapshot, other_contract = prepare(other, repository, other_issue)
    source_store = TaskAgentV2State(snapshot / "store", contract)
    target_store = TaskAgentV2State(other_snapshot / "store", other_contract)
    candidate_ref = candidate["candidate_ref"]
    # Make the foreign record resolvable to exercise identity validation.
    assert target_store.save("candidate", source_store.load(candidate_ref)) == candidate_ref
    output = other / "predictions.jsonl"
    cli("export", "--snapshot", other_snapshot, "--contract-ref", other_contract,
        "--candidate-ref", candidate_ref, "--model-name", "fixture", "--output", output, success=False)
    assert not output.exists()


def test_prepare_rejects_ref_names_in_place_of_base_commit(workspace, local_issue):
    repository, instance = local_issue
    source = write_json(workspace / "bad.json", {**instance, "base_commit": "HEAD"})
    output = workspace / "snapshot"
    cli("prepare", "--instance", source, "--repository", repository, "--output", output, success=False)
    assert not output.exists()


def test_case_colliding_git_blobs_cannot_replace_one_another(workspace, local_issue):
    repository, instance = local_issue
    blob = git(repository, "rev-parse", instance["base_commit"] + ":counter.py").strip()
    tree = git(repository, "mktree", stdin=(
        b"100644 blob " + blob + b"\tCounter.py\n" + b"100644 blob " + blob + b"\tcounter.py\n"
    )).decode().strip()
    commit = git(repository, "commit-tree", tree, "-m", "Conflicting paths").decode().strip()
    source = write_json(workspace / "conflict.json", {**instance, "base_commit": commit})
    output = workspace / "snapshot"
    cli("prepare", "--instance", source, "--repository", repository, "--output", output, success=False)
    assert not output.exists()
