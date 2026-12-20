"""One queued repository repair across the HTTP, lease, domain, and chat owners."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

TestClient = pytest.importorskip("fastapi.testclient").TestClient

from scripts import dsh_request_routing as routing
from src.service_layer import worker
from src.service_layer.api import create_app
from src.service_layer.config import ServiceConfig
from src.service_layer.execute import execute_request
from tests.integration.test_service_job_store import store as store
from tests.unit.test_dsh_request_routing import OrdinaryModel
from tests.unit.test_navigation_task_run_entry import (
    controlled_entry,
    repository_workspace as repository_workspace,
)


def test_queued_repair_and_chat_during_solver_recover_original_review(
    repository_workspace, store, monkeypatch
):
    source = repository_workspace / "source"
    profile = repository_workspace / "execution.json"
    actual_route = routing.run_natural_request
    conversation = "background-chat"
    key = "rf_" + "1" * 64
    text = "Make the arithmetic method double its value."
    followups = []

    def choose(turn, _state, _last):
        if turn == 1:
            chat = OrdinaryModel.conversation(
                "I can discuss another subject while the repair runs."
            )
            result = actual_route(
                execution_config=str(profile),
                description="Hello",
                llm=chat,
                identity_reader=lambda *_: {"model": chat.model, "digest": "1" * 64},
                ordinary_message=True,
                ordinary_workspace=str(source),
                conversation_id=conversation,
                turn_id="chat-while-the-worker-runs",
            )
            assert result["status"] == "chat_reply" and not result["product_execution_started"]
            followups.append(result["route_id"])
        return [
            ("Read", {"path": "Library/Arithmetic.cs"}),
            (
                "Edit",
                {
                    "path": "Library/Arithmetic.cs",
                    "start_line": 1,
                    "end_line": 1,
                    "text": "public static class Arithmetic { public static int Double(int value) => value * 2; }",
                },
            ),
            ("Check", {}),
            ("RequestReview", {}),
        ][turn - 1]

    def enqueue_and_run(**options):
        cfg = ServiceConfig(
            settings_path=Path("config/settings.yaml").resolve(),
            work_root=repository_workspace / "jobs",
            agent_profiles={"library": profile},
            api_token="fixture",
            lease_seconds=10,
            poll_seconds=0.2,
        )
        headers = {"Authorization": "Bearer fixture", "Idempotency-Key": key}
        digest = hashlib.sha256(profile.read_bytes()).hexdigest()
        payload = {
            "profile_id": "library",
            "description": text,
            "conversation_id": conversation,
            "turn_id": "repair-turn",
            "repository_repair_profile_sha256": digest,
        }

        def run_controlled_process(command, **_):
            # Only the child process boundary is in-process here to retain the fixture's model and SDK adapters.
            code = execute_request(
                command[command.index("--request") + 1], command[command.index("--result") + 1]
            )
            return {"exit_code": code, "status": "exited"}

        with TestClient(create_app(cfg, store=store)) as http:
            submitted = http.post(
                "/v1/jobs", headers=headers, json={"kind": "agent", "payload": payload}
            )
            assert submitted.status_code == 202, submitted.text
            job = submitted.json()["job"]["id"]
            assert (
                http.get("/v1/repository-job-requests/" + key, headers=headers).json()["state"]
                == "queued"
            )
        # Close the submitting client before work starts. A new reader can still find the same job.
        with monkeypatch.context() as child:
            child.setattr(
                routing,
                "run_natural_request",
                lambda **kw: actual_route(
                    **kw, identity_reader=options["identity_reader"], llm=options["llm"]
                ),
            )
            assert worker.run_once(
                store, cfg, worker_id="after-restart", runner=run_controlled_process
            )
        with TestClient(create_app(cfg, store=store)) as reopened:
            receipt = reopened.get("/v1/repository-job-requests/" + key, headers=headers).json()
        assert receipt["id"] == job and receipt["attempt"] == 1
        assert receipt["state"] == "completed", receipt.get("error")
        assert receipt["conversation_id"] == conversation
        return receipt["result"]

    monkeypatch.setattr(routing, "run_natural_request", enqueue_and_run)
    decision = {
        "action": "modify_project",
        "target_id": "configured_project",
        "project_name": "",
        "clarification": "",
        "delivery_goal": "repair",
    }
    outcome, requests = controlled_entry(
        repository_workspace,
        monkeypatch,
        tool_surface="intent-v2",
        next_action=choose,
        routed_request=(text, decision),
    )
    assert len(requests) == 4 and len(followups) == 1
    assert outcome["status"] == "awaiting_delivery" and outcome["product_result"][
        "run_id"
    ].startswith("dsh_")


def test_background_from_verified_foreground_investigation_reuses_symptom_and_baseline(
    repository_workspace, monkeypatch
):
    from scripts.dsh_repository_review import review
    from tests.integration.test_intent_tool_surface import (
        _REPRODUCTION,
        _controlled_reproduction_process,
    )

    _controlled_reproduction_process(monkeypatch)
    native = routing.run_natural_request
    source = repository_workspace / "source"
    chat = "preserve-online-investigation"
    explain = {
        "action": "modify_project",
        "target_id": "configured_project",
        "project_name": "",
        "clarification": "",
        "delivery_goal": "explain",
    }
    with monkeypatch.context() as first:
        first.setattr(
            routing,
            "run_natural_request",
            lambda **options: native(
                **options,
                ordinary_message=True,
                ordinary_workspace=str(source),
                conversation_id=chat,
                turn_id="investigate",
            ),
        )
        prior, _ = controlled_entry(
            repository_workspace,
            first,
            tool_surface="intent-v2",
            public_reproduction=_REPRODUCTION,
            routed_request=("Investigate the missing export.", explain),
            next_action=lambda i, _s, _r: [
                ("Run", {"target": "repro"}),
                ("Read", {"path": "Library/Arithmetic.cs"}),
                (
                    "SubmitExplanation",
                    {"answer": "The source returns its input.", "files": ["Library/Arithmetic.cs"]},
                ),
            ][i - 1],
        )
    assert prior["status"] == "explained"
    old = prior["product_result"]["run_id"]

    def queued(**options):
        worker_config = repository_workspace / "service-pinned.json"
        worker_config.write_bytes(Path(options["execution_config"]).read_bytes())
        options["execution_config"] = str(worker_config)
        kwargs = dict(
            repository_workspace=str(source),
            explicit_repository_goal="repair",
            background_repair=True,
            background_origin_run_id=old,
            turn_id="background",
        )
        with pytest.raises(ValueError, match="BACKGROUND_INVESTIGATION_SCOPE_CHANGED"):
            native(**options, **kwargs, conversation_id="another-chat")
        return native(**options, **kwargs, conversation_id=chat)

    monkeypatch.setattr(routing, "run_natural_request", queued)
    result, requests = controlled_entry(
        repository_workspace,
        monkeypatch,
        tool_surface="intent-v2",
        public_reproduction=_REPRODUCTION,
        routed_request=("Fix that.", {**explain, "delivery_goal": "repair"}),
        next_action=lambda i, _s, _r: [
            ("Read", {"path": "Library/Arithmetic.cs"}),
            (
                "Edit",
                {
                    "path": "Library/Arithmetic.cs",
                    "start_line": 1,
                    "end_line": 1,
                    "text": "public static class Arithmetic { public static int Double(int value) => value * 2; }",
                },
            ),
            ("Check", {}),
            ("RequestReview", {}),
        ][i - 1],
    )
    assert result["status"] == "awaiting_delivery", result
    assert "Investigate the missing export." in json.dumps(requests[0])
    checked = review(
        execution_config=result["execution_config_path"],
        run_id=result["product_result"]["run_id"],
        workspace=source,
        conversation_id=chat,
        route_id=result["route_id"],
    )
    assert (
        checked["historical_baseline"]["status"] == "observed"
        and checked["historical_baseline"]["run_id"] == old
    )


def parked_worker(work_root, namespace, job_id):
    """Worker process used to interrupt a genuine active Redis lease before publication."""
    from redis import Redis
    from src.service_layer.store import RedisJobStore

    service = ServiceConfig(
        redis_url=os.environ["SERVICE_TEST_REDIS_URL"],
        namespace=namespace,
        work_root=work_root,
        lease_seconds=3,
        poll_seconds=0.2,
    )
    queue = RedisJobStore(
        Redis.from_url(service.redis_url, decode_responses=True), namespace=namespace
    )

    def pause(*args, **kwargs):
        if queue.get(job_id)["state"] != "running":
            raise RuntimeError("The selected job has not been claimed")
        (Path(work_root) / "entered").write_text(job_id, encoding="utf-8")
        time.sleep(60)
        raise RuntimeError("Expected the fixture to terminate the old worker")

    worker.run_once(queue, service, worker_id="interrupted-worker", runner=pause)


def test_process_kill_preserves_queued_agent_as_indeterminate_without_a_second_execution(
    tmp_path, store
):
    key = "rf_" + "3" * 64
    profile = tmp_path / "unused.json"
    profile.write_text("{}", encoding="utf-8")
    cfg = ServiceConfig(
        settings_path=profile,
        work_root=tmp_path,
        agent_profiles={"fixture": profile},
        api_token="fixture",
        lease_seconds=3,
        poll_seconds=0.2,
    )
    headers = {"Authorization": "Bearer fixture", "Idempotency-Key": key}
    payload = {
        "profile_id": "fixture",
        "description": "controlled interrupted execution",
        "turn_id": "original",
        "conversation_id": "original-chat",
        "repository_repair_profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
    }
    with TestClient(create_app(cfg, store=store)) as http:
        response = http.post(
            "/v1/jobs", headers=headers, json={"kind": "agent", "payload": payload}
        )
        assert response.status_code == 202
        job = response.json()["job"]["id"]
    process = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            "from tests.integration.test_repository_background_repair import parked_worker; import sys; parked_worker(*sys.argv[1:])",
            str(tmp_path),
            store.namespace,
            job,
        ],
        cwd=Path(__file__).resolve().parents[2],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        deadline = time.monotonic() + 45
        while (
            not (tmp_path / "entered").exists()
            and process.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        assert (tmp_path / "entered").read_text(encoding="utf-8") == job
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not store.recover_expired()["agents_indeterminate"]:
        time.sleep(0.1)
    assert not worker.run_once(
        store,
        cfg,
        worker_id="successor",
        runner=lambda *_a, **_k: pytest.fail("duplicate execution"),
    )
    with TestClient(create_app(cfg, store=store)) as reopened:
        result = reopened.get("/v1/repository-job-requests/" + key, headers=headers).json()
    assert (result["state"], result["attempt"], result["id"]) == ("indeterminate", 1, job)
    assert result["error"]["cost_unknown"] is True
