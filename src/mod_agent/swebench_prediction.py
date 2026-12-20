"""Export a validated Task Agent candidate for the SWE-bench Lite harness."""
from __future__ import annotations

import hashlib
import json
import os
import re
from difflib import unified_diff
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.mod_agent.swebench_snapshot import public_instance_identity
from src.mod_agent.task_agent_v2_state import TaskAgentV2State, _no_links


def _git_path(path: str) -> str:
    """Quote unusual path bytes according to Git's C-style patch syntax."""
    if all("!" <= char <= "~" and char not in {'"', "\\"} for char in path):
        return path
    return '"' + "".join(
        chr(byte) if 32 <= byte < 127 and byte not in (34, 92) else f"\\{byte:03o}"
        for byte in path.encode("utf-8")
    ) + '"'


def _candidate_patch(changes: list[dict]) -> str:
    chunks = []
    for change in changes:
        path = change["path"]
        before, after = _git_path(f"a/{path}"), _git_path(f"b/{path}")
        chunks.append(f"diff --git {before} {after}\n")
        # Git splits on LF only. Preserve CR, BOMs and the missing-newline marker.
        for line in unified_diff(
            StringIO(change["before_text"], newline="\n").readlines(),
            StringIO(change["after_text"], newline="\n").readlines(),
            fromfile=before,
            tofile=after,
        ):
            chunks.append(line)
            if not line.endswith("\n"):
                chunks.append("\n\\ No newline at end of file\n")
    return "".join(chunks)


def export_prediction(store: Path, contract_ref: str, candidate_ref: str,
                      model_name: str, output: Path) -> dict:
    """Write one new .jsonl and return the matching one-instance evaluation command."""
    output = Path(output).absolute()
    if output.suffix != ".jsonl":
        raise ValueError("SWE-bench predictions require a .jsonl output path")
    _no_links(output)
    if output.exists():
        raise FileExistsError(f"Prediction output already exists: {output}")
    if not isinstance(model_name, str) or not re.fullmatch(
        r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)*", model_name
    ):
        raise ValueError("model_name must be a model identifier such as org/model")

    state = TaskAgentV2State(store, contract_ref)
    binding = state.contract.get("swebench_instance")
    if not isinstance(binding, dict):
        raise ValueError("the contract requires a SWE-bench Lite instance")
    instance = public_instance_identity(binding, binding.get("split"))
    instance_id = instance["instance_id"]
    if state.contract["task_id"] != instance_id:
        raise ValueError("candidate task differs from its SWE-bench Lite instance")

    changes = state.changes_from_baseline(candidate_ref)
    if not changes:
        raise ValueError("candidate has no changes from its base snapshot")
    prediction = {"instance_id": instance_id, "model_name_or_path": model_name,
                  "model_patch": _candidate_patch(changes)}
    raw = (json.dumps(prediction, ensure_ascii=True) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=output.parent, delete=False)
    try:
        with temporary:
            temporary.write(raw)
        # Both operations publish a complete file and fail if another export won.
        if os.name == "nt":
            os.rename(temporary.name, output)
        else:
            os.link(temporary.name, output)
    finally:
        Path(temporary.name).unlink(missing_ok=True)

    digest = hashlib.sha256(raw).hexdigest()
    run_id = f"repoforge-{Path(candidate_ref).stem[:12]}-{digest[:12]}"
    return {
        **instance, "output": str(output), "contract_ref": contract_ref, "candidate_ref": candidate_ref,
        "sha256": digest,
        "harness_argv": [
            "python", "-m", "swebench.harness.run_evaluation", "--dataset_name", "SWE-bench/SWE-bench_Lite",
            "--split", instance["split"], "--predictions_path", str(output), "--instance_ids", instance_id,
            "--max_workers", "1", "--run_id", run_id,
        ],
    }
