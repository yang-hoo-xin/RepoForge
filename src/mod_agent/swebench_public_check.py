"""Run a preregistered public test in either arm's isolated Python environment."""

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath
from uuid import uuid4


def validate_public_check(check, instance):
    if not isinstance(check, dict):
        raise ValueError("Expected a public check registration")
    image = check.get("image_id", check.get("image"))
    executable = check.get("python", check.get("executable", "python"))
    if (
        check.get("instance_id") != instance["instance_id"]
        or check.get("base_commit") != instance["base_commit"]
        or not re.fullmatch(r"sha256:[a-f0-9]{64}", str(image))
        or executable not in {"python", "/opt/miniconda3/envs/testbed/bin/python"}
        or not isinstance(check.get("argv"), list)
        or not check["argv"]
        or not all(type(arg) is str and arg and "\x00" not in arg for arg in check["argv"])
    ):
        raise ValueError("Invalid public Python check registration")
    return {**check, "image_id": image, "python": executable}


def _pytest_anchor(root: Path, test_path: str) -> PurePosixPath:
    path = PurePosixPath(test_path)
    target = root / path
    if (path.is_absolute() or path.as_posix() != test_path or ".." in path.parts
            or any(c in test_path for c in ("\\", ":", "\0"))
            or path.suffix != ".py" or path.name == "conftest.py"
            or not (path.name.startswith("test") or path.name.endswith("_test.py")
                    or {"tests", "testing", "test"}.intersection(path.parts[:-1]))
            or not target.is_file() or target.resolve() != target):
        raise ValueError("Expected a public snapshot test module")
    return path


def run_public_check(*, source_root: Path, check: dict, log: Path, deadline: float,
                     reproduction: str | None = None, test_path: str | None = None,
                     example: tuple[str, str] | None = None) -> dict:
    """No Docker socket, host-token environment or evaluator files reach candidate code."""
    check = validate_public_check(check, check)
    root = source_root.resolve(strict=True)
    if not root.is_dir() or "," in str(root) or (root / ".git").exists():
        raise ValueError("Expected an isolated public-only Python workspace")
    if example is not None:
        path, node = example
        anchor = _pytest_anchor(root, path)
        names = node.split("::")
        if (reproduction is not None or test_path is not None or len(names) > 2
                or not all(n.isidentifier() for n in names) or not names[-1].startswith("test")):
            raise ValueError("Expected one public test already selected from source")
        return _execute(root, check, log, deadline,
                        ["-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short",
                         "/testbed/" + str(anchor) + "::" + node], None)
    if reproduction is None:
        return _execute(root, check, log, deadline, check["argv"], None)

    from .swebench_proof import BRIDGE_NAME, pytest_entry, reproduction_argv, validate_test

    validate_test(reproduction)
    entry = pytest_entry(reproduction) if test_path is not None else None
    if not entry:
        return _execute(root, check, log, deadline, reproduction_argv(reproduction), reproduction)
    anchor = _pytest_anchor(root, test_path)
    bridge = anchor.with_name(BRIDGE_NAME)
    # 为什么要有它：桥文件只存在于临时副本，既有用例及其目录下的 fixture 能按原层级解析，真实源码不接收写入。
    with tempfile.TemporaryDirectory(prefix="rf-lite-test-") as tmp:
        isolated = Path(tmp).resolve() / "source"
        if isolated.is_relative_to(root) or "," in str(isolated) or (root / bridge).exists():
            raise ValueError("Cannot create isolated test bridge")
        shutil.copytree(root, isolated, symlinks=True)
        with (isolated / bridge).open("x", encoding="utf-8") as f:
            f.write("import __main__\n__main__.install(globals())\n")
        argv = reproduction_argv(reproduction, bridge="/testbed/" + str(bridge),
                                 selected="/testbed/" + str(anchor), entry=entry)
        return _execute(isolated, check, log, deadline, argv, reproduction)


def _execute(root, check, log, deadline, argv, reproduction):
    remaining = min(150, int(deadline - time.monotonic()))
    if remaining <= 0:
        return {"status": "timeout", "exit_code": None, "public_output_tail": ""}
    name = "rf-lite-" + uuid4().hex
    cmd = [
        "docker",
        "--context",
        "desktop-linux",
        "run",
        "--name",
        name,
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        "65534:65534",
        "--pids-limit",
        "128",
        "--memory",
        "2g",
        "--cpus",
        "2",
        "--tmpfs",
        "/tmp:rw,mode=1777,size=128m",
        "--tmpfs",
        "/root:rw,mode=0700,size=4m",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONPATH=/testbed/src:/testbed",
        "--mount",
        f"type=bind,source={root},target=/testbed,readonly",
        "--mount",
        f"type=bind,source={root},target=/repo,readonly",
        "-w",
        "/testbed",
        "--entrypoint",
        check["python"],
        check["image_id"],
        *argv,
    ]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as stream:
        try:
            rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=remaining).returncode
            status = "unavailable" if rc in (125, 126, 127) else "completed"
        except subprocess.TimeoutExpired:
            # --rm may already have removed the owned container.
            removed = subprocess.run(
                ["docker", "--context", "desktop-linux", "rm", "--force", name],
                capture_output=True,
                timeout=20,
            )
            if removed.returncode and b"No such container" not in removed.stderr:
                raise RuntimeError("Timed-out public check removal is unconfirmed")
            rc, status = None, "timeout"
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 5000), os.SEEK_SET)
        tail = stream.read().decode("utf-8", "replace")
    receipt = {"status": status, "exit_code": rc, "public_output_tail": tail}
    if reproduction is not None:
        from .swebench_proof import observe

        receipt.update(observe(receipt, reproduction))
    return receipt
