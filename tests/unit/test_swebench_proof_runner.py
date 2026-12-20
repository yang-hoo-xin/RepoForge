"""Public checks preserve script intent, fixture selection and failure attribution."""
import base64
import subprocess
import time
from pathlib import Path

import pytest

from src.mod_agent.swebench_proof import BRIDGE_NAME, behavior_state, pytest_entry, validate_test
from src.mod_agent.swebench_public_check import run_public_check

TEST = "from arithmetic import double\ndef test_twice(number):\n    assert double(number) == 6"
IMAGE = "sha256:" + "7" * 64
CHECK = {"instance_id": "fixture", "base_commit": "test", "image_id": IMAGE,
         "argv": ["-m", "pytest", "tests/test_existing.py::test_original"]}


@pytest.mark.parametrize("tail", [
    "\ntest_twice(3)", "\nif __name__=='__main__':test_twice(3)",
    "\nassert double(2) == 4", "\ndef test_another(): pass", "\nwrapped=test_twice\nwrapped(3)",
])
def test_explicit_execution_stays_in_script_mode(tail):
    assert pytest_entry(TEST + tail) is None


@pytest.mark.parametrize("anchor", ["../test_other.py", "/test_other.py", "tests/test_missing.py",
                                    "tests/conftest.py", "pkg/arithmetic.py", "tests/test_existing.py::test_name"])
def test_unknown_or_unsafe_test_module_is_rejected_before_dispatch(tmp_path, monkeypatch, anchor):
    root = tmp_path / "public"
    for path in ("tests/test_existing.py", "tests/conftest.py", "pkg/arithmetic.py"):
        (root / path).parent.mkdir(exist_ok=True, parents=True)
        (root / path).write_text("pass", encoding="utf8")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unregistered selection"))
    with pytest.raises(ValueError):
        run_public_check(source_root=root, check=CHECK, reproduction=TEST, test_path=anchor,
                         log=tmp_path/"public.log", deadline=time.monotonic()+30)


def test_only_the_copy_receives_the_fixed_pytest_bridge(tmp_path, monkeypatch):
    root = tmp_path / "public"
    selected = root / "tests/test_existing.py"
    selected.parent.mkdir(parents=True)
    selected.write_text("raise AssertionError('no host import')", encoding="utf8")
    before = {p: p.read_bytes() for p in root.rglob("*.py")}
    copies = []

    def fake(cmd, **kwargs):
        mount = cmd[cmd.index("--mount") + 1]
        snapshot = Path(mount.split("source=", 1)[1].split(",target=")[0])
        assert snapshot != root and (snapshot / "tests" / BRIDGE_NAME).is_file()
        assert (snapshot / "tests/test_existing.py").read_bytes() == selected.read_bytes()
        assert "--pull=never" in cmd and "--network=none" in cmd and "--read-only" in cmd
        assert "65534:65534" in cmd and mount.endswith(",readonly")
        assert cmd[cmd.index("--entrypoint")+1:][:3] == ["python", IMAGE, "-c"]
        assert cmd[-4:-1] == ["/testbed/tests/" + BRIDGE_NAME, "/testbed/tests/test_existing.py", "test_twice"]
        assert base64.b64decode(cmd[-1]).decode() == TEST
        copies.append(snapshot)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    result = run_public_check(source_root=root, check=CHECK, reproduction=TEST,
                              test_path="tests/test_existing.py", log=tmp_path/"public.log", deadline=time.monotonic()+30)
    assert result["assertion"] == "error"
    assert copies and not copies[0].exists()
    assert before == {p: p.read_bytes() for p in root.rglob("*.py")}


def test_switching_fixture_context_cannot_prove_a_fix():
    source = dict(event="reproduction", revision="base", assertion="failed", exit_code=1,
                  status="completed", test_sha256=validate_test(TEST), image_id=IMAGE,
                  test_path="tests/test_existing.py", failed_at="3:4", reached=["3:4"])
    new = dict(source, revision="candidate", assertion="passed", exit_code=0, failed_at=None)
    assert behavior_state([source, new], "base", "candidate") == "passed"
    with pytest.raises(ValueError):
        behavior_state([source, {**new, "test_path": "tests/test_other.py"}], "base", "candidate")
