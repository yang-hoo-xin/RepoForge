"""The selected short test root covers both temporary-path entry points.

为什么要有它：pytest tmp_path 与保留型 repository_workspace 必须服从同一选择，
否则 Windows 权限或路径长度故障仍会被误报为产品回归。
"""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_csharp_repository_product_entry import (
    repository_workspace as repository_workspace,
)


def test_selected_root_covers_pytest_and_preserved_workspaces(
    test_temp_root: Path,
    tmp_path: Path,
    repository_workspace: Path,
) -> None:
    assert tmp_path.is_relative_to(test_temp_root)
    assert repository_workspace.is_relative_to(test_temp_root)


def test_selected_root_rejects_a_conflicting_pytest_basetemp(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "--test-temp-root",
            str(tmp_path / "selected"),
            "--basetemp",
            str(tmp_path / "conflict"),
            str(Path(__file__).resolve()),
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "cannot be combined with --basetemp" in result.stderr
