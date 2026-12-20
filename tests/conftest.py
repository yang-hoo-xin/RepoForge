"""Pytest configuration and shared fixtures.

This module contains pytest configuration and fixtures that are shared
across all test modules.
"""

import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.temp_paths import ensure_test_temp_root, make_test_workspace

# Add the project root to the Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("repoforge")
    group.addoption(
        "--test-temp-root",
        action="store",
        default=None,
        help="Short writable root for pytest tmp_path and RepoForge test workspaces.",
    )


def pytest_configure(config: pytest.Config) -> None:
    selected = config.getoption("test_temp_root")
    if selected and not hasattr(config, "workerinput"):
        if getattr(config.option, "basetemp", None) is not None:
            raise pytest.UsageError(
                "--test-temp-root cannot be combined with --basetemp; choose one test root"
            )
        try:
            root = ensure_test_temp_root(selected)
        except RuntimeError as error:
            raise pytest.UsageError(str(error)) from error
        # 为什么要有它：pytest 会重建 basetemp；使用所选根目录下的进程子目录，
        # 避免删除用户选择的共享根，同时不修改全局 TEMP/TMP。
        config.option.basetemp = str(root / f"pytest-{os.getpid()}")


@pytest.fixture
def test_temp_root(pytestconfig: pytest.Config) -> Path:
    """Return the selected root shared by pytest and repository fixtures.

    为什么要有它：一个选择同时覆盖 tmp_path 和自建 tempfile 工作区，
    避免只修复其中一个入口后继续出现环境型失败。
    """
    return ensure_test_temp_root(pytestconfig.getoption("test_temp_root"))


@pytest.fixture
def short_workspace(test_temp_root: Path) -> Iterator[Path]:
    """Provide an opt-in short temporary root for nested artifact/source fixtures.

    为什么要有它：非路径语义测试需要稳定到达被测行为；短根目录避免仓库和
    pytest 节点名耗尽 Windows 路径长度，显式选择保留专门长路径测试的原义。
    """
    workspace = make_test_workspace(test_temp_root, prefix="rqa-")
    try:
        yield workspace
    finally:
        # 为什么要有它：只清理本次创建且未被重定向的目录，保护共享临时目录。
        if workspace.parent != test_temp_root or workspace.resolve() != workspace:
            raise RuntimeError(f"Refusing cleanup of redirected test workspace: {workspace}")
        if workspace.exists():
            shutil.rmtree(workspace)


@pytest.fixture
def project_root() -> Path:
    """Return the project root directory path.

    Returns:
        Path to the project root directory.
    """
    return PROJECT_ROOT


@pytest.fixture
def sample_documents_dir(project_root: Path) -> Path:
    """Return the sample documents directory path.

    Args:
        project_root: The project root directory path.

    Returns:
        Path to the sample documents directory.
    """
    return project_root / "tests" / "fixtures" / "sample_documents"


@pytest.fixture
def config_dir(project_root: Path) -> Path:
    """Return the config directory path.

    Args:
        project_root: The project root directory path.

    Returns:
        Path to the config directory.
    """
    return project_root / "config"
