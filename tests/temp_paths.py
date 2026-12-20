"""Shared path policy for pytest-owned and preserved test workspaces."""

import tempfile
from pathlib import Path


def ensure_test_temp_root(selected: str | Path | None = None) -> Path:
    """Resolve and verify the root selected for this pytest process.

    为什么要有它：Windows 受限系统临时目录和长工作树路径会掩盖被测行为，
    因此测试需要一个显式可选且在启动时验证写权限的短根目录。
    """
    root = Path(selected).expanduser() if selected else Path(tempfile.gettempdir())
    root = root.resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".repoforge-write-", dir=root):
            pass
    except OSError as error:
        raise RuntimeError(f"Test temporary root is not writable: {root}") from error
    return root


def make_test_workspace(root: Path, *, prefix: str) -> Path:
    """Create a short workspace below the already validated test root.

    为什么要有它：自建 tempfile 工作区必须与 pytest 的短根选择一致，
    同时由各 fixture 保留原有的清理或证据保留语义。
    """
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root)).resolve()
