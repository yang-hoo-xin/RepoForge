"""Start the official local DSH Web host for one RepoForge repository."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from scripts import dsh_run_request

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "integrations" / "dsh-mod-agent"
DSH_VERSION = "0.1.2-rc.1"
PROVIDER = "repoforge-backend"
PRESET = "repository-chat"
_HOME_RECORD = "repoforge-launcher.json"
_HOME_LOCK = ".repoforge-host.lock"


def _node_executable(explicit: Path | None) -> Path:
    location = explicit or shutil.which("node")
    if location is None:
        raise ValueError("Node.js 24 or later is required. Set --node to its executable.")
    node = Path(location).resolve(strict=True)
    result = subprocess.run([str(node), "--version"], capture_output=True, encoding="utf-8",
                            errors="replace", timeout=5, check=False)
    version = re.fullmatch(r"v(\d+)\.\d+\.\d+(?:[-+].*)?", result.stdout.strip())
    if result.returncode != 0 or version is None or int(version[1]) < 24:
        raise ValueError("Node.js 24 or later is required. Set --node to its executable.")
    return node


def _dsh_cli(package: Path) -> Path:
    manifest = json.loads((package / "package.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or (manifest.get("name"), manifest.get("version")) != (
        "@deepseek-ai/dsh", DSH_VERSION
    ):
        raise ValueError(f"Select the installed @deepseek-ai/dsh {DSH_VERSION} package directory.")
    executable = (package / "lib" / "bin.js").resolve(strict=True)
    if not executable.is_file() or not executable.is_relative_to(package):
        raise ValueError("The selected DSH package does not contain its Web launcher.")
    return executable


def _replace_json(path: Path, value: list[dict] | dict[str, str]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".repoforge-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _repository_patch(*, package: Path, execution_config: Path, model: str, review_registration=None,
                      revision_config=None, run_timeout_seconds=None, background_service=None, session_root=None) -> list[dict]:
    disabled = ("session-title-llm", "session-telemetry-otel", "command-feedback", "goal-round-driver",
                "command-goal", "command-compact", "directory-picker", "ui-settings-models",
                "ui-model-selection", "llm-pi-ai")
    return [
        *({"id": identifier, "disabled": True} for identifier in disabled),
        *([{"id":"session-persistence-jsonl","disabled":True}] if background_service else []),
        {"id": "agent-presets", "config": {
            "includeShippedRoot": False, "includeUserRoot": True, "roots": [], "default": PRESET,
        }},
        {"id": "agent-default-model", "config": {"provider": PROVIDER, "model": model}},
        {"insert": [
            *([{"id":"repoforge-session-persistence","name":(INTEGRATION/"repository-session-persistence"/"index.mjs").as_uri(),
                "config":{"dshPackage":str(package),"root":str(session_root)}}] if background_service else []),
            {"id": "repoforge-directory-picker-host", "name": "@deepseek-ai/dsh-host-directory-picker-browse"},
            {"id": "repoforge-directory-picker-ui", "name": "@deepseek-ai/dsh-client-ui-directory-picker-browse"},
            {"id": "repoforge-backend-provider",
             "name": (INTEGRATION / "repository-backend-provider" / "index.mjs").as_uri(),
             "config": {"dshPackage": str(package), "model": model}},
            {"id": "repoforge-agent", "name": (INTEGRATION / "index.mjs").as_uri(), "config": {
                "pythonExecutable": str(Path(sys.executable).absolute()), "repositoryRoot": str(ROOT),
                "executionConfigPath": str(execution_config), "ordinaryMessages": True, "repositoryOnly": True,
                **({"backgroundService": background_service} if background_service else {}),
                **({"independentReviewRegistration": review_registration} if review_registration else {}),
                **({"revisionExecutionConfig": revision_config} if revision_config else {}),
                **({"runTimeoutMs": run_timeout_seconds * 1000} if run_timeout_seconds is not None else {}),
            }},
        ]},
    ]


@contextmanager
def _dedicated_home(home: Path, target: Path):
    if home == (Path.home() / ".dsh").resolve() or home.is_relative_to(target):
        raise ValueError("Choose a dedicated DSH home outside the repository and default DSH home.")
    home.mkdir(parents=True, exist_ok=True)
    # 为什么要有它：重启时也要核对启动器管理的文件，已有目录映射不能把锁或预设写到会话目录外。
    owned = [home / _HOME_LOCK, home / _HOME_RECORD, home / "repoforge.patch.json"]
    preset = home / ".agent-presets" / PRESET
    owned.extend(preset / name for name in ("preset.yml", "agent.cordis.yml"))
    if any(not file.resolve().is_relative_to(home) for file in owned):
        raise ValueError("A managed RepoForge path resolves outside this DSH home.")
    if not (home / _HOME_RECORD).exists() and any(entry.name != _HOME_LOCK for entry in home.iterdir()):
        raise ValueError("Choose an empty directory or an existing RepoForge DSH home.")
    # 为什么要有它：同一份会话资料在宿主运行时只由一个启动进程持有，系统随进程退出释放文件锁。
    with (home / _HOME_LOCK).open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("This DSH home is already in use by a RepoForge host.") from error
        yield


def _prepare_home(home: Path, *, target: Path, execution_config: Path, patch: list[dict]) -> Path:
    record = home / _HOME_RECORD
    identity = {"schema": "repoforge-dsh-home.v1", "execution_config": str(execution_config), "target": str(target)}
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != identity:
            raise ValueError("This DSH home is bound to a different execution configuration or repository.")
    else:
        # 为什么要有它：重启保留同一会话目录，另一个仓库不能接管已有会话。
        _replace_json(record, identity)

    preset = home / ".agent-presets" / PRESET
    preset.mkdir(parents=True, exist_ok=True)
    for name in ("preset.yml", "agent.cordis.yml"):
        destination = preset / name
        payload = (INTEGRATION / "presets" / PRESET / name).read_bytes()
        if not destination.exists():
            with destination.open("xb") as stream:
                stream.write(payload)
        elif destination.read_bytes().replace(b"\r\n", b"\n") != payload.replace(b"\r\n", b"\n"):
            raise ValueError("The RepoForge Agent preset in this DSH home changed.")

    overlay = home / "repoforge.patch.json"
    _replace_json(overlay, patch)
    return overlay


def start(*, execution_config: Path, dsh_package: Path, home: Path, node: Path | None,
          port: int, no_open: bool, review_registration: Path | None = None, revision_config: Path | None = None,
          run_timeout_seconds: int | None = None, background_service_url: str | None = None,
          background_profile: str | None = None) -> int:
    if bool(background_service_url) != bool(background_profile):
        raise ValueError("Choose both a local background service URL and its registered repository profile")
    if background_service_url:
        from urllib.parse import urlsplit
        parsed = urlsplit(background_service_url)
        if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.username or parsed.password
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", background_profile)):
            raise ValueError("Choose a loopback background service and a registered profile ID")
    if not 1 <= port <= 65535:
        raise ValueError("The loopback port must be between 1 and 65535.")
    if run_timeout_seconds is not None and not 1 <= run_timeout_seconds <= 3600:
        raise ValueError("The host run timeout must be between 1 and 3600 seconds.")
    execution_config = execution_config.resolve(strict=True)
    _, profile = dsh_run_request.validate_product_profile(execution_config=str(execution_config),
        description="Repository chat startup", allow_goal_selection=True)
    if not (profile.local_ollama and profile.repository_profile
            and profile.technical_executor == "task_agent" and profile.task_agent_protocol == "v2"):
        raise ValueError("Repository chat requires a local-model Repository Task Agent v2 execution configuration.")
    target = Path(profile.target_project).resolve(strict=True)
    if not target.is_dir():
        raise ValueError("The configured target project must be a repository directory.")

    package = dsh_package.resolve(strict=True)
    cli = _dsh_cli(package)
    executable = _node_executable(node)
    home = home.resolve()
    patch = _repository_patch(package=package, execution_config=execution_config, model=profile.ollama_model,
        review_registration=dsh_run_request._file_ref(review_registration.resolve(strict=True)) if review_registration else None,
        revision_config=dsh_run_request._file_ref(revision_config.resolve(strict=True)) if revision_config else None,
        run_timeout_seconds=run_timeout_seconds,
        background_service={"url":background_service_url, "profileId":background_profile} if background_service_url else None,
        session_root=home/"sessions")
    environment = {**os.environ, "DSH_HOME": str(home), "DSH_TELEMETRY_MODE": "OFF"}
    with _dedicated_home(home, target):
        overlay = _prepare_home(home, target=target, execution_config=execution_config, patch=patch)
        # 为什么要有它：前台宿主使用真正的仓库 cwd 和独立会话目录，执行配置及模型权限仍由原后端读取。
        arguments = [str(executable), str(cli), "--profile", "web", "--patch", str(overlay),
                     "--host", "127.0.0.1", "--port", str(port)]
        if no_open:
            arguments.append("--no-open")
        return subprocess.run(arguments, cwd=target, env=environment, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-config", required=True, type=Path, help="Existing RepoForge execution configuration")
    parser.add_argument("--dsh-package", required=True, type=Path, help=f"Installed @deepseek-ai/dsh {DSH_VERSION} directory")
    parser.add_argument("--home", required=True, type=Path, help="Dedicated persistent DSH home")
    parser.add_argument("--node", type=Path, help="Node.js 24+ executable; default is the node on PATH")
    parser.add_argument("--port", type=int, default=3087, help="Loopback port (default: 3087)")
    parser.add_argument("--no-open", action="store_true", help="Skip opening the default browser")
    parser.add_argument("--review-registration", type=Path, help="Host-selected external acceptance report registration")
    parser.add_argument("--revision-config", type=Path, help="Optional resource configuration for explicit revisions in this chat")
    parser.add_argument("--background-service-url", help="Local RepoForge HTTP service, e.g. http://127.0.0.1:8080")
    parser.add_argument("--background-profile", help="Service profile registered for this exact execution configuration")
    parser.add_argument("--run-timeout-seconds", type=int, help="Optional host deadline for a dispatched request (1–3600 seconds)")
    try:
        return start(**vars(parser.parse_args(argv)))
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"RepoForge chat startup failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
