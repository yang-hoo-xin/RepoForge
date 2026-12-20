"""Import the public issue and committed text files of one SWE-bench Lite instance."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath, PureWindowsPath

from src.mod_agent.task_agent_v2_state import (
    BOUNDED_READ_WINDOWS,
    FILE_NAME_NAVIGATION,
    TaskAgentV2State,
    _no_links,
    is_public_snapshot_path,
    save_v2_artifact,
)


def public_instance_identity(row: dict, split: str) -> dict[str, str]:
    if not isinstance(row, dict) or not all(isinstance(row.get(key), str)
                                            for key in ("instance_id", "repo", "base_commit")):
        raise ValueError("Expected a single instance with instance_id, repo and base_commit")
    repo = row["repo"]
    slug = repo.replace("/", "__")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[\w.-]+", repo, re.ASCII) or not re.fullmatch(
        re.escape(slug) + r"-[0-9]+", row["instance_id"]
    ):
        raise ValueError("The SWE-bench instance_id must match the owner/repository and issue number")
    commit = row["base_commit"]
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError("base_commit must be a full Git commit SHA-1")
    if split not in ("test", "dev"):
        raise ValueError("SWE-bench Lite split must be test or dev")
    return {"instance_id": row["instance_id"], "repo": repo, "base_commit": commit.lower(), "split": split}


def _regular_files(tree: bytes):
    """Yield public regular blobs with unambiguous portable names."""
    names = {}
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        if mode not in (b"100644", b"100755") or kind != b"blob":
            continue
        name = raw_path.decode("utf-8")
        path = PurePosixPath(name)
        if not is_public_snapshot_path(path):
            continue
        if (not path.parts or name != path.as_posix() or path.is_absolute()
                or re.search(r'[\x00-\x1f\\:*?"<>|]', name)
                or any(part == ".." or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                       for part in path.parts)):
            raise ValueError(f"Unsupported Git tree path: {name!r}")
        for prefix in (*path.parents, path):
            key = prefix.as_posix().casefold()
            if names.setdefault(key, prefix) != prefix:
                raise ValueError(f"Case-insensitive Git tree path collision: {name!r}")
        yield path, oid


def _materialize(repository: Path, commit: str, source: Path) -> list[str]:
    # 为什么要有它：直接读 Git 对象可避开工作区、替换引用及 checkout 内容过滤器。
    git = ["git", "--no-replace-objects", "-C", str(repository)]
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    try:
        kind = subprocess.check_output([*git, "cat-file", "-t", commit], env=env, stderr=subprocess.PIPE)
        if kind.strip() != b"commit":
            raise ValueError("base_commit must identify a commit object")
        tree = subprocess.check_output(
            [*git, "ls-tree", "--full-tree", "-r", "-z", commit], env=env, stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError("Cannot read base_commit from the supplied local Git repository") from exc

    editable = []
    source.mkdir()
    with subprocess.Popen([*git, "cat-file", "--batch"], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as blobs:
        for path, oid in _regular_files(tree):
            blobs.stdin.write(oid + b"\n")
            blobs.stdin.flush()
            header = blobs.stdout.readline().split()
            if len(header) != 3 or header[:2] != [oid, b"blob"] or not header[2].isdigit():
                raise ValueError(f"Cannot read committed blob for {path}")
            size = int(header[2])
            raw = blobs.stdout.read(size)
            if len(raw) != size or blobs.stdout.read(1) != b"\n":
                raise ValueError(f"Incomplete committed blob for {path}")
            if b"\0" in raw:
                continue
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            target = source / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.parent.resolve(strict=True) != target.parent:
                raise ValueError(f"Git tree path aliases another directory: {path}")
            with target.open("xb") as handle:
                handle.write(raw)
            if path.suffix == ".py":
                editable.append(path.as_posix())
        blobs.stdin.close()
        if blobs.wait() != 0:
            raise ValueError("Git failed to read the complete snapshot")
    if not editable:
        raise ValueError("The selected commit contains no public UTF-8 Python files")
    return editable


def prepare_snapshot(instance: Path, repository: Path, output: Path, *, split: str = "test") -> dict:
    """Create an isolated source root and a v2 contract from the selected commit."""
    row = json.loads(Path(instance).read_text(encoding="utf-8-sig"))
    identity = public_instance_identity(row, split)
    problem = row.get("problem_statement")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("Expected a nonempty problem_statement")
    repository = Path(repository).resolve(strict=True)
    _no_links(Path(output).absolute())
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    created = output.stat()
    store = output / "store"
    source = output / "source"
    try:
        paths = _materialize(repository, identity["base_commit"], source)
        authority = save_v2_artifact(store, "authority", {
            "scope": "file", "operation": "modify_existing", "allowed_edit_paths": paths,
            "read_roots": {"target": str(source)}, "origin": "swebench_lite_snapshot_import",
        })
        state = TaskAgentV2State.create(
            store_root=store, target_root=source, task_id=identity["instance_id"], authority_ref=authority,
            allowed_edit_paths=paths, task_requirements={"original_request": problem},
            contract_fields={"swebench_instance": identity, "source_navigation": FILE_NAME_NAVIGATION,
                             "read_paging": BOUNDED_READ_WINDOWS},
        )
    except BaseException:
        _no_links(output)
        if not os.path.samestat(output.stat(), created):
            raise RuntimeError(f"Refusing to clean up a replaced snapshot directory: {output}")
        shutil.rmtree(output)
        raise
    return {"instance_id": identity["instance_id"], "problem_statement": problem, "contract_ref": state.contract_ref,
            "store_root": str(store), "source_root": str(source)}
