"""Persistent, file-scoped task execution state independent of a technical plan.

为什么要有它：技术计划可以改变，授权、源码身份和执行原件仍须独立核验。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from bisect import bisect_right
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

SOURCE_READ_DEFAULT_LIMIT = 2000
SOURCE_READ_MAX_LIMIT = 8000
SOURCE_READ_DEFAULT_LINES = 40
SOURCE_READ_POSITION_FIELDS = ("start_line", "line_count", "offset_chars", "limit_chars", "offset", "limit")
FILE_NAME_NAVIGATION = "file_names_v1"
BOUNDED_READ_WINDOWS = "bounded_read_windows_v1"



def line_ending_style(text):
    """Classify actual line separators, leaving literal escape sequences untouched."""
    remaining = text.replace("\r\n", "")
    if "\r" in remaining or "\r\n" in text and "\n" in remaining:
        return "mixed"
    return "crlf" if "\r\n" in text else "lf" if "\n" in text else None


def normalize_line_endings(text, style):
    normalized = text.replace("\r\n", "\n")
    return normalized.replace("\n", "\r\n") if style == "crlf" else normalized


class TaskAgentV2StateError(ValueError):
    def __init__(self, code: str, *, argument_errors: tuple[str, ...] = (),
                 ambiguous_edit: tuple[int, int, int] | None = None):
        super().__init__(code)
        self.argument_errors = argument_errors
        self.ambiguous_edit = ambiguous_edit

    @property
    def code(self) -> str:
        return str(self)


def resolve_source_read_window(content: str, *, start_line=None, line_count=None,
                               offset_chars=None, limit_chars=None, offset=None, limit=None):
    """Resolve one coordinate family without changing the caller's arguments.

    为什么要有它：行号和字符偏移必须有明确单位；返回窗口与后续读取位置都依据实际文本，不能扩大编辑前像。
    """
    line_mode = start_line is not None or line_count is not None
    char_mode = offset_chars is not None or limit_chars is not None
    legacy_mode = offset is not None or limit is not None
    if sum((line_mode, char_mode, legacy_mode)) > 1:
        raise TaskAgentV2StateError("invalid_source_read_window")
    lines = content.splitlines(keepends=True)
    boundaries = [0]
    for line in lines:
        boundaries.append(boundaries[-1] + len(line))
    starts = boundaries[:-1]
    if line_mode:
        start_line = 1 if start_line is None else start_line
        line_count = SOURCE_READ_DEFAULT_LINES if line_count is None else line_count
        if (type(start_line) is not int or type(line_count) is not int
                or not 1 <= start_line <= len(lines) + 1 or line_count < 1):
            raise TaskAgentV2StateError("invalid_source_read_window")
        begin = boundaries[start_line - 1]
        end = min(boundaries[min(len(lines), start_line - 1 + line_count)], begin + SOURCE_READ_MAX_LIMIT)
        page_limit = SOURCE_READ_MAX_LIMIT
    else:
        begin = offset_chars if char_mode else offset
        page_limit = limit_chars if char_mode else limit
        begin = 0 if begin is None else begin
        page_limit = SOURCE_READ_DEFAULT_LIMIT if page_limit is None else page_limit
        if (type(begin) is not int or type(page_limit) is not int or not 0 <= begin <= len(content)
                or not 1 <= page_limit <= SOURCE_READ_MAX_LIMIT):
            raise TaskAgentV2StateError("invalid_source_read_window")
        end = min(len(content), begin + page_limit)
    first_line = bisect_right(starts, begin) if starts else 1
    column = begin - starts[first_line - 1] if starts else 0
    if begin == len(content) and (not lines or lines[-1].endswith(("\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"))):
        first_line, column = len(lines) + 1, 0
    next_position = None
    if end < len(content):
        if line_mode and end in starts:
            next_position = {"start_line": bisect_right(starts, end), "line_count": line_count}
        else:
            next_position = {"offset_chars": end, "limit_chars": page_limit}
    return {"offset": begin, "end": end, "total_lines": len(lines), "next_position": next_position,
        "line_window": {"start_line": first_line, "end_line": bisect_right(starts, end - 1) if end > begin else None,
            "start_column_chars": column, "ends_mid_line": end < len(content) and end not in starts}}


def _bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash(value: Any) -> str:
    return hashlib.sha256(_bytes(value)).hexdigest()


def _text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _casefold_match_offset(text: str, query: str) -> int:
    folded_index = text.casefold().find(query.casefold())
    if folded_index < 0:
        return -1
    folded_offset = 0
    for index, character in enumerate(text):
        folded_offset += len(character.casefold())
        if folded_offset > folded_index:
            return index
    return len(text)


def _path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise TaskAgentV2StateError("invalid_path")
    p = PurePosixPath(value)
    if p.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise TaskAgentV2StateError("invalid_path")
    return p.as_posix()


def _search_prefix(value: str) -> str:
    # 为什么要有它：搜索目录可带一个末尾斜杠，规范化只收窄搜索表达，不改变实际读取路径或绕过路径校验。
    return _path(value.removesuffix("/") if isinstance(value, str) else value)


def is_public_snapshot_path(path: PurePosixPath) -> bool:
    excluded = {".git", ".env", "bin", "obj", ".venv", "__pycache__", ".aws", ".ssh",
                ".codex", "credentials", ".idea", ".vs", "testresults"}
    return all(part.casefold() not in excluded and not part.casefold().startswith(".env.")
               for part in path.parts)


def _named_paths(files, query):
    """Look up explicit filenames in the selected snapshot, including filenames in a question."""
    if "." not in query:
        return []
    normalized = query.strip().replace("\\", "/").casefold()
    tokens = set(re.findall(r"[\w./-]+", normalized))
    tokens.add(normalized.strip("'\"\x60"))
    names = {token for token in tokens if "." in token and "/" not in token}
    paths = {token.removeprefix("./") for token in tokens if "/" in token}
    return sorted(path for path in files
                  if path.casefold() in paths or path.rsplit("/", 1)[-1].casefold() in names)


def _no_links(path: Path) -> None:
    for part in (path, *path.parents):
        if part.is_symlink():
            raise TaskAgentV2StateError("linked_path_not_supported")
        try:
            attributes = part.lstat()
        except FileNotFoundError:
            continue
        if getattr(attributes, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024):
            raise TaskAgentV2StateError("linked_path_not_supported")


def save_v2_artifact(store_root: str | Path, kind: str, payload: Mapping[str, Any]) -> str:
    _no_links(Path(store_root).absolute())
    obj = object.__new__(TaskAgentV2State)
    obj.store_root = Path(store_root).resolve()
    obj.root = obj.store_root / "v2"
    return obj.save(kind, payload)


def load_v2_artifact(store_root: str | Path, ref: str) -> dict[str, Any]:
    _no_links(Path(store_root).absolute())
    obj = object.__new__(TaskAgentV2State)
    obj.store_root = Path(store_root).resolve()
    obj.root = obj.store_root / "v2"
    return obj.load(ref)


class TaskAgentV2State:
    """Host-created contract plus immutable records and a CAS-controlled head.

    为什么要有它：重复操作不能重新执行，未确认操作必须留给恢复处理。
    """

    def __init__(self, store_root: str | Path, contract_ref: str):
        _no_links(Path(store_root).absolute())
        self.store_root = Path(store_root).resolve()
        self.root = self.store_root / "v2"
        self.contract_ref = contract_ref
        self.contract = self.load(contract_ref)
        if self.contract.get("schema") != "task-agent-contract.v2":
            raise TaskAgentV2StateError("invalid_contract")
        self.head_path = self.root / "heads" / (_hash(contract_ref) + ".json")
        authority = self.load(self.contract["authority_ref"])
        if (authority.get("schema") != "task-agent-authority.v2" or authority.get("scope") != "file"
                or authority.get("operation") != "modify_existing" or not isinstance(authority.get("allowed_edit_paths"), list)
                or not isinstance(authority.get("read_roots"), dict) or self.contract.get("scope") != "file"
                or self.contract.get("operation") != "modify_existing"
                or self.contract.get("delivery_goal") == "explain" and self.contract["allowed_edit_paths"]
                or not set(self.contract["allowed_edit_paths"]).issubset(authority["allowed_edit_paths"])
                or set(self.contract["read_roots"]) != set(authority["read_roots"])):
            raise TaskAgentV2StateError("invalid_contract_authority")
        for root_id, snapshot_ref in self.contract["read_roots"].items():
            snapshot = self.load(snapshot_ref)
            if (snapshot.get("schema") != "task-agent-source-snapshot.v2" or snapshot.get("root_id") != root_id
                    or Path(snapshot["source_root"]).resolve() != Path(authority["read_roots"][root_id]).resolve()
                    or any(_text_hash(row["text"]) != row["sha256"] for row in snapshot["files"].values())):
                raise TaskAgentV2StateError("invalid_source_snapshot")
        if self.contract["baseline_manifest_ref"] != self.contract["read_roots"].get("target"):
            raise TaskAgentV2StateError("invalid_baseline_snapshot")

    @classmethod
    def create(cls, store_root: str | Path, task_id: str, target_root: str | Path,
               read_roots: Mapping[str, str | Path] | None = None,
               allowed_edit_paths: tuple[str, ...] | list[str] = (), authority_ref: str = "",
               task_requirements: Any = (), scope: str = "file",
               contract_fields: Mapping[str, Any] | None = None) -> TaskAgentV2State:
        if scope != "file":
            raise TaskAgentV2StateError("unsupported_scope")
        obj = object.__new__(cls)
        _no_links(Path(store_root).absolute())
        obj.store_root = Path(store_root).resolve()
        obj.root = obj.store_root / "v2"
        obj.root.mkdir(parents=True, exist_ok=True)
        if not authority_ref:
            raise TaskAgentV2StateError("authority_required")
        authority = obj.load(authority_ref)
        if authority.get("scope") != "file":
            raise TaskAgentV2StateError("unsupported_scope")
        if (authority.get("schema") != "task-agent-authority.v2" or authority.get("operation") != "modify_existing"
                or not isinstance(authority.get("allowed_edit_paths"), list) or not isinstance(authority.get("read_roots"), dict)):
            raise TaskAgentV2StateError("invalid_authority")
        paths = sorted({_path(p) for p in allowed_edit_paths})
        if not set(paths).issubset(authority["allowed_edit_paths"]) or (
                (contract_fields or {}).get("delivery_goal") == "explain" and paths):
            raise TaskAgentV2StateError("authority_scope_mismatch")
        roots = {**dict(read_roots or {}), "target": target_root}
        if set(roots) != set(authority["read_roots"]) or any(
                Path(roots[key]).resolve() != Path(authority["read_roots"][key]).resolve() for key in roots):
            raise TaskAgentV2StateError("authority_read_scope_mismatch")
        snapshots = {}
        for root_id, directory in roots.items():
            if not re.fullmatch(r"[A-Za-z0-9_-]+", root_id):
                raise TaskAgentV2StateError("invalid_root_id")
            _no_links(Path(directory).absolute())
            source_root = Path(directory).resolve(strict=True)
            files = {}
            for item in sorted(source_root.rglob("*")):
                rel = item.relative_to(source_root).as_posix()
                if not is_public_snapshot_path(PurePosixPath(rel)):
                    continue
                _no_links(item)
                if not item.is_file():
                    continue
                if not item.resolve().is_relative_to(source_root):
                    raise TaskAgentV2StateError("source_outside_root")
                try:
                    text = item.read_bytes().decode("utf-8")
                except UnicodeDecodeError:
                    continue
                files[rel] = {"text": text, "sha256": _text_hash(text)}
            snapshots[root_id] = obj.save("snapshot", {"schema": "task-agent-source-snapshot.v2",
                "root_id": root_id, "source_root": str(source_root), "files": files})
        baseline = obj.load(snapshots["target"])
        if not set(paths).issubset(baseline["files"]):
            raise TaskAgentV2StateError("authorized_file_missing_or_not_utf8")
        fields = dict(contract_fields or {})
        reserved = {"schema", "task_id", "authority_ref", "baseline_manifest_ref", "allowed_edit_paths", "read_roots", "scope", "operation", "task_requirements"}
        if reserved.intersection(fields):
            raise TaskAgentV2StateError("reserved_contract_field")
        contract = {**fields, "schema": "task-agent-contract.v2", "task_id": task_id,
            "authority_ref": authority_ref, "baseline_manifest_ref": snapshots["target"],
            "allowed_edit_paths": paths, "read_roots": snapshots, "scope": "file",
            "operation": "modify_existing", "task_requirements": task_requirements}
        ref = obj.save("contract", contract)
        obj = cls(store_root, ref)
        registry = obj.save("registry", {"schema": "task-agent-binding-registry.v2", "contract_ref": ref, "bindings": {}})
        obj.head_path.parent.mkdir(parents=True, exist_ok=True)
        initial = {"contract_ref": ref, "registry_ref": registry, "current_revision_ref": snapshots["target"],
            "plan_ref": None, "operations": {}, "resources": {}, "sequence": 0, "event_ref": None}
        try:
            with obj.head_path.open("xb") as handle:
                handle.write(_bytes(initial))
        except FileExistsError:
            raise TaskAgentV2StateError("task_already_exists") from None
        return obj

    def save(self, kind: str, payload: Mapping[str, Any]) -> str:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", kind):
            raise TaskAgentV2StateError("invalid_artifact_kind")
        data = dict(payload)
        data.setdefault("schema", f"task-agent-{kind}.v2")
        raw = _bytes(data)
        digest = hashlib.sha256(raw).hexdigest()
        path = self.root / kind / (digest + ".json")
        _no_links(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as handle:
                handle.write(raw)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise TaskAgentV2StateError("artifact_corrupted") from None
        return path.relative_to(self.store_root).as_posix()

    def load(self, ref: str) -> dict[str, Any]:
        if not isinstance(ref, str) or not re.fullmatch(r"v2/[a-z][a-z0-9_-]*/[0-9a-f]{64}\.json", ref):
            raise TaskAgentV2StateError("invalid_artifact_ref")
        path = self.store_root / ref
        _no_links(path)
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise TaskAgentV2StateError("invalid_artifact_path")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != path.stem:
            raise TaskAgentV2StateError("artifact_hash_mismatch")
        data = json.loads(raw)
        if not isinstance(data, dict) or not str(data.get("schema", "")).endswith(".v2"):
            raise TaskAgentV2StateError("invalid_artifact_schema")
        return data

    @property
    def head(self) -> dict[str, Any]:
        _no_links(self.head_path)
        data = json.loads(self.head_path.read_bytes())
        if data["contract_ref"] != self.contract_ref:
            raise TaskAgentV2StateError("head_contract_mismatch")
        return data

    @property
    def registry_ref(self) -> str:
        return self.head["registry_ref"]

    @property
    def current_revision_ref(self) -> str:
        return self.head["current_revision_ref"]

    @property
    def current_candidate_ref(self) -> str | None:
        # 为什么要有它：源码基线可供读取和编辑，但只有已验证的候选产物才能进入检查与交接。
        reference = self.current_revision_ref
        if reference == self.contract["baseline_manifest_ref"]:
            return None
        self.validate_candidate(reference)
        return reference

    def validate_registry(self, registry_ref: str) -> dict[str, Any]:
        registry = self.load(registry_ref)
        if registry.get("schema") != "task-agent-binding-registry.v2" or registry.get("contract_ref") != self.contract_ref:
            raise TaskAgentV2StateError("registry_contract_mismatch")
        baseline = self.load(self.contract["baseline_manifest_ref"])["files"]
        for binding_id, binding in registry["bindings"].items():
            path = binding.get("canonical_path")
            if (path not in self.contract["allowed_edit_paths"] or binding.get("authority_ref") != self.contract["authority_ref"]
                    or binding.get("scope") != "file" or binding.get("operation") != "modify_existing"
                    or binding.get("baseline_manifest_ref") != self.contract["baseline_manifest_ref"]
                    or binding.get("baseline_file_sha256") != baseline[path]["sha256"]
                    or binding.get("binding_id") != binding_id
                    or binding_id != "file-" + _hash({k: v for k, v in binding.items() if k != "binding_id"})):
                raise TaskAgentV2StateError("invalid_binding_authority")
        return registry

    def _write_head(self, head: dict[str, Any]) -> None:
        temp = self.head_path.with_name(uuid4().hex + ".tmp")
        _no_links(temp)
        with temp.open("xb") as handle:
            handle.write(_bytes(head))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, self.head_path)

    @contextmanager
    def _transaction(self, operation_id: str, request: dict[str, Any]):
        lock = self.head_path.with_suffix(".lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise TaskAgentV2StateError("operation_in_progress_or_unknown") from None
        os.close(fd)
        try:
            head = self.head
            if head.get("pending_operation"):
                raise TaskAgentV2StateError("operation_outcome_unknown")
            identity = _hash(request)
            existing = head["operations"].get(operation_id)
            if existing:
                if existing["request_hash"] != identity:
                    raise TaskAgentV2StateError("operation_identity_conflict")
                yield head, existing["result"], True
                return
            result: dict[str, Any] = {}
            pending = self.save("intent", {"schema": "task-agent-operation-intent.v2", "contract_ref": self.contract_ref,
                "operation_id": operation_id, "request_hash": identity, "request": request, "previous_event_ref": head["event_ref"]})
            head["pending_operation"] = pending
            self._write_head(head)
            try:
                yield head, result, False
            except TaskAgentV2StateError:
                previous = self.head
                previous.pop("pending_operation", None)
                self._write_head(previous)
                raise
            head["operations"][operation_id] = {"request_hash": identity, "result": result}
            head["sequence"] += 1
            event = self.save("operation", {"schema": "task-agent-operation.v2", "contract_ref": self.contract_ref,
                "operation_id": operation_id, "request_hash": identity, "request": request, "result": result,
                "previous_event_ref": head["event_ref"], "sequence": head["sequence"], "resources": head["resources"]})
            head["event_ref"] = event
            head.pop("pending_operation", None)
            self._write_head(head)
        finally:
            lock.unlink(missing_ok=True)

    def read_source(self, parent_revision_ref: str, path: str, root_id: str = "target", *,
                    offset: int | None = None, limit: int | None = None, start_line: int | None = None,
                    line_count: int | None = None, offset_chars: int | None = None, limit_chars: int | None = None,
                    fits_page=None) -> dict[str, Any]:
        coordinates = {"offset": offset, "limit": limit, "start_line": start_line, "line_count": line_count,
            "offset_chars": offset_chars, "limit_chars": limit_chars}
        self.validate_read_request(parent_revision_ref, path=path, root_id=root_id, **coordinates)
        path = _path(path)
        if root_id not in self.contract["read_roots"]:
            raise TaskAgentV2StateError("read_root_denied")
        if root_id == "target":
            revision = self._revision(parent_revision_ref)
            files = self.materialize(revision)
        else:
            if parent_revision_ref not in ("baseline", self.contract["read_roots"][root_id]):
                raise TaskAgentV2StateError("dependency_revision_mismatch")
            revision = self.contract["read_roots"][root_id]
            files = {p: row["text"] for p, row in self.load(revision)["files"].items()}
        if path not in files:
            raise TaskAgentV2StateError("source_not_in_snapshot")
        data = {"schema": "task-agent-source-view.v2", "contract_ref": self.contract_ref,
            "root_id": root_id, "parent_revision_ref": revision, "path": path,
            "file_sha256": _text_hash(files[path]), "text": files[path]}
        content = files[path]
        selected = resolve_source_read_window(content, **coordinates)
        begin = selected["offset"]
        # 为什么要有它：测量时用等长度的引用，只将最终返回的实际字符窗口固化为可引用的源码读取。
        def project(position):
            end = position["end"]
            return {**data, "read_window": {"offset": begin, "end": end},
                "source_view_ref": "v2/source-view/" + "0" * 64 + ".json", "text": content[begin:end],
                "text_scope": "read_window", "offset": begin, "next_offset": end if end < len(content) else None,
                "read_window_chars": {"offset_chars": begin, "end_chars": end}, "line_window": position["line_window"],
                "next_read": {"parent_revision_ref": revision, "path": path, "root_id": root_id, **position["next_position"]}
                    if position["next_position"] is not None else None,
                "total_chars": len(content), "total_lines": position["total_lines"],
                "start_line": position["line_window"]["start_line"], "truncated": begin > 0 or end < len(content)}

        page = project(selected)
        if fits_page is not None and not fits_page(page):
            low, high = 1, selected["end"] - begin - 1
            best = None
            while low <= high:
                length = (low + high) // 2
                shorter = project(resolve_source_read_window(content, offset_chars=begin, limit_chars=length))
                if fits_page(shorter):
                    best, low = shorter, length + 1
                else:
                    high = length - 1
            if best is None:
                return {"status": "read_page_does_not_fit", "path": path,
                    "hint": "No source text fits this result window. Use an already observed source window or report the limit."}
            page = best
            if page["line_window"]["ends_mid_line"]:
                lines = page["text"].splitlines(keepends=True)
                if len(lines) > 1:
                    length = len(page["text"]) - len(lines[-1])
                    aligned = project(resolve_source_read_window(content, offset_chars=begin, limit_chars=length))
                    if fits_page(aligned):
                        page = aligned
        data["read_window"] = page["read_window"]
        page["source_view_ref"] = self.save("source-view", data)
        return page

    def _revision(self, ref: str) -> str:
        return self.contract["baseline_manifest_ref"] if ref in ("baseline", "B0") else ref

    def validate_read_request(self, parent_revision_ref: str, *, path: str | None = None,
                              root_id: str = "target", query: str | None = None, path_prefix: str | None = None,
                              offset: int | None = None, limit: int | None = None, start_line: int | None = None,
                              line_count: int | None = None, offset_chars: int | None = None, limit_chars: int | None = None) -> None:
        if root_id not in self.contract["read_roots"]:
            raise TaskAgentV2StateError("read_root_denied")
        if path_prefix is not None:
            prefix = _search_prefix(path_prefix)
            if any(part.casefold() in {".git", ".env", ".aws", ".ssh", ".codex", "credentials"}
                   or part.casefold().startswith(".env.") for part in prefix.split("/")):
                raise TaskAgentV2StateError("read_path_denied")
        if root_id == "target":
            files = self.materialize(parent_revision_ref)
        else:
            if parent_revision_ref not in ("baseline", self.contract["read_roots"][root_id]):
                raise TaskAgentV2StateError("dependency_revision_mismatch")
            files = self.load(self.contract["read_roots"][root_id])["files"]
        if path is not None:
            path = _path(path)
            if any(part.casefold() in {".git", ".env", ".aws", ".ssh", ".codex", "credentials"}
                   or part.casefold().startswith(".env.") for part in path.split("/")):
                raise TaskAgentV2StateError("read_path_denied")
            if path not in files:
                if self.contract.get("source_navigation") == FILE_NAME_NAVIGATION:
                    alternatives = _named_paths(files, path.rsplit("/", 1)[-1])
                    hint = ("The file is absent at this path. Use source_search with a filename or symbol, "
                            "then source_read the returned path.")
                    if alternatives:
                        hint += " Same filename in this root: " + json.dumps(alternatives[:5], ensure_ascii=False)
                    raise TaskAgentV2StateError("source_not_in_snapshot", argument_errors=(hint,))
                raise TaskAgentV2StateError("source_not_in_snapshot")
            content = files[path] if root_id == "target" else files[path]["text"]
            resolve_source_read_window(content, offset=offset, limit=limit, start_line=start_line, line_count=line_count,
                offset_chars=offset_chars, limit_chars=limit_chars)
        elif not isinstance(query, str) or not query:
            raise TaskAgentV2StateError("invalid_search")

    def search_page_offset(self, parent_revision_ref, query, root_id, path_prefix, cursor):
        revision = self._revision(parent_revision_ref) if root_id == "target" else self.contract["read_roots"][root_id]
        binding = {"contract_ref": self.contract_ref, "revision": revision, "root_id": root_id,
            "path_prefix": _search_prefix(path_prefix) if path_prefix is not None else None,
            "query": query, "order": ("filename_then_literal_v1" if self.contract.get("source_navigation")
                                      == FILE_NAME_NAVIGATION else "casefold_literal_path_then_line_v1")}
        if cursor is None:
            return binding, 0
        if not isinstance(cursor, str) or not re.fullmatch(r"v2/search-cursor/[0-9a-f]{64}\.json", cursor):
            raise TaskAgentV2StateError("invalid_search_cursor")
        try:
            saved = self.load(cursor)
        except (OSError, ValueError) as error:
            raise TaskAgentV2StateError("invalid_search_cursor") from error
        if (saved.get("schema") != "task-agent-search-cursor.v2"
                or saved.get("binding") not in (binding, {**binding, "order": "snapshot_chunk_bm25_v1"})
                or type(saved.get("offset")) is not int or saved["offset"] < 1):
            raise TaskAgentV2StateError("invalid_search_cursor")
        return saved["binding"], saved["offset"]

    def _source_search_hit(self, parent, root_id, path, number, line, offset, token):
        start = max(0, _casefold_match_offset(line, token) - 128)
        view = self.read_source(parent, path, root_id, offset_chars=offset + start,
                                limit_chars=max(1, min(512, len(line) - start)))
        return {"path": path, "root_id": root_id, "line": number, "text": view["text"],
                "offset": offset + start, "line_offset": offset, "text_truncated": start > 0 or len(line) > 512,
                "read_args": {"parent_revision_ref": view["parent_revision_ref"], "path": path, "root_id": root_id,
                              "start_line": max(1, number - 3), "line_count": SOURCE_READ_DEFAULT_LINES},
                "source_view_ref": view["source_view_ref"], "file_sha256": view["file_sha256"]}

    def search_source(self, parent_revision_ref: str, query: str, root_id: str = "target",
                      max_matches: int = 40, *, path_prefix: str | None = None,
                      cursor: str | None = None, paged=False, fits_page=None) -> dict[str, Any]:
        self.validate_read_request(parent_revision_ref, root_id=root_id, query=query, path_prefix=path_prefix)
        if path_prefix is not None:
            path_prefix = _search_prefix(path_prefix)
        if not isinstance(query, str) or not query or max_matches < 1:
            raise TaskAgentV2StateError("invalid_search")
        if root_id not in self.contract["read_roots"]:
            raise TaskAgentV2StateError("read_root_denied")
        if root_id == "target":
            files = self.materialize(parent_revision_ref)
        else:
            if parent_revision_ref not in ("baseline", self.contract["read_roots"][root_id]):
                raise TaskAgentV2StateError("dependency_revision_mismatch")
            files = {p: row["text"] for p, row in self.load(self.contract["read_roots"][root_id])["files"].items()}
        binding, first = self.search_page_offset(parent_revision_ref, query, root_id, path_prefix, cursor)
        scoped = {p: text for p, text in files.items()
                  if path_prefix is None or p == path_prefix or p.startswith(path_prefix + "/")}
        named = _named_paths(scoped, query) if self.contract.get("source_navigation") == FILE_NAME_NAVIGATION else []
        # 为什么要有它：文件名命中只提供打开文件的入口，不制造源码行、读取回执或编辑授权。
        matches = [{"path": path, "match_kind": "filename", "root_id": root_id,
                    "read_args": {"parent_revision_ref": binding["revision"], "root_id": root_id, "path": path}}
                   for path in named[first:first + max_matches]]
        count = len(named)
        for path, content in sorted(scoped.items()):
            selected, offset = [], 0
            for number, raw_line in enumerate(content.splitlines(keepends=True), 1):
                line = raw_line.rstrip("\r\n")
                if query.casefold() in line.casefold():
                    selected.append((number, line, offset))
                offset += len(raw_line)
            if not selected:
                continue
            skip = max(0, first - count)
            count += len(selected)
            if len(matches) >= max_matches or skip >= len(selected):
                continue
            for number, line, offset in selected[skip:skip + max_matches - len(matches)]:
                matches.append(self._source_search_hit(parent_revision_ref, root_id, path, number, line, offset, query))
        mode = "literal"
        if named:
            mode = "filename" if count == len(named) else "filename_and_literal"
        if count == 0 and len(query.split()) > 1:
            from src.mod_agent.knowledge.snapshot_bm25 import SnapshotBM25, multiword_terms

            terms = multiword_terms(query)
            if terms:
                key = (binding["revision"], root_id, path_prefix)
                cache = getattr(self, "_search_index_cache", None)
                if cache is None or cache[0] != key:
                    cache = key, SnapshotBM25(scoped)
                    self._search_index_cache = cache
                rows = cache[1].matching_lines(terms)
                if rows:
                    mode = "bm25"
                    binding = {**binding, "order": "snapshot_chunk_bm25_v1"}
                    count = len(rows)
                    for path, number, term in rows[first:first + max_matches]:
                        lines = scoped[path].splitlines(keepends=True)
                        offset = sum(map(len, lines[:number - 1]))
                        line = lines[number - 1].rstrip("\r\n")
                        matches.append(self._source_search_hit(parent_revision_ref, root_id, path, number, line, offset, term))
        # 为什么要有它：零命中也需说明实际匹配语义，避免把字面查询误读为已执行的正则搜索。
        result = {"matches": matches, "total_matches": count, "truncated": first + len(matches) < count,
            "search_mode": mode, "case_sensitive": False, "root_id": root_id, "path_prefix": path_prefix,
            "parent_revision_ref": binding["revision"]}
        if mode == "bm25":
            result["literal_matches"] = 0
        elif named:
            result["literal_matches"] = count - len(named)
        if not paged and cursor is None:
            return result
        # All content-addressed cursor references have the same encoded width.
        # 为什么要有它：在保存真实游标前也要将其完整字节计入页长，每个游标仅对应实际送达的最后一行。
        placeholder = "v2/search-cursor/" + "0" * 64 + ".json"
        while matches:
            following = first + len(matches)
            result["truncated"] = following < count
            if result["truncated"]:
                result["next_cursor"] = placeholder
            if fits_page is None or fits_page(result, len(matches)):
                if result["truncated"]:
                    result["next_cursor"] = self.save("search-cursor", {"binding": binding, "offset": following})
                return result
            matches.pop()
        if count == 0:
            return result
        return {"status": "search_page_does_not_fit", "total_matches": count,
            "hint": "No complete hit fits the remaining result window. Narrow the query or path, or use a prior source view."}

    def validate_binding_request(self, expected_registry_ref: str, source_view_ref: str, path: str) -> None:
        path = _path(path)
        if self.registry_ref != expected_registry_ref:
            raise TaskAgentV2StateError("stale_registry")
        view = self.load(source_view_ref)
        if view.get("contract_ref") != self.contract_ref or view.get("root_id") != "target" or view.get("path") != path:
            raise TaskAgentV2StateError("source_view_not_edit_authority")
        if path not in self.contract["allowed_edit_paths"]:
            raise TaskAgentV2StateError("edit_path_denied")
        self._validate_view(view, view["parent_revision_ref"], path)

    def validate_submission(self, parent_revision_ref: str, edits: list[dict[str, Any]], *, line_ending_policy=None) -> None:
        parent = self._revision(parent_revision_ref)
        if parent != self.current_revision_ref:
            raise TaskAgentV2StateError("stale_parent_revision")
        self._prepare_submission(parent, edits, self.validate_registry(self.registry_ref),
            line_ending_policy=line_ending_policy)

    def _file_binding(self, path: str) -> dict[str, Any]:
        path = _path(path)
        if path not in self.contract["allowed_edit_paths"]:
            raise TaskAgentV2StateError("edit_path_denied")
        baseline = self.load(self.contract["baseline_manifest_ref"])["files"][path]
        binding = {"authority_ref": self.contract["authority_ref"], "baseline_manifest_ref": self.contract["baseline_manifest_ref"],
            "canonical_path": path, "operation": "modify_existing", "scope": "file", "baseline_file_sha256": baseline["sha256"]}
        return {**binding, "binding_id": "file-" + _hash(binding)}

    def _prepare_submission(self, parent: str, edits: list[dict[str, Any]], registry: dict[str, Any], *, line_ending_policy=None):
        """Resolve authorized targets and exact edits without publishing bindings.

        为什么要有它：文件绑定是平台的确定性步骤；全部编辑验证成功前不能发布新增权限凭据或部分候选。
        """
        if line_ending_policy not in {None, "exact", "preserve_source_v1"}:
            raise TaskAgentV2StateError("line_ending_policy_invalid")
        if not edits:
            raise TaskAgentV2StateError("edits_required")
        original = self.materialize(parent)
        working = dict(original)
        changes = []
        for index, edit in enumerate(edits):
            if not isinstance(edit, dict) or ("path" in edit) == ("binding_id" in edit):
                raise TaskAgentV2StateError("exactly_one_edit_target_required")
            if "path" in edit:
                binding = self._file_binding(edit["path"])
            else:
                binding = registry["bindings"].get(edit.get("binding_id"))
                if binding is None:
                    raise TaskAgentV2StateError("unknown_binding")
            path = binding["canonical_path"]
            view = self.load(edit.get("source_view_ref", ""))
            self._validate_view(view, parent, path, original)
            before, after = edit.get("before_text"), edit.get("after_text")
            if not isinstance(before, str) or not before or not isinstance(after, str):
                raise TaskAgentV2StateError("explicit_nonempty_before_and_after_required")
            if line_ending_policy == "preserve_source_v1":
                styles = [line_ending_style(text) for text in (original[path], before, after)]
                if "mixed" in styles:
                    raise TaskAgentV2StateError("mixed_line_endings")
                if styles[0] is not None and any(style is not None and style != styles[0] for style in styles[1:]):
                    equivalent_count = original[path].count(normalize_line_endings(before, styles[0]))
                    if equivalent_count != 1:
                        raise self._preimage_failure(
                            "before_text_not_found" if equivalent_count == 0 else "before_text_not_unique",
                            index, parent, path, edit.get("source_view_ref", "missing"),
                            before, original[path], working[path])
                    raise TaskAgentV2StateError("line_ending_conversion_requires_complete_read")
            self._validate_visible_preimage(view, before)
            counts = (original[path].count(before), working[path].count(before))
            if line_ending_policy is not None and 0 in counts:
                raise self._preimage_failure("before_text_not_found", index, parent, path,
                    edit.get("source_view_ref", "missing"), before, original[path], working[path])
            if counts != (1, 1):
                raise TaskAgentV2StateError("before_text_not_unique", ambiguous_edit=(index, *counts))
            previous_text = working[path]
            working[path] = previous_text.replace(before, after, 1)
            registry["bindings"][binding["binding_id"]] = binding
            changes.append({"path": path, "binding_id": binding["binding_id"], "source_view_ref": edit["source_view_ref"],
                "before_text": before, "after_text": after, "before_sha256": _text_hash(previous_text),
                "after_sha256": _text_hash(working[path])})
        if working == original:
            raise TaskAgentV2StateError("candidate_has_no_changes")
        return working, changes

    @staticmethod
    def _preimage_failure(code, index, parent, path, source_view_ref, before, original, working):
        """Locate the failing edit using the exact facts already validated by this owner.

        Scope: correctable preimage failures, without extra reads or a second edit replay.
        为什么要有它：同一遍校验拥有真实失败项与当前工作文本，工具层不应再次执行编辑算法来猜失败位置。
        """
        if code != "before_text_not_found":
            return TaskAgentV2StateError(code)
        anchor = next((line for line in before.splitlines() if line.strip()), None)
        number = next((i for i, line in enumerate(original.splitlines(), 1)
            if anchor is not None and line == anchor), "not_found")
        message = (f"/edits/{index}/before_text: {code}; parent_revision_ref={parent}; path={path}; "
            f"first_anchor_line={number}; prior_edits_changed_preimage={str(working != original).lower()}; "
            "the submitted block is not exact contiguous current text; copy a smaller exact contiguous span "
            f"from source_view_ref={source_view_ref}, "
            "or select complete observed lines using line_range.")
        return TaskAgentV2StateError(code, argument_errors=(message,))

    def add_binding(self, expected_registry_ref: str, source_view_ref: str, path: str,
                    operation_id: str | None = None) -> dict[str, Any]:
        path = _path(path)
        request = {"kind": "binding_add", "registry_ref": expected_registry_ref, "source_view_ref": source_view_ref, "path": path}
        with self._transaction(operation_id or uuid4().hex, request) as (head, result, replay):
            if replay:
                return dict(result)
            if head["registry_ref"] != expected_registry_ref:
                raise TaskAgentV2StateError("stale_registry")
            view = self.load(source_view_ref)
            if view.get("contract_ref") != self.contract_ref or view.get("root_id") != "target" or view.get("path") != path:
                raise TaskAgentV2StateError("source_view_not_edit_authority")
            if path not in self.contract["allowed_edit_paths"]:
                raise TaskAgentV2StateError("edit_path_denied")
            self._validate_view(view, view["parent_revision_ref"], path)
            binding = self._file_binding(path)
            binding_id = binding["binding_id"]
            registry = self.validate_registry(expected_registry_ref)
            registry["bindings"][binding_id] = binding
            head["registry_ref"] = self.save("registry", registry)
            result.update(binding_id=binding_id, registry_ref=head["registry_ref"])
        return dict(result)

    def update_plan(self, plan: Mapping[str, Any], operation_id: str | None = None) -> str:
        with self._transaction(operation_id or uuid4().hex, {"kind": "plan_update", "plan": dict(plan)}) as (head, result, replay):
            if not replay:
                head["plan_ref"] = self.save("technical-plan", {"schema": "task-agent-technical-plan.v2",
                    "contract_ref": self.contract_ref, "plan": dict(plan),
                    **({"authored_revision_ref": head["current_revision_ref"]} if self.contract.get("stage_ledger") else {})})
                result["plan_ref"] = head["plan_ref"]
        return result["plan_ref"]

    def _validate_view(self, view: dict[str, Any], parent: str, path: str,
                       files: dict[str, str] | None = None) -> None:
        files = self.materialize(parent) if files is None else files
        if (view.get("schema") != "task-agent-source-view.v2" or view.get("contract_ref") != self.contract_ref
                or view.get("root_id") != "target" or view.get("parent_revision_ref") != parent
                or view.get("path") != path or view.get("text") != files.get(path)
                or view.get("file_sha256") != _text_hash(files.get(path, ""))):
            raise TaskAgentV2StateError("stale_or_invalid_source_view")
        if "read_window" in view:
            window = view["read_window"]
            if (not isinstance(window, dict) or set(window) != {"offset", "end"}
                    or type(window["offset"]) is not int or type(window["end"]) is not int
                    or not 0 <= window["offset"] <= window["end"] <= len(view["text"])
                    or window["end"] - window["offset"] > SOURCE_READ_MAX_LIMIT):
                raise TaskAgentV2StateError("stale_or_invalid_source_view")

    @staticmethod
    def _validate_visible_preimage(view: dict[str, Any], before: str) -> None:
        window = view.get("read_window")
        if window is not None and before in view["text"] and before not in view["text"][window["offset"]:window["end"]]:
            raise TaskAgentV2StateError("before_text_outside_read_window")

    def submit(self, parent_revision_ref: str, edits: list[dict[str, Any]], operation_id: str | None = None,
               model_origin: Mapping[str, Any] | None = None, rationale: str = "",
               line_ending_policy=None) -> dict[str, Any]:
        parent = self._revision(parent_revision_ref)
        request = {"kind": "candidate_submit", "parent_revision_ref": parent, "edits": edits,
            "model_origin": dict(model_origin or {}), "rationale": rationale,
            **({"line_ending_policy": line_ending_policy} if line_ending_policy is not None else {})}
        with self._transaction(operation_id or uuid4().hex, request) as (head, result, replay):
            if replay:
                return dict(result)
            if parent != head["current_revision_ref"]:
                raise TaskAgentV2StateError("stale_parent_revision")
            registry = self.validate_registry(head["registry_ref"])
            files, changes = self._prepare_submission(parent, edits, registry, line_ending_policy=line_ending_policy)
            registry_ref = self.save("registry", registry)
            baseline = self.load(self.contract["baseline_manifest_ref"])["files"]
            overlay = {p: t for p, t in files.items() if t != baseline[p]["text"]}
            identity = _hash({"baseline_manifest_ref": self.contract["baseline_manifest_ref"], "files": {p: _text_hash(t) for p, t in sorted(files.items())}})
            candidate = {"schema": "task-agent-candidate.v2", "contract_ref": self.contract_ref,
                "baseline_manifest_ref": self.contract["baseline_manifest_ref"], "parent_revision_ref": parent,
                "registry_ref": registry_ref, "files": overlay, "changes": changes,
                "candidate_source_id": identity, "model_origin": dict(model_origin or {})}
            ref = self.save("candidate", candidate)
            head["registry_ref"] = registry_ref
            head["current_revision_ref"] = ref
            result.update(candidate_ref=ref, candidate_source_id=identity, changes=changes)
        return dict(result)

    def materialize(self, candidate_ref: str) -> dict[str, str]:
        return self._materialize(candidate_ref, {})

    def _materialize(self, candidate_ref: str, validated: dict[str, Any]) -> dict[str, str]:
        ref = self._revision(candidate_ref)
        baseline = self.load(self.contract["baseline_manifest_ref"])
        files = {p: row["text"] for p, row in baseline["files"].items()}
        if ref == self.contract["baseline_manifest_ref"]:
            return files
        candidate = self._validate_candidate(ref, validated)
        files.update(candidate["files"])
        return files

    def validate_candidate(self, candidate_ref: str) -> dict[str, Any]:
        return self._validate_candidate(candidate_ref, {})

    def _validate_candidate(self, candidate_ref: str, validated: dict[str, Any]) -> dict[str, Any]:
        if candidate_ref in validated:
            if validated[candidate_ref] is None:
                raise TaskAgentV2StateError("cyclic_candidate_chain")
            return validated[candidate_ref]
        validated[candidate_ref] = None
        candidate = self.load(candidate_ref)
        if (candidate.get("schema") != "task-agent-candidate.v2" or candidate.get("contract_ref") != self.contract_ref
                or candidate.get("baseline_manifest_ref") != self.contract["baseline_manifest_ref"]):
            raise TaskAgentV2StateError("candidate_contract_mismatch")
        parent = self._materialize(candidate["parent_revision_ref"], validated)
        expected = dict(parent)
        registry = self.validate_registry(candidate["registry_ref"])
        if registry.get("contract_ref") != self.contract_ref:
            raise TaskAgentV2StateError("registry_contract_mismatch")
        baseline = self.load(self.contract["baseline_manifest_ref"])["files"]
        for change in candidate["changes"]:
            path = _path(change["path"])
            binding = registry["bindings"].get(change["binding_id"], {})
            if (path not in self.contract["allowed_edit_paths"] or binding.get("canonical_path") != path
                    or binding.get("authority_ref") != self.contract["authority_ref"] or binding.get("scope") != "file"
                    or binding.get("operation") != "modify_existing" or binding.get("baseline_file_sha256") != baseline[path]["sha256"]
                    or binding.get("baseline_manifest_ref") != self.contract["baseline_manifest_ref"]
                    or binding.get("binding_id") != change["binding_id"]
                    or binding.get("binding_id") != "file-" + _hash({k: v for k, v in binding.items() if k != "binding_id"})):
                raise TaskAgentV2StateError("invalid_candidate_authority")
            view = self.load(change["source_view_ref"])
            self._validate_view(view, candidate["parent_revision_ref"], path, parent)
            before, after = change["before_text"], change["after_text"]
            self._validate_visible_preimage(view, before)
            if not before or expected[path].count(before) != 1 or _text_hash(expected[path]) != change["before_sha256"]:
                raise TaskAgentV2StateError("invalid_candidate_preimage")
            expected[path] = expected[path].replace(before, after, 1)
            if _text_hash(expected[path]) != change["after_sha256"]:
                raise TaskAgentV2StateError("invalid_candidate_postimage")
        overlay = {p: t for p, t in expected.items() if t != baseline[p]["text"]}
        identity = _hash({"baseline_manifest_ref": self.contract["baseline_manifest_ref"], "files": {p: _text_hash(t) for p, t in sorted(expected.items())}})
        if candidate["files"] != overlay or candidate["candidate_source_id"] != identity:
            raise TaskAgentV2StateError("candidate_content_mismatch")
        validated[candidate_ref] = candidate
        return candidate

    def changes_from_baseline(self, candidate_ref: str) -> list[dict[str, Any]]:
        candidate = self.validate_candidate(candidate_ref)
        baseline = self.load(self.contract["baseline_manifest_ref"])["files"]
        registry = self.load(candidate["registry_ref"])["bindings"]
        by_path = {binding["canonical_path"]: binding_id for binding_id, binding in registry.items()}
        return [{"path": path, "binding_id": by_path[path], "before_text": baseline[path]["text"],
            "after_text": text, "before_sha256": baseline[path]["sha256"], "after_sha256": _text_hash(text)}
            for path, text in sorted(candidate["files"].items())]

    def record_resources(self, usage: Mapping[str, int | float], operation_id: str) -> dict[str, Any]:
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 for v in usage.values()):
            raise TaskAgentV2StateError("invalid_resource_delta")
        with self._transaction(operation_id, {"kind": "resource_record", "usage": dict(usage)}) as (head, result, replay):
            if not replay:
                for key, value in usage.items():
                    head["resources"][key] = head["resources"].get(key, 0) + value
                result.update(head["resources"])
        return dict(result)
