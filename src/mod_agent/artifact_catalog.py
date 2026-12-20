"""Read the built-in declarations without importing the checkout being inspected."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import Any

CATALOG_FILE = "definitions.py"
_REQUIRED = {"artifact_type", "producer_stage", "consumer_stages", "required_fields"}
_SETS = ("required_fields", "consumer_stages", "allowed_statuses")
_GROUPS = "required_one_of_upstream_artifact_groups"
_FIELDS = _REQUIRED | {
    "upstreams",
    _GROUPS,
    "allowed_statuses",
    "dashboard_projection",
    "eval_visibility",
    "schema_version",
}
_STATUSES = ("success", "blocked", "failed", "stubbed", "skipped")


def _names(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(x, str) and x.strip() for x in value
    ):
        raise ValueError(f"{field} must be a list of names")
    if len(value) != len(set(value)):
        raise ValueError(f"duplicate name in {field}")
    return tuple(value)


def _parse_row(node: ast.AST) -> dict[str, Any]:
    if not isinstance(node, ast.Dict):
        raise ValueError("expected a literal contract dictionary")
    for obj in ast.walk(node):
        if isinstance(obj, (ast.Name, ast.Call)):
            raise ValueError(f"line {obj.lineno}: use literal values instead of names or calls")
        if isinstance(obj, ast.Dict):
            if not all(
                isinstance(key, ast.Constant) and isinstance(key.value, str) for key in obj.keys
            ):
                raise ValueError("use literal string keys for fields and upstreams")
            keys = [key.value for key in obj.keys if isinstance(key, ast.Constant)]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate field or upstream")
    row = ast.literal_eval(node)
    if unknown := row.keys() - _FIELDS:
        raise ValueError(f"unknown fields {sorted(unknown)}")
    if missing := _REQUIRED - row.keys():
        raise ValueError(f"missing fields {sorted(missing)}")
    row.setdefault("schema_version", "1.0")
    row.setdefault("allowed_statuses", _STATUSES)
    row.setdefault("eval_visibility", True)
    for field in ("artifact_type", "producer_stage", "schema_version"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"{field} must be a nonempty name")
    if type(row["eval_visibility"]) is not bool:
        raise ValueError("eval_visibility must be a boolean")
    for field in _SETS:
        row[field] = frozenset(_names(row.get(field, ()), field))
    if not row["allowed_statuses"]:
        raise ValueError("allowed_statuses must permit at least one status")
    upstreams = row.pop("upstreams", {})
    if not isinstance(upstreams, dict):
        raise ValueError("upstreams must map artifact names to revision requirements")
    for name, mode in upstreams.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or mode not in ("required", "required_exact", "conditional_exact")
        ):
            raise ValueError(
                f"invalid upstream {name!r}: use required, required_exact or conditional_exact"
            )
    row["required_upstream_artifacts"] = frozenset(
        k for k, mode in upstreams.items() if mode != "conditional_exact"
    )
    row["required_exact_revision_upstream_artifacts"] = frozenset(
        k for k, mode in upstreams.items() if mode != "required"
    )
    row["dashboard_projection"] = _names(
        row.get("dashboard_projection", ()), "dashboard_projection"
    )
    groups = row.get(_GROUPS, ())
    if not isinstance(groups, (list, tuple)):
        raise ValueError(f"{_GROUPS} must be a list of groups")
    row[_GROUPS] = tuple(frozenset(_names(group, _GROUPS)) for group in groups)
    if not all(row[_GROUPS]):
        raise ValueError(f"{_GROUPS} cannot contain an empty group")
    return row


@lru_cache(maxsize=1)
def parse_contracts(source: str) -> tuple[tuple[int, Mapping[str, Any]], ...]:
    """Return immutable constructor arguments and their original declaration lines."""
    # 为什么要有它：只接受可静态读取的数据，未解析的声明和依赖不能当成空结果。
    try:
        tree = ast.parse(source, filename=CATALOG_FILE)
    except SyntaxError as exc:
        raise ValueError(f"{CATALOG_FILE}:{exc.lineno}: {exc.msg}") from exc
    statements = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    match statements:
        case [
            ast.Assign(
                targets=[ast.Name(id="CONTRACTS")],
                value=ast.Tuple(elts=nodes) | ast.List(elts=nodes),
            )
        ] if nodes:
            pass
        case _:
            raise ValueError(f"{CATALOG_FILE}: expected one nonempty literal CONTRACTS sequence")
    names = set()
    entries = []
    for node in nodes:
        try:
            row = _parse_row(node)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{CATALOG_FILE}:{node.lineno}: {exc}") from exc
        name = row["artifact_type"]
        if name in names:
            raise ValueError(f"{CATALOG_FILE}:{node.lineno}: duplicate artifact_type {name}")
        names.add(name)
        entries.append((node.lineno, MappingProxyType(row)))
    for line, row in entries:
        upstream = row["required_upstream_artifacts"].union(
            row["required_exact_revision_upstream_artifacts"], *row[_GROUPS]
        )
        if upstream - names:
            raise ValueError(
                f"{CATALOG_FILE}:{line}: {row['artifact_type']} unknown upstream {sorted(upstream - names)}"
            )
    return tuple(entries)
