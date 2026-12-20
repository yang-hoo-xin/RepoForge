"""Compatibility of the public artifact registry and the read-only repository index."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts import engineering_cognition
from scripts.engineering_cognition import EngineeringCognitionError, project_artifacts, query_entity
from src.mod_agent.artifact_catalog import parse_contracts
from src.mod_agent.artifacts import registry
from src.mod_agent.artifacts.registry import (
    ArtifactRegistryError,
    ArtifactTypeRegistry,
    default_artifact_contracts,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path("src/mod_agent/artifacts")


def _view(root):
    rows = project_artifacts(root)["contracts"]
    return {row["artifact_type"]: row for row in rows}


def test_all_projected_fields_match_the_public_registry():
    actual = _view(ROOT)
    contracts = default_artifact_contracts()
    assert len(contracts) == len(actual)
    sources = {}
    for c in contracts:
        row = actual[c.artifact_type].copy()
        path, number = row.pop("source_ref").rsplit(":", 1)
        if path not in sources:
            sources[path] = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        assert any(
            node.lineno == int(number)
            and any(
                isinstance(v, ast.Constant) and v.value == c.artifact_type for v in ast.walk(node)
            )
            for node in ast.walk(sources[path])
            if isinstance(node, (ast.Call, ast.Dict))
        )
        assert row == {
            "artifact_type": c.artifact_type,
            "schema_version": c.schema_version,
            "producer_stage": c.producer_stage,
            "consumer_stages": sorted(c.consumer_stages),
            "required_upstream_artifacts": sorted(c.required_upstream_artifacts),
            "required_exact_revision_upstream_artifacts": sorted(
                c.required_exact_revision_upstream_artifacts
            ),
            "required_one_of_upstream_artifact_groups": sorted(
                sorted(group) for group in c.required_one_of_upstream_artifact_groups
            ),
        }
    # 为什么要有它：共用读取器时，两份错误的结果也可能相等。这两类业务约束需要独立的预期。
    authority = actual["edit_authority_request"]
    assert (
        authority["required_upstream_artifacts"]
        == authority["required_exact_revision_upstream_artifacts"]
        == ["feature_spec", "implementation_plan", "patch_proposal", "runtime_evidence"]
    )
    assert actual["repair_plan"]["required_upstream_artifacts"] == []
    assert actual["repair_plan"]["required_exact_revision_upstream_artifacts"] == ["patch_proposal"]


@pytest.mark.parametrize(
    "wrapper, inputs",
    [
        ("[*_default_contracts()]", "inputs"),
        ("list(_default_contracts())", "alias"),
    ],
)
def test_index_is_independent_of_factory_syntax(tmp_path, wrapper, inputs):
    # 为什么要有它：列表展开曾令整个索引消失，变量别名则在数量没变时悄悄清空两种依赖。
    folder = tmp_path / ARTIFACTS
    folder.mkdir(parents=True)
    (folder / "registry.py").write_text(
        f"""
raise AssertionError("the query must not import a target checkout")
def default_artifact_contracts():
    return {wrapper}
def _default_contracts():
    contract = partial(ArtifactContract, schema_version="1.0")
    inputs = frozenset({{"source"}})
    alias = inputs
    return (
        contract(artifact_type="source", producer_stage="read", consumer_stages=frozenset({{"build"}})),
        contract(artifact_type="example", producer_stage="build", consumer_stages=frozenset({{"review"}}),
                 required_upstream_artifacts={inputs}, required_exact_revision_upstream_artifacts={inputs}),
    )
""",
        encoding="utf-8",
    )
    (folder / "definitions.py").write_text(
        """CONTRACTS = (
    {"artifact_type": "source", "producer_stage": "read",
     "consumer_stages": ["build"], "required_fields": ["id"]},
    {"artifact_type": "example", "producer_stage": "build",
     "consumer_stages": ["review"], "required_fields": ["result"],
     "upstreams": {"source": "required_exact"}},
)
""",
        encoding="utf-8",
    )
    rows = _view(tmp_path)
    assert set(rows) == {"source", "example"}
    assert rows["example"]["required_upstream_artifacts"] == ["source"]
    assert rows["example"]["required_exact_revision_upstream_artifacts"] == ["source"]
    assert query_entity(tmp_path, "artifact", "example")["result"]["contract"] == rows["example"]


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    folder = tmp_path / ARTIFACTS
    folder.mkdir(parents=True)
    (folder / "registry.py").write_text(
        "raise AssertionError('must not execute')", encoding="utf-8"
    )
    monkeypatch.setattr(registry, "files", lambda _: folder)
    monkeypatch.setattr(engineering_cognition, "repository_root", lambda: tmp_path)
    registry._default_contracts.cache_clear()
    try:
        yield folder / "definitions.py"
    finally:
        registry._default_contracts.cache_clear()


_EXAMPLE = {
    "artifact_type": "sample",
    "producer_stage": "build",
    "required_fields": ["result"],
    "consumer_stages": ["review"],
}


def test_runtime_and_query_follow_the_same_declaration_without_importing_target(checkout, tmp_path):
    for stage in ("first", "revised"):
        entry = {**_EXAMPLE, "producer_stage": stage}
        checkout.write_text(f"CONTRACTS = [{entry!r}]", encoding="utf-8")
        registry._default_contracts.cache_clear()
        live = ArtifactTypeRegistry().get("sample")
        assert live.producer_stage == _view(tmp_path)["sample"]["producer_stage"] == stage


def test_invalid_catalog_blocks_both_entry_points_without_partial_output(checkout, capsys):
    bad = {**_EXAMPLE, "artifact_type": "invalid", "upstreams": {"absent": "required"}}
    checkout.write_text(f"CONTRACTS = [\n{_EXAMPLE!r},\n{bad!r}]", encoding="utf-8")
    with pytest.raises(ArtifactRegistryError, match="unknown upstream"):
        ArtifactTypeRegistry()
    assert engineering_cognition.main(["--view", "artifacts"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "definitions.py:3" in captured.err and "absent" in captured.err


@pytest.mark.parametrize(
    "invalid, reason",
    [
        ({"upstreams": {"missing": "required_exact"}}, "unknown upstream"),
        ({"upstreams": {"source": "typo"}}, "invalid upstream"),
        ({"required_one_of_upstream_artifact_groups": [[]]}, "empty group"),
        ({"required_one_of_upstream_artifact_groups": [["missing"]]}, "unknown upstream"),
        ({"allowed_statuses": []}, "allowed_statuses"),
        ({"consumer_stages": "build"}, "consumer_stages"),
        ({"producer_stag": "typo"}, "producer_stag"),
        ({"eval_visibility": 1}, "eval_visibility"),
    ],
)
def test_bad_definition_fails_at_its_source_line(tmp_path, invalid, reason):
    folder = tmp_path / ARTIFACTS
    folder.mkdir(parents=True)
    content = f"CONTRACTS = (\n    {_EXAMPLE | invalid!r},\n)"
    (folder / "definitions.py").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=f"definitions.py:2: .*{reason}"):
        parse_contracts(content)
    with pytest.raises(EngineeringCognitionError, match=f"definitions.py:2: .*{reason}"):
        project_artifacts(tmp_path)


def test_ambiguous_or_executable_data_cannot_replace_contracts(tmp_path):
    with pytest.raises(ValueError, match="duplicate artifact_type"):
        parse_contracts(f"CONTRACTS = [{_EXAMPLE!r}, {_EXAMPLE!r}]")
    with pytest.raises(ValueError, match="duplicate field"):
        parse_contracts("CONTRACTS = [{'upstreams': {'x': 'required', 'x': 'required_exact'}}]")
    marker = tmp_path / "unexpected"
    with pytest.raises(ValueError, match="definitions.py"):
        parse_contracts(f"CONTRACTS = [open({str(marker)!r}, 'w')]")
    assert not marker.exists()


def test_missing_catalog_cannot_silently_disappear(checkout, tmp_path):
    with pytest.raises(ArtifactRegistryError, match="definitions.py"):
        ArtifactTypeRegistry()
    with pytest.raises(EngineeringCognitionError):
        project_artifacts(tmp_path)


def test_unrecognized_historical_rows_cannot_silently_disappear(tmp_path):
    folder = tmp_path / ARTIFACTS
    folder.mkdir(parents=True)
    (folder / "registry.py").write_text(
        """
def default_artifact_contracts():
    return [
        ArtifactContract(artifact_type="a", producer_stage="write", schema_version="1",
                         consumer_stages=frozenset({"reader"})),
        unknown_factory(artifact_type="b"),
    ]
""",
        encoding="utf-8",
    )
    with pytest.raises(EngineeringCognitionError, match="registry.py"):
        project_artifacts(tmp_path)
