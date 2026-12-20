from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.verify_v0_1_distribution import verify_distribution


def write_distribution(tmp_path: Path, *, source_canonical: bool, wheel_canonical: bool) -> None:
    package = "repoforge-0.1.0"
    common = {"mod-agent": "src.mod_agent.cli:main", "mcp-server": "src.mcp_server.server:main"}
    canonical = {"repoforge-agent": "src.mod_agent.cli:main"}
    source_scripts = {**common, **(canonical if source_canonical else {})}
    wheel_scripts = {**common, **(canonical if wheel_canonical else {})}
    source_toml = "[project.scripts]\n" + "".join(f'{name} = "{entry}"\n' for name, entry in source_scripts.items())
    with tarfile.open(tmp_path / f"{package}.tar.gz", "w:gz") as archive:
        files = {"README.md": b"", "CHANGELOG.md": b"", "LICENSE": b"MIT", "pyproject.toml": source_toml.encode()}
        for name, contents in files.items():
            info = tarfile.TarInfo(f"{package}/{name}")
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))
    with zipfile.ZipFile(tmp_path / f"{package}-py3-none-any.whl", "w") as archive:
        metadata = f"{package}.dist-info"
        archive.writestr(f"{metadata}/METADATA", "Name: repoforge\nVersion: 0.1.0\nLicense: MIT\n")
        archive.writestr(f"{metadata}/licenses/LICENSE", "MIT")
        entries = "[console_scripts]\n" + "".join(f"{name} = {entry}\n" for name, entry in wheel_scripts.items())
        archive.writestr(f"{metadata}/entry_points.txt", entries)


@pytest.mark.parametrize("canonical", [False, True], ids=["preview", "current"])
def test_verifies_wheel_against_its_own_source_distribution(tmp_path: Path, canonical: bool) -> None:
    write_distribution(tmp_path, source_canonical=canonical, wheel_canonical=canonical)

    result = verify_distribution(tmp_path, "0.1.0")

    assert result["status"] == "passed"
    assert ("repoforge-agent = src.mod_agent.cli:main" in result["wheel_console_scripts"]) is canonical


@pytest.mark.parametrize("canonical_source", [False, True], ids=["extra-wheel-entry", "missing-wheel-entry"])
def test_rejects_wheel_and_source_disagreement(tmp_path: Path, canonical_source: bool) -> None:
    write_distribution(tmp_path, source_canonical=canonical_source, wheel_canonical=not canonical_source)

    with pytest.raises(ValueError, match="V0_1_DISTRIBUTION_ENTRYPOINT_MISMATCH"):
        verify_distribution(tmp_path, "0.1.0")
