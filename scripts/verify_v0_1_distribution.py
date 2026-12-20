"""Verify the RepoForge v0.1 wheel and source distribution boundaries."""

from __future__ import annotations

import argparse
import email
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10 uses the locked build/test dependency.
    import tomli as tomllib


def _ref(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def verify_distribution(dist_dir: Path, expected_version: str) -> dict[str, object]:
    dist_dir = dist_dir.resolve()
    wheel_name = f"repoforge-{expected_version}-py3-none-any.whl"
    sdist_name = f"repoforge-{expected_version}.tar.gz"
    wheel = dist_dir / wheel_name
    sdist = dist_dir / sdist_name
    if not wheel.is_file() or not sdist.is_file():
        raise ValueError("V0_1_DISTRIBUTION_FILES_MISSING")

    dist_info = f"repoforge-{expected_version}.dist-info"
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = email.message_from_bytes(archive.read(f"{dist_info}/METADATA"))
        entry_points = archive.read(f"{dist_info}/entry_points.txt").decode("utf-8")
        license_files = [name for name in names if name.startswith(f"{dist_info}/licenses/")]
    if metadata["Name"] != "repoforge" or metadata["Version"] != expected_version:
        raise ValueError("V0_1_DISTRIBUTION_METADATA_MISMATCH")
    if metadata["License"] != "MIT" or not any(name.endswith("/LICENSE") for name in license_files):
        raise ValueError("V0_1_DISTRIBUTION_LICENSE_MISSING")
    forbidden_wheel = [
        name
        for name in names
        if name.startswith(("tests/", "artifacts/", "workspaces/", "scripts/"))
    ]
    if forbidden_wheel:
        raise ValueError("V0_1_WHEEL_CONTAINS_DEVELOPMENT_FILES")

    prefix = f"repoforge-{expected_version}/"
    required_sdist = {prefix + name for name in ("README.md", "CHANGELOG.md", "LICENSE", "pyproject.toml")}
    with tarfile.open(sdist) as archive:
        sdist_names = set(archive.getnames())
        if required_sdist - sdist_names:
            raise ValueError("V0_1_SDIST_RELEASE_FILES_MISSING")
        configuration = archive.extractfile(f"{prefix}pyproject.toml")
        if configuration is None:
            raise ValueError("V0_1_SDIST_RELEASE_FILES_MISSING")
        source_scripts = tomllib.load(configuration).get("project", {}).get("scripts", {})
    # 为什么要有它：同版本的早期预览包也按自身的发行合同复核，当前 wheel 则必须匹配其 sdist。
    preview_scripts = {"mcp-server": "src.mcp_server.server:main", "mod-agent": "src.mod_agent.cli:main"}
    current_scripts = {**preview_scripts, "repoforge-agent": "src.mod_agent.cli:main"}
    if source_scripts not in (preview_scripts, current_scripts):
        raise ValueError("V0_1_DISTRIBUTION_ENTRYPOINT_MISMATCH")
    expected_entries = {f"{name} = {implementation}" for name, implementation in source_scripts.items()}
    if set(entry_points.splitlines()) - {"", "[console_scripts]"} != expected_entries:
        raise ValueError("V0_1_DISTRIBUTION_ENTRYPOINT_MISMATCH")

    return {
        "schema_version": "repoforge-v0.1-distribution-verification.v1",
        "status": "passed",
        "version": expected_version,
        "wheel_ref": _ref(wheel),
        "sdist_ref": _ref(sdist),
        "wheel_file_count": len(names),
        "wheel_console_scripts": sorted(expected_entries),
        "wheel_forbidden_development_files": [],
        "sdist_required_release_files": sorted(required_sdist),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dist-dir", type=Path, required=True)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify_distribution(args.dist_dir, args.expected_version)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
