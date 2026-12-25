"""RID v3 experimental release-readiness contract audit."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

try:
    from audit_artifacts import PACKAGE_FILES
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audit_artifacts import PACKAGE_FILES


def _project_section(source: str) -> str:
    match = re.search(r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)", source)
    if not match:
        raise ValueError("missing [project] metadata section")
    return match.group(1)


def _field(section: str, name: str) -> str:
    match = re.search(rf'(?m)^{re.escape(name)}\s*=\s*"([^"]+)"', section)
    if not match:
        raise ValueError(f"missing project field: {name}")
    return match.group(1)


def audit_release_tree(root: Path) -> dict:
    root = Path(root).resolve()
    package = root / "packages" / "rid-v3-core"
    package_source = package / "pyproject.toml"
    root_source = root / "pyproject.toml"
    if not package_source.is_file() or not root_source.is_file():
        raise ValueError("root and isolated package pyproject.toml files are required")
    package_text, root_text = package_source.read_text(), root_source.read_text()
    package_project, root_project = _project_section(package_text), _project_section(root_text)

    checks = {
        "v3_distribution_name": _field(package_project, "name") == "rid-v3-core",
        "v3_experimental_version": _field(package_project, "version") == "0.1.0",
        "v3_python_floor": _field(package_project, "requires-python") == ">=3.10",
        "v3_has_no_mandatory_runtime_dependencies": not re.search(
            r"(?m)^dependencies\s*=", package_project
        ),
        "v2_distribution_identity_preserved": (
            _field(root_project, "name") == "ridpy"
            and _field(root_project, "version") == "2.0.0"
        ),
    }
    manifest = (root / "MANIFEST.in").read_text()
    checks["v2_manifest_excludes_v3_prototype"] = "prototypes/rid_v3" not in manifest

    source_root = package / "src"
    actual = {
        "rid_v3/" + path.relative_to(source_root / "rid_v3").as_posix()
        for path in (source_root / "rid_v3").rglob("*.py")
    }
    missing, unexpected = sorted(PACKAGE_FILES - actual), sorted(actual - PACKAGE_FILES)
    checks["exact_python_module_inventory"] = not missing and not unexpected
    required_files = ("README.md", "LICENSE", "pyproject.toml")
    checks["package_release_documents_present"] = all((package / name).is_file() for name in required_files)

    workflow = (root / ".github" / "workflows" / "rid-v3-storage.yml").read_text()
    for phase in range(33, 39):
        checks[f"phase_{phase}_qualification_registered"] = (
            f"Run Phase {phase}" in workflow
        )
    checks["phase_33_process_workers_qualified"] = (
        "Run Phase 33 process execution tests" in workflow
    )
    checks["phase_33_remote_transport_qualified"] = (
        "Run Phase 33 remote worker transport tests" in workflow
    )
    checks["phase_34_streaming_data_qualified"] = (
        "Run Phase 34 streaming data pipeline tests" in workflow
    )

    failures = tuple(name for name, passed in checks.items() if not passed)
    return {
        "status": "ready_for_release_candidate_review" if not failures else "blocked",
        "checks": checks,
        "failures": failures,
        "missing_modules": tuple(missing),
        "unexpected_modules": tuple(unexpected),
        "scope": "experimental RID v3 package only; no publication performed",
    }


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    try:
        report = audit_release_tree(root)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"release-readiness audit failed: {exc}") from exc
    print(json.dumps(report, sort_keys=True, indent=2))
    if report["status"] != "ready_for_release_candidate_review":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
