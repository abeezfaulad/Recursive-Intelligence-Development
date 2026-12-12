from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_release_workflow_is_manual_validation_only():
    workflow = (WORKFLOWS / "release.yml").read_text()
    lowered = workflow.lower()

    assert "workflow_dispatch:" in workflow
    assert "\n  push:" not in workflow
    assert "pypa/gh-action-pypi-publish" not in lowered
    assert "softprops/action-gh-release" not in lowered
    assert "contents: write" not in lowered
    assert "upload-artifact" in lowered  # validation artifacts only


def test_no_workflow_can_automatically_publish_or_move_release_tags():
    forbidden = (
        "softprops/action-gh-release",
        "github.rest.git.updateref",
        "github.rest.git.createref",
        "github.rest.git.deleteref",
        "overwrite_files: true",
        "gh release create",
        "gh release upload",
        "twine upload",
        "npm publish",
        "cargo publish",
        "git push --force",
        "git push -f ",
    )
    publisher = WORKFLOWS / "pypi-publish.yml"
    publisher_count = 0
    violations = []
    for path in sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml")):
        lowered = path.read_text(encoding="utf-8").lower()
        if "pypa/gh-action-pypi-publish" in lowered:
            publisher_count += 1
            if path != publisher:
                violations.append(f"{path.relative_to(ROOT)} contains an unauthorized PyPI publisher")
        for marker in forbidden:
            if marker in lowered:
                violations.append(f"{path.relative_to(ROOT)} contains {marker!r}")
    assert publisher_count == 1, "Exactly one protected manual PyPI publisher must exist"
    assert not violations, "\\n".join(violations)


def test_pypi_publisher_is_manual_protected_tag_bound_and_sha_pinned():
    workflow = (WORKFLOWS / "pypi-publish.yml").read_text(encoding="utf-8")
    lowered = workflow.lower()

    assert "workflow_dispatch:" in workflow
    assert "\n  push:" not in workflow
    assert "github.ref == 'refs/heads/main'" in workflow
    assert "inputs.release_tag == 'v2.0.0'" in workflow
    assert "rid_protection_audit_token" in lowered
    assert "verify_release_protection.sh publish" in lowered
    protection = (ROOT / ".github" / "scripts" / "verify_release_protection.sh").read_text(encoding="utf-8")
    protection_lowered = protection.lower()
    assert "rulesets?per_page=100" in protection_lowered
    assert "~default_branch" in protection_lowered
    assert "refs/tags/v*" in protection
    assert '.type == "update"' in protection
    assert '.type == "deletion"' in protection
    assert "bypass_actors" in protection_lowered
    assert "required_approving_review_count" in protection_lowered
    assert "strict_required_status_checks_policy" in protection_lowered
    assert "git merge-base --is-ancestor" in workflow
    assert "RIDPY_V2_RELEASE_SHA" in workflow
    assert "APPROVED_RELEASE_SHA" in workflow
    assert 'TAG_SHA" != "$APPROVED_RELEASE_SHA"' in workflow
    assert "^[0-9a-f]{64}$" in workflow
    assert 'git cat-file -t "refs/tags/$release_tag"' in lowered
    assert "environment:" in lowered and "name: pypi" in lowered
    assert "id-token: write" in lowered
    assert "actions: read" in lowered
    assert "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086" in lowered
    assert "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333" in lowered
    assert "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1" in lowered
    assert "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0" in lowered
    assert "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9" in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > sha256sums" not in lowered
    assert "sha256sum dist/* > SHA256SUMS" in lowered
    assert "sha256sum dist/* > dist/" not in lowered
    assert "cat sha256sums" not in lowered
    assert "cat sha256sums" not in lowered
    assert "cat sha256sums" not in lowered
    assert "cat SHA256SUMS" in lowered
    assert "name: ridpy-2.0.0-checksums" in lowered
    assert "path: sha256sums" not in lowered
    assert "path: SHA256SUMS" in lowered
    assert "path: dist/" in lowered
    assert "contents: write" not in lowered
    assert "packages: write" not in lowered


def test_research_release_workflow_is_non_publishing_and_manual():
    workflow = (WORKFLOWS / "research-release.yml").read_text()
    lowered = workflow.lower()

    assert "workflow_dispatch:" in workflow
    assert "\n  push:" not in workflow
    assert "contents: write" not in lowered
    assert "softprops/action-gh-release" not in lowered
    assert "github.rest.git.updateref" not in lowered
    assert "actions/download-artifact" not in lowered
    assert "ridpy[ogb]" not in lowered
    assert "ridpy[dev,gnn,ogb]" not in lowered


def test_unverified_dataset_entrypoints_and_extras_are_not_packaged():
    project = (ROOT / "pyproject.toml").read_text()
    assert 'ogb = [' not in project
    assert "rid-ogb-molhiv =" not in project
    assert "rid-goodpcba-preflight =" not in project
    assert "rid-goodpcba-smoke =" not in project


def test_retired_dataset_adapters_are_absent_from_runtime_source_tree():
    retired_paths = (
        "src/rid/benchmarks/gnn_lab/goodpcba_gnn.py",
        "src/rid/benchmarks/gnn_lab/goodpcba_loader.py",
        "src/rid/benchmarks/gnn_lab/goodpcba_preflight.py",
        "src/rid/benchmarks/gnn_lab/goodpcba_smoke.py",
        "src/rid/benchmarks/gnn_lab/ogb_molhiv.py",
        "src/rid/benchmarks/goodpcba_episode.py",
        "src/rid/benchmarks/goodpcba_interventions.py",
        "src/rid/benchmarks/goodpcba_study.py",
    )
    for relative in retired_paths:
        assert not (ROOT / relative).exists(), f"{relative} must not be distributed"

    assert not (WORKFLOWS / "ogb-molhiv.yml").exists()
    assert not (ROOT / "experiments" / "goodpcba" / "trigger-smoke.txt").exists()
    assert not any((ROOT / "tests").glob("test_goodpcba*.py"))
    assert not any((ROOT / "tests").glob("test_ogb_molhiv*.py"))

    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    assert "ogb" not in project
    assert "goodpcba" not in project


def test_retired_dataset_modules_cannot_be_resolved_as_rid_imports():
    import importlib.util

    module_names = (
        "rid.benchmarks.gnn_lab.goodpcba_gnn",
        "rid.benchmarks.gnn_lab.goodpcba_loader",
        "rid.benchmarks.gnn_lab.goodpcba_preflight",
        "rid.benchmarks.gnn_lab.goodpcba_smoke",
        "rid.benchmarks.gnn_lab.ogb_molhiv",
        "rid.benchmarks.goodpcba_episode",
        "rid.benchmarks.goodpcba_interventions",
        "rid.benchmarks.goodpcba_study",
    )
    for module_name in module_names:
        assert importlib.util.find_spec(module_name) is None, module_name


def test_pypi_clean_install_does_not_install_retired_ogb_extra():
    workflow = (WORKFLOWS / "pypi-clean-install.yml").read_text().lower()
    assert "clean-ogb-extra:" not in workflow
    assert "ridpy[ogb]" not in workflow
    assert "rid-ogb-molhiv" not in workflow


def test_all_third_party_workflow_actions_are_pinned_to_full_commit_shas():
    import re

    action_refs = re.compile(r"^[0-9a-f]{40}$")
    mutable = []
    for path in sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = re.match(r"\s*uses:\s*([^\s#]+)", line)
            if not match:
                continue
            reference = match.group(1).rsplit("@", 1)[-1]
            if not action_refs.fullmatch(reference):
                mutable.append(f"{path.relative_to(ROOT)}:{line_number}: {match.group(1)}")
    assert not mutable, "Workflow actions must use immutable 40-character SHAs:\n" + "\n".join(mutable)


def test_hosted_workflow_actions_use_node24_compatible_pinned_releases():
    expected = {
        "actions/checkout": "3d3c42e5aac5ba805825da76410c181273ba90b1",
        "actions/setup-python": "6d4fd22b20465ccc0f7354476588e8df7c9ca0e0",
        "actions/setup-node": "8fccf151e3ba8038c300f83b40c8fd1e94f9c5ce",
        "actions/upload-artifact": "cf430e030ddbb5b0abf93d22962f4752f3646cd9",
    }
    import re

    seen = set()
    for path in sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml")):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"\s*uses:\s*([^@\s]+)@([0-9a-f]{40})", line)
            if not match:
                continue
            action, revision = match.groups()
            if action in expected:
                assert revision == expected[action], f"{path}: {action} must use the Node 24-compatible pin"
                seen.add(action)
    assert seen == set(expected), f"Expected all hosted actions to be present, found {seen}"


def test_package_ci_runs_static_correctness_checks():
    workflow = (WORKFLOWS / "package.yml").read_text(encoding="utf-8")
    assert "ruff check src tests --select E9,F821,F822,F823,F901" in workflow


def test_release_workflows_have_no_write_permissions():
    for path in sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml")):
        lowered = path.read_text(encoding="utf-8").lower()
        assert "contents: write" not in lowered, f"{path.relative_to(ROOT)} grants contents:write"
        assert "packages: write" not in lowered, f"{path.relative_to(ROOT)} grants packages:write"




def test_build_system_requires_patched_setuptools():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = config["build-system"]["requires"]
    setuptools_requirement = next(item for item in requirements if item.startswith("setuptools"))
    assert setuptools_requirement == "setuptools>=83.0.0"


def test_cross_language_package_manifests_have_committed_lockfiles():
    import json
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "rfc8785==0.1.4" in project["project"]["dependencies"]

    cargo_lock = ROOT / "Cargo.lock"
    npm_lock = ROOT / "packages" / "rid-ts" / "package-lock.json"
    assert cargo_lock.is_file()
    assert npm_lock.is_file()
    npm = json.loads(npm_lock.read_text(encoding="utf-8"))
    assert npm["lockfileVersion"] == 3
    assert npm["packages"][""]["dependencies"]["canonicalize"] == "5.1.0"
    assert npm["packages"]["node_modules/canonicalize"]["version"] == "5.1.0"


def test_typescript_ci_uses_npm_ci_and_rust_ci_uses_locked_resolution():
    multi = (WORKFLOWS / "multilang-core.yml").read_text(encoding="utf-8")
    assert "npm ci --prefix packages/rid-ts" in multi
    assert "cargo test --workspace --locked" in multi
    assert "cargo run --release --locked" in multi


def test_rust_sbom_uses_locked_cargo_metadata_without_building_a_second_toolchain():
    workflow = (WORKFLOWS / "supply-chain.yml").read_text(encoding="utf-8")
    assert "cargo metadata --format-version 1 --locked" in workflow
    assert "cargo install cargo-audit --locked" in workflow
    assert "cargo-cyclonedx" not in workflow
    assert "cargo audit --json" in workflow


def test_typescript_engine_floor_matches_jcs_dependency():
    import json

    package = json.loads((ROOT / "packages" / "rid-ts" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "packages" / "rid-ts" / "package-lock.json").read_text(encoding="utf-8"))
    assert package["engines"]["node"] == ">=22"
    assert lock["packages"][""]["engines"]["node"] == ">=22"
    assert lock["packages"]["node_modules/canonicalize"]["engines"]["node"] == ">=22"


def test_python_supply_chain_audit_uses_committed_platform_lock():
    import re

    lock = ROOT / "requirements" / "python-audit-py311-linux.lock"
    assert lock.is_file()
    requirements = [
        line.strip()
        for line in lock.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert len(requirements) >= 90
    assert all(
        re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+", item)
        for item in requirements
    )
    assert not any(item.lower().startswith("ridpy") for item in requirements)
    normalized = {
        item.split("==", 1)[0].lower().replace("_", "-"): item
        for item in requirements
    }
    for name in (
        "pip", "setuptools", "rfc8785", "torch", "torch-geometric",
        "scikit-learn", "pip-audit", "cyclonedx-python-lib",
    ):
        assert name in normalized

    workflow = (WORKFLOWS / "supply-chain.yml").read_text(encoding="utf-8")
    assert "pip install --no-deps -r requirements/python-audit-py311-linux.lock" in workflow
    assert "pip install --no-deps ." in workflow
    assert "cp requirements/python-audit-py311-linux.lock supply-chain-artifacts/" in workflow


def test_stable_release_validation_uses_ruleset_based_main_protection():
    workflow = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert "administration: read" not in workflow
    assert "RID_PROTECTION_AUDIT_TOKEN" in workflow
    assert "verify_release_protection.sh main" in workflow

    protection = (ROOT / ".github" / "scripts" / "verify_release_protection.sh").read_text(encoding="utf-8")
    lowered = protection.lower()
    assert "rulesets?per_page=100" in lowered
    assert "~default_branch" in lowered
    assert "required_approving_review_count" in lowered
    assert "(.parameters.required_approving_review_count // 0) == 0" in lowered
    assert ".parameters.require_last_push_approval == false" in lowered
    assert ".parameters.required_review_thread_resolution == true" in lowered
    assert "strict_required_status_checks_policy" in lowered
    assert "require_last_push_approval" in lowered
    assert "required_review_thread_resolution" in lowered
    assert "non_fast_forward" in lowered
    assert "bypass_actors" in lowered
    assert "branches/main/protection" not in lowered

def test_research_docs_do_not_advertise_retired_goodpcba_adapters_as_current():
    research = ROOT / "docs" / "research"
    executor = (research / "STRUCTURAL_INTERVENTION_EXECUTOR.md").read_text(encoding="utf-8")
    callbacks = (research / "GOODPCBA_PAIRED_EPISODE_CALLBACKS.md").read_text(encoding="utf-8")
    design = (research / "GOODPCBA_EXPERIMENT_DESIGN.md").read_text(encoding="utf-8")
    audit = (research / "STRUCTURAL_ADAPTER_INTEGRATION_AUDIT.md").read_text(encoding="utf-8")
    executable_study = (research / "GOODPCBA_EXECUTABLE_STUDY.md").read_text(encoding="utf-8")
    model_adapter = (research / "goodpcba-gnn-adapter.md").read_text(encoding="utf-8")
    intervention_adapter = (research / "GOODPCBA_INTERVENTION_ADAPTER.md").read_text(encoding="utf-8")
    second_dataset = (research / "second-dataset-assessment.md").read_text(encoding="utf-8")
    milestone_snapshot = (research / "M1_M6_EXECUTION_STATUS.md").read_text(encoding="utf-8")

    assert "does not currently include a PyTorch Geometric" in executor
    assert "Archived status" in callbacks
    assert "Archived status" in design
    assert "Dataset-specific PyG runtime adapter is retired" in audit
    assert "A separate PyTorch Geometric adapter now maps" not in executor
    assert "Archived status" in executable_study
    assert "Archived status" in model_adapter
    assert "Archived status" in intervention_adapter
    assert "Historical assessment only" in second_dataset
    assert "Historical snapshot" in milestone_snapshot
