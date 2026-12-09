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
        "pypa/gh-action-pypi-publish",
        "github.rest.git.updateref",
        "overwrite_files: true",
    )
    violations = []
    for path in sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml")):
        lowered = path.read_text(encoding="utf-8").lower()
        for marker in forbidden:
            if marker in lowered:
                violations.append(f"{path.relative_to(ROOT)} contains {marker!r}")
    assert not violations, "\n".join(violations)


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


def test_real_dataset_workflows_do_not_download_or_train_on_data():
    ogb = (WORKFLOWS / "ogb-molhiv.yml").read_text().lower()
    assert "workflow_dispatch:" not in ogb
    assert "data-smoke:" not in ogb
    assert "ogb-molhiv.py" not in ogb
    assert not (WORKFLOWS / "goodpcba-adapter.yml").exists()
    assert not (WORKFLOWS / "goodpcba-preflight.yml").exists()
    assert not (WORKFLOWS / "goodpcba-smoke.yml").exists()


def test_pypi_clean_install_does_not_install_retired_ogb_extra():
    workflow = (WORKFLOWS / "pypi-clean-install.yml").read_text().lower()
    assert "clean-ogb-extra:" not in workflow
    assert "ridpy[ogb]" not in workflow
    assert "rid-ogb-molhiv" not in workflow
