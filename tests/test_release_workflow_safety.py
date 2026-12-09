from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_release_workflow_is_manual_validation_only():
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    lowered = workflow.lower()

    assert "workflow_dispatch:" in workflow
    assert "\n  push:" not in workflow
    assert "pypa/gh-action-pypi-publish" not in lowered
    assert "softprops/action-gh-release" not in lowered
    assert "contents: write" not in lowered
    assert "upload-artifact" in lowered  # validation artifacts only


def test_unverified_dataset_entrypoints_and_extras_are_not_packaged():
    project = (ROOT / "pyproject.toml").read_text()
    assert 'ogb = [' not in project
    assert "rid-ogb-molhiv =" not in project
    assert "rid-goodpcba-preflight =" not in project
    assert "rid-goodpcba-smoke =" not in project


def test_real_dataset_workflows_do_not_download_or_train_on_data():
    workflows = ROOT / ".github" / "workflows"
    ogb = (workflows / "ogb-molhiv.yml").read_text().lower()
    assert "workflow_dispatch:" not in ogb
    assert "data-smoke:" not in ogb
    assert "ogb-molhiv.py" not in ogb
    assert not (workflows / "goodpcba-adapter.yml").exists()
    assert not (workflows / "goodpcba-preflight.yml").exists()
    assert not (workflows / "goodpcba-smoke.yml").exists()
