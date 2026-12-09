from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_stable_and_research_release_workflows_are_validation_only():
    for name in ("release.yml", "research-release.yml"):
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        lowered = text.lower()
        assert "workflow_dispatch:" in text
        assert "\n  push:" not in text
        assert "contents: read" in text
        assert "contents: write" not in lowered
        assert "packages: write" not in lowered
        assert "pypa/gh-action-pypi-publish" not in lowered
        assert "softprops/action-gh-release" not in lowered
        assert "github.rest.git.updateref" not in lowered
        assert "git push" not in lowered


def test_release_validators_only_accept_existing_immutable_tags():
    stable = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    research = (WORKFLOWS / "research-release.yml").read_text(encoding="utf-8")

    assert 'git show-ref --verify --quiet "refs/tags/$RELEASE_TAG"' in stable
    assert 'git show-ref --verify --quiet "refs/tags/$RELEASE_TAG"' in research
    assert "git merge-base --is-ancestor" in stable
    assert "git merge-base --is-ancestor" in research
    assert "force: true" not in stable
    assert "force: true" not in research


def test_stable_release_validation_requires_protected_main_and_read_only_admin_token():
    stable = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert "RID_PROTECTION_AUDIT_TOKEN" in stable
    assert "branches/main/protection" in stable
    assert "required_pull_request_reviews" in stable
    assert "required_status_checks" in stable
    assert "enforce_admins.enabled == true" in stable
    assert "allow_force_pushes.enabled == false" in stable
    assert "allow_deletions.enabled == false" in stable
    assert "administration: write" not in stable
    assert "contents: write" not in stable


def test_release_workflow_actions_are_pinned_to_full_commit_shas():
    for name in ("release.yml", "research-release.yml"):
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        references = re.findall(r"(?m)^\s*uses:\s*([^\s#]+)", text)
        assert references, name
        for reference in references:
            assert re.search(r"@[0-9a-f]{40}$", reference), (
                f"{name} has a mutable or non-immutable action reference: {reference}"
            )


def test_research_release_does_not_install_retired_ogb_extra_or_publish():
    research = (WORKFLOWS / "research-release.yml").read_text(encoding="utf-8").lower()
    assert "ridpy[ogb]" not in research
    assert ".[dev,gnn,ogb]" not in research
    assert "actions/download-artifact" not in research
    assert "actions/upload-artifact" not in research
