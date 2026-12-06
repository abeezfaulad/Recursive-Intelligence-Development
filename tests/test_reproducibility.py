import json

import pytest

from rid.benchmarks.reproducibility import (
    create_run_manifest,
    verify_run_manifest,
)


def test_run_manifest_captures_and_verifies_inputs(tmp_path):
    config = tmp_path / "study.json"
    data = tmp_path / "episodes.csv"
    manifest = tmp_path / "run-manifest.json"
    config.write_text(json.dumps({"lr": 0.01, "episodes": 10}), encoding="utf-8")
    data.write_text("task,label\nA,1\nB,0\n", encoding="utf-8")
    revision = "a" * 40

    captured = create_run_manifest(
        manifest,
        config_path=config,
        data_paths=[data],
        code_revision=revision,
        seed=17,
        command="python -m rid.benchmarks.synthetic --seeds 17",
    )
    assert captured["seed"] == 17
    assert captured["config"]["sha256"]
    verified = verify_run_manifest(
        manifest, config_path=config, data_paths=[data],
        expected_revision=revision,
    )
    assert verified["verified"] is True


def test_run_manifest_is_write_once(tmp_path):
    config = tmp_path / "study.json"
    data = tmp_path / "episodes.csv"
    manifest = tmp_path / "manifest.json"
    config.write_text("{}", encoding="utf-8")
    data.write_text("x\n", encoding="utf-8")
    kwargs = dict(config_path=config, data_paths=[data],
                  code_revision="b" * 40, seed=1, command="run")
    create_run_manifest(manifest, **kwargs)
    with pytest.raises(FileExistsError):
        create_run_manifest(manifest, **kwargs)


def test_run_manifest_detects_data_or_config_mutation(tmp_path):
    config = tmp_path / "study.json"
    data = tmp_path / "episodes.csv"
    manifest = tmp_path / "manifest.json"
    config.write_text("{}", encoding="utf-8")
    data.write_text("x\n", encoding="utf-8")
    create_run_manifest(
        manifest, config_path=config, data_paths=[data],
        code_revision="c" * 40, seed=2, command="run",
    )
    data.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="data file does not match"):
        verify_run_manifest(manifest, config_path=config, data_paths=[data])


def test_run_manifest_rejects_unpinned_revision_and_missing_data(tmp_path):
    config = tmp_path / "study.json"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="full 40- or 64-character"):
        create_run_manifest(
            tmp_path / "manifest.json", config_path=config, data_paths=[],
            code_revision="main", seed=0, command="run",
        )
