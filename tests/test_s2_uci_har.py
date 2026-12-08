from pathlib import Path

import numpy as np

from rid.benchmarks.s2_uci_har import METHODS, run_uci_har_s2


FEATURE_NAMES = [
    "tBodyAcc-mean()-X",
    "tBodyAcc-mean()-Y",
    "tBodyAcc-mean()-Z",
    "tGravityAcc-mean()-X",
    "tGravityAcc-mean()-Y",
    "tBodyGyro-mean()-X",
    "tBodyGyro-mean()-Y",
    "tBodyGyro-mean()-Z",
]


def _write_split(root: Path, split: str, x, y, subjects):
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / f"X_{split}.txt", x, fmt="%.8f")
    np.savetxt(folder / f"y_{split}.txt", y, fmt="%d")
    np.savetxt(folder / f"subject_{split}.txt", subjects, fmt="%d")


def _make_fixture(root: Path):
    names = FEATURE_NAMES + [f"feature-{i}" for i in range(561 - len(FEATURE_NAMES))]
    (root / "features.txt").write_text(
        "\n".join(f"{i + 1} {name}" for i, name in enumerate(names)) + "\n"
    )
    rng = np.random.default_rng(17)
    def samples(subjects, per_class):
        xs, ys, ss = [], [], []
        for subject in subjects:
            for label in range(6):
                block = rng.normal(0, 0.15, size=(per_class, 561))
                block[:, label] += 0.5
                xs.append(block)
                ys.extend([label + 1] * per_class)
                ss.extend([subject] * per_class)
        return np.vstack(xs), np.asarray(ys), np.asarray(ss)
    _write_split(root, "train", *samples([1, 2], 12))
    _write_split(root, "test", *samples([3], 10))


def test_uci_har_s2_runs_subject_disjoint_incremental_pilot(tmp_path):
    _make_fixture(tmp_path)
    rows, summary, paired, metadata = run_uci_har_s2(
        tmp_path, seeds=2, epochs=1, batch_size=32
    )
    assert len(rows) == 2 * len(METHODS)
    assert {row["method"] for row in summary} == set(METHODS)
    assert len(paired) == 5 * 4
    assert metadata["official_train_test_subject_split_preserved"] is True
    assert metadata["training_subject_count"] == 2
    assert metadata["external_test_subject_count"] == 1
    for row in rows:
        assert row["matched_feature_count"] is True
        assert row["rid_added_features"] == row["control_added_features"]
        assert np.isfinite(row["mean_forgetting"])
        assert np.isfinite(row["final_external_subject_risk"])
