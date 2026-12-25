"""Deterministic evaluation metrics, paired model comparison, and feature drift."""
from __future__ import annotations

import math
import random
from collections.abc import Mapping
from .tensor import Tensor


def _finite(tensor: Tensor, name: str) -> list[float]:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a Tensor")
    values = [float(value) for value in tensor.to_flat_list()]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain finite non-empty values")
    return values


def regression_metrics(predictions: Tensor, targets: Tensor) -> dict[str, float]:
    if not isinstance(predictions, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("predictions and targets must be Tensors")
    if predictions.shape != targets.shape or not predictions.numel:
        raise ValueError("prediction and target shapes must match and be non-empty")
    p, y = _finite(predictions, "predictions"), _finite(targets, "targets")
    errors = [a - b for a, b in zip(p, y, strict=True)]
    mae = sum(abs(v) for v in errors) / len(errors)
    mse = sum(v * v for v in errors) / len(errors)
    mean = sum(y) / len(y)
    total = sum((v - mean) ** 2 for v in y)
    residual = sum(v * v for v in errors)
    return {"mae": mae, "mse": mse, "rmse": math.sqrt(mse),
            "r2": 1.0 - residual / total if total else (1.0 if residual == 0 else 0.0)}


def classification_metrics(predictions: Tensor, targets: Tensor, *,
                           num_classes: int | None = None, logits: bool = False) -> dict:
    if not isinstance(predictions, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("predictions and targets must be Tensors")
    pvals, yvals = _finite(predictions, "predictions"), _finite(targets, "targets")
    if targets.rank != 1 or any(not v.is_integer() or v < 0 for v in yvals):
        raise ValueError("targets must be rank-1 non-negative integer class IDs")
    if logits:
        if predictions.rank != 2 or predictions.shape[0] != len(yvals) or predictions.shape[1] < 2:
            raise ValueError("logits must have shape (samples, classes>=2)")
        width = predictions.shape[1]
        predicted = [max(range(width), key=lambda k: pvals[i * width + k])
                     for i in range(len(yvals))]
    else:
        if predictions.rank != 1 or predictions.shape[0] != len(yvals):
            raise ValueError("predictions must be rank-1 class IDs matching targets")
        if any(not v.is_integer() or v < 0 for v in pvals):
            raise ValueError("predictions must be non-negative integer class IDs")
        predicted = [int(v) for v in pvals]
    actual = [int(v) for v in yvals]
    classes = max(max(actual), max(predicted)) + 1 if num_classes is None else num_classes
    if type(classes) is not int or classes < 2 or max(actual + predicted) >= classes:
        raise ValueError("num_classes must be at least two and cover all observed classes")
    matrix = [[0] * classes for _ in range(classes)]
    for truth, guess in zip(actual, predicted, strict=True):
        matrix[truth][guess] += 1
    precision, recall, f1 = [], [], []
    for label in range(classes):
        tp = matrix[label][label]
        fp = sum(matrix[row][label] for row in range(classes) if row != label)
        fn = sum(matrix[label][col] for col in range(classes) if col != label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        precision.append(prec); recall.append(rec)
        f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"accuracy": sum(a == b for a, b in zip(actual, predicted, strict=True)) / len(actual),
            "macro_precision": sum(precision) / classes,
            "macro_recall": sum(recall) / classes,
            "macro_f1": sum(f1) / classes,
            "confusion_matrix": tuple(tuple(row) for row in matrix), "support": len(actual)}


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = int(position); high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def compare_regression_models(candidate: Tensor, champion: Tensor, targets: Tensor, *,
                              confidence: float = 0.95, bootstrap_samples: int = 2000,
                              seed: int = 0) -> dict:
    if (not all(isinstance(t, Tensor) for t in (candidate, champion, targets))
            or candidate.shape != targets.shape or champion.shape != targets.shape
            or not targets.numel):
        raise ValueError("candidate, champion, and targets must have equal non-empty shapes")
    if (type(bootstrap_samples) is not int or bootstrap_samples < 100
            or type(seed) is not int or type(confidence) not in (int, float)
            or not math.isfinite(confidence) or not 0 < confidence < 1):
        raise ValueError("invalid bootstrap configuration")
    c, h, y = (_finite(candidate, "candidate"), _finite(champion, "champion"),
               _finite(targets, "targets"))
    deltas = [abs(a - t) - abs(b - t) for a, b, t in zip(c, h, y, strict=True)]
    rng = random.Random(seed); n = len(deltas)
    samples = [sum(deltas[rng.randrange(n)] for _ in range(n)) / n
               for _ in range(bootstrap_samples)]
    tail = (1 - confidence) / 2
    lower, upper = _quantile(samples, tail), _quantile(samples, 1 - tail)
    decision = "candidate_better" if upper < 0 else (
        "candidate_worse" if lower > 0 else "inconclusive")
    return {"mean_absolute_error_delta": sum(deltas) / n,
            "confidence_interval": (lower, upper), "confidence": float(confidence),
            "bootstrap_samples": bootstrap_samples, "seed": seed, "decision": decision}


def feature_drift(reference: Tensor, current: Tensor, *, bins: int = 10,
                  threshold: float = 0.2, smoothing: float = 1e-6) -> dict:
    if (not isinstance(reference, Tensor) or not isinstance(current, Tensor)
            or reference.rank != 2 or current.rank != 2 or reference.shape[1] != current.shape[1]
            or reference.shape[0] == 0 or current.shape[0] == 0):
        raise ValueError("reference and current must be non-empty rank-2 tensors with equal feature width")
    if type(bins) is not int or bins < 2:
        raise ValueError("bins must be >= 2")
    if (type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0
            or type(smoothing) not in (int, float) or not math.isfinite(smoothing) or smoothing <= 0):
        raise ValueError("invalid drift threshold or smoothing")
    ref, cur = _finite(reference, "reference"), _finite(current, "current")
    nr, nc, width = reference.shape[0], current.shape[0], reference.shape[1]
    reports = []
    for feature in range(width):
        a = [ref[i * width + feature] for i in range(nr)]
        b = [cur[i * width + feature] for i in range(nc)]
        low, high = min(a), max(a)
        if high == low:
            delta = max(1.0, abs(low)) * 1e-9
            low -= delta; high += delta
        step = (high - low) / bins
        ca, cb = [0] * bins, [0] * bins
        for value in a:
            ca[min(bins - 1, max(0, int((value - low) / step)))] += 1
        for value in b:
            cb[min(bins - 1, max(0, int((value - low) / step)))] += 1
        psi = 0.0
        for x, z in zip(ca, cb, strict=True):
            p = (x + smoothing) / (nr + smoothing * bins)
            q = (z + smoothing) / (nc + smoothing * bins)
            psi += (q - p) * math.log(q / p)
        reports.append({"feature": feature, "psi": psi, "drifted": psi >= threshold})
    return {"features": tuple(reports),
            "drifted_features": tuple(x["feature"] for x in reports if x["drifted"]),
            "threshold": float(threshold), "bins": bins}




def classification_calibration(probabilities: Tensor, targets: Tensor, *,
                                bins: int = 10, logits: bool = False) -> dict:
    """Return multiclass expected calibration error and Brier score."""
    if not isinstance(probabilities, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("probabilities and targets must be Tensors")
    if (probabilities.rank != 2 or targets.rank != 1
            or probabilities.shape[0] != targets.shape[0]
            or probabilities.shape[0] == 0 or probabilities.shape[1] < 2):
        raise ValueError("probabilities/logits must be (samples, classes) and targets (samples,)")
    if type(bins) is not int or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    raw = _finite(probabilities, "probabilities")
    labels_raw = _finite(targets, "targets")
    if any(not value.is_integer() or value < 0 or value >= probabilities.shape[1]
           for value in labels_raw):
        raise ValueError("targets must be valid non-negative class IDs")
    samples, classes = probabilities.shape
    rows = []
    for row in range(samples):
        values = raw[row * classes:(row + 1) * classes]
        if logits:
            maximum = max(values)
            exponents = [math.exp(value - maximum) for value in values]
            total = sum(exponents)
            row_values = [value / total for value in exponents]
        else:
            if any(value < 0 or value > 1 for value in values):
                raise ValueError("probabilities must lie in [0, 1]")
            if not math.isclose(sum(values), 1.0, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError("each probability row must sum to one")
            row_values = values
        rows.append(row_values)
    labels = [int(value) for value in labels_raw]
    counts = [0] * bins
    confidence_sum = [0.0] * bins
    correct_sum = [0.0] * bins
    brier_total = 0.0
    for row, label in zip(rows, labels, strict=True):
        predicted = max(range(classes), key=lambda index: row[index])
        confidence = row[predicted]
        bucket = min(bins - 1, int(confidence * bins))
        counts[bucket] += 1
        confidence_sum[bucket] += confidence
        correct_sum[bucket] += float(predicted == label)
        brier_total += sum((value - float(index == label)) ** 2
                           for index, value in enumerate(row))
    ece = 0.0
    records = []
    for index, count in enumerate(counts):
        if count:
            accuracy = correct_sum[index] / count
            average_confidence = confidence_sum[index] / count
            ece += count / samples * abs(accuracy - average_confidence)
        else:
            accuracy = average_confidence = 0.0
        records.append({"bin": index, "count": count, "accuracy": accuracy,
                        "confidence": average_confidence})
    return {"ece": ece, "brier_score": brier_total / samples,
            "bins": tuple(records), "support": samples}


class ReliabilityPolicy:
    """Explicit threshold policy; missing metrics fail closed."""

    def __init__(self, *, minimum_accuracy: float | None = None,
                 maximum_mae: float | None = None,
                 maximum_drift_psi: float | None = None,
                 maximum_ece: float | None = None,
                 maximum_brier_score: float | None = None) -> None:
        for name, value in (("minimum_accuracy", minimum_accuracy),
                            ("maximum_mae", maximum_mae),
                            ("maximum_drift_psi", maximum_drift_psi),
                            ("maximum_ece", maximum_ece),
                            ("maximum_brier_score", maximum_brier_score)):
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if minimum_accuracy is not None and minimum_accuracy > 1:
            raise ValueError("minimum_accuracy cannot exceed one")
        if any(value is not None and value > 1 for value in (maximum_ece, maximum_brier_score)):
            raise ValueError("calibration thresholds cannot exceed one")
        self.minimum_accuracy, self.maximum_mae = minimum_accuracy, maximum_mae
        self.maximum_drift_psi = maximum_drift_psi
        self.maximum_ece, self.maximum_brier_score = maximum_ece, maximum_brier_score

    def assess(self, metrics: Mapping, drift: Mapping | None = None) -> dict:
        if not isinstance(metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        checks = {}
        if self.minimum_accuracy is not None:
            v = metrics.get("accuracy")
            checks["minimum_accuracy"] = (isinstance(v, (int, float))
                and math.isfinite(v) and v >= self.minimum_accuracy)
        if self.maximum_mae is not None:
            v = metrics.get("mae")
            checks["maximum_mae"] = (isinstance(v, (int, float))
                and math.isfinite(v) and v <= self.maximum_mae)
        if self.maximum_drift_psi is not None:
            records = drift.get("features") if isinstance(drift, Mapping) else None
            vals = [r.get("psi") for r in records] if isinstance(records, (tuple, list)) else []
            checks["maximum_drift_psi"] = bool(vals) and all(
                isinstance(v, (int, float)) and math.isfinite(v) and v <= self.maximum_drift_psi
                for v in vals)
        if self.maximum_ece is not None:
            value = metrics.get("ece")
            checks["maximum_ece"] = (isinstance(value, (int, float))
                and math.isfinite(value) and value <= self.maximum_ece)
        if self.maximum_brier_score is not None:
            value = metrics.get("brier_score")
            checks["maximum_brier_score"] = (isinstance(value, (int, float))
                and math.isfinite(value) and value <= self.maximum_brier_score)
        return {"passed": all(checks.values()), "checks": checks,
                "failed_checks": tuple(k for k, v in checks.items() if not v)}


__all__ = ("regression_metrics", "classification_metrics", "compare_regression_models",
           "feature_drift", "classification_calibration", "ReliabilityPolicy")
