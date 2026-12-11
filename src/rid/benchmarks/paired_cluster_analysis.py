"""Cluster-level confirmatory analysis with conservative Hoeffding bounds.

Input is one row per independent cluster. This module deliberately refuses
duplicate cluster IDs rather than treating nested examples/seeds as independent.
It assumes independent clusters and user-supplied valid outcome bounds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import io
import unicodedata
from pathlib import Path
from typing import Iterable


def _finite(value: str, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _bound(value: float, bounds: tuple[float, float], field: str) -> None:
    low, high = bounds
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError(f"{field} bounds must be finite with lower < upper")
    if value < low or value > high:
        raise ValueError(f"{field}={value} lies outside declared bounds [{low}, {high}]")


def hoeffding_radius(n: int, alpha: float, bounds: tuple[float, float]) -> float:
    if n < 1:
        raise ValueError("at least one independent cluster is required")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    low, high = bounds
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError("bounds must be finite with lower < upper")
    return (high - low) * math.sqrt(-math.log(alpha) / (2.0 * n))


def analyze_cluster_rows(
    rows: Iterable[dict[str, str]],
    *,
    superiority_margin: float,
    retention_margin: float,
    alpha: float = 0.05,
    benefit_bounds: tuple[float, float] = (-1.0, 1.0),
    retention_bounds: tuple[float, float] = (0.0, 1.0),
) -> dict:
    """Analyze equal-weight paired cluster outcomes using Bonferroni Hoeffding bounds.

    Required columns: cluster_id, comparator_loss, rid_loss, retention_damage.
    Positive comparator_loss - rid_loss favors RID. Retention damage is
    nonnegative by convention; its upper confidence bound must be strictly
    below retention_margin. The two one-sided claims share familywise alpha
    through Bonferroni alpha/2 each.
    """
    if not math.isfinite(superiority_margin) or not math.isfinite(retention_margin):
        raise ValueError("decision margins must be finite")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    parsed = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        cluster = row.get("cluster_id", "")
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError(f"row {index}: cluster_id must be non-empty")
        cluster = unicodedata.normalize("NFC", cluster.strip()).casefold()
        if not cluster:
            raise ValueError(f"row {index}: cluster_id must be non-empty after normalization")
        if cluster in seen:
            raise ValueError(f"duplicate cluster_id {cluster!r} after NFC/casefold normalization; aggregate nested observations first")
        seen.add(cluster)
        comparator = _finite(row.get("comparator_loss"), "comparator_loss")
        rid = _finite(row.get("rid_loss"), "rid_loss")
        damage = _finite(row.get("retention_damage"), "retention_damage")
        difference = comparator - rid
        _bound(difference, benefit_bounds, "paired_benefit")
        _bound(damage, retention_bounds, "retention_damage")
        parsed.append((cluster, difference, damage))
    if len(parsed) < 2:
        raise ValueError("at least two independent clusters are required")

    n = len(parsed)
    alpha_each = alpha / 2.0
    if alpha_each <= 0.0:
        raise ValueError("Bonferroni alpha allocation underflowed; refusing an uncertifiable analysis")
    benefit_mean = math.fsum(item[1] for item in parsed) / n
    retention_mean = math.fsum(item[2] for item in parsed) / n
    benefit_radius = hoeffding_radius(n, alpha_each, benefit_bounds)
    retention_radius = hoeffding_radius(n, alpha_each, retention_bounds)
    benefit_lower = benefit_mean - benefit_radius
    retention_upper = retention_mean + retention_radius
    benefit_pass = benefit_lower > superiority_margin
    retention_pass = retention_upper < retention_margin
    return {
        "schema_version": 1,
        "analysis": "equal_weight_independent_cluster_hoeffding",
        "n_independent_clusters": n,
        "familywise_alpha": alpha,
        "bonferroni_alpha_per_claim": alpha_each,
        "future_task_benefit": {
            "definition": "comparator_loss - rid_loss; positive favors RID",
            "declared_bounds": list(benefit_bounds),
            "mean": benefit_mean,
            "one_sided_lower_bound": benefit_lower,
            "hoeffding_radius": benefit_radius,
            "minimum_worthwhile_margin": superiority_margin,
            "passes": benefit_pass,
        },
        "retention_damage": {
            "declared_bounds": list(retention_bounds),
            "mean": retention_mean,
            "one_sided_upper_bound": retention_upper,
            "hoeffding_radius": retention_radius,
            "maximum_acceptable_margin": retention_margin,
            "passes": retention_pass,
        },
        "joint_decision": "PASS" if benefit_pass and retention_pass else "NOT_ESTABLISHED",
        "limitations": [
            "Requires independent clusters; this code cannot establish independence.",
            "Outcome bounds must be justified by the metric, not chosen to improve the result.",
            "Hoeffding bounds may be very conservative and this is not a power calculation.",
            "Missing clusters, exclusions, multiplicity beyond these two claims, and stopping must be preregistered.",
            "This analysis does not verify dataset provenance, query-label custody, or runner correctness.",
        ],
    }


def analyze_csv_bytes(
    raw: bytes,
    *,
    filename: str = "outcomes.csv",
    superiority_margin: float,
    retention_margin: float,
    alpha: float = 0.05,
    benefit_bounds: tuple[float, float] = (-1.0, 1.0),
    retention_bounds: tuple[float, float] = (0.0, 1.0),
) -> dict:
    """Analyze the exact byte sequence whose digest is reported."""
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be valid UTF-8") from exc
    reader = csv.DictReader(io.StringIO(decoded, newline=""))
    required = {"cluster_id", "comparator_loss", "rid_loss", "retention_damage"}
    if reader.fieldnames is None or len(reader.fieldnames) != len(required) or set(reader.fieldnames) != required:
        raise ValueError(f"CSV header must contain exactly: {', '.join(sorted(required))}")
    rows = list(reader)
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(row.get(column) is None for column in required):
            raise ValueError(f"CSV row {row_number} has missing or extra fields")
    result = analyze_cluster_rows(
        rows,
        superiority_margin=superiority_margin,
        retention_margin=retention_margin,
        alpha=alpha,
        benefit_bounds=benefit_bounds,
        retention_bounds=retention_bounds,
    )
    result["input"] = {"filename": filename, "sha256": hashlib.sha256(raw).hexdigest()}
    return result




def analyze_csv(
    path: str | Path,
    *,
    superiority_margin: float,
    retention_margin: float,
    alpha: float = 0.05,
    benefit_bounds: tuple[float, float] = (-1.0, 1.0),
    retention_bounds: tuple[float, float] = (0.0, 1.0),
) -> dict:
    source = Path(path)
    return analyze_csv_bytes(
        source.read_bytes(),
        filename=source.name,
        superiority_margin=superiority_margin,
        retention_margin=retention_margin,
        alpha=alpha,
        benefit_bounds=benefit_bounds,
        retention_bounds=retention_bounds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--superiority-margin", type=float, required=True)
    parser.add_argument("--retention-margin", type=float, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--benefit-bounds", nargs=2, type=float, default=(-1.0, 1.0))
    parser.add_argument("--retention-bounds", nargs=2, type=float, default=(0.0, 1.0))
    parser.add_argument("--output")
    args = parser.parse_args()
    result = analyze_csv(
        args.csv_path,
        superiority_margin=args.superiority_margin,
        retention_margin=args.retention_margin,
        alpha=args.alpha,
        benefit_bounds=tuple(args.benefit_bounds),
        retention_bounds=tuple(args.retention_bounds),
    )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
