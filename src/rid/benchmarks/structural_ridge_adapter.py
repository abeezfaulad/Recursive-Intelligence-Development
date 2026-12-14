"""Backend-independent structural-to-learner adapter for few-shot regression.

This adapter is a small executable integration fixture, not a production GNN
adapter or scientific validation. It materializes immutable StructuralGraph
edits into fixed-width graph-conditioned sample features and adapts a fresh
closed-form ridge learner using support data only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real
from typing import Sequence

from rid.adapt import RidgeFewShotRegressor
from rid.benchmarks.structural_intervention import (
    StructuralGraph,
    apply_intervention,
    intervention_from_candidate,
)
from rid.core.evaluation import Candidate
from rid.core.ridge_certificate import (
    add_decimal_upper_bounds,
    certify_ridge_minimizer_stability,
    certify_ridge_solver_residual,
)


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite real numbers")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must contain finite real numbers")
    return result


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RegressionBatch:
    """A labelled support or evaluation partition with stable example IDs."""

    example_ids: tuple[str, ...]
    features: tuple[tuple[float, ...], ...]
    targets: tuple[float, ...]

    def __init__(
        self,
        example_ids: Sequence[str],
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
    ) -> None:
        ids = tuple(example_ids)
        if not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("example_ids must contain non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("example_ids must be unique within a batch")
        try:
            rows = tuple(tuple(_finite(value, "features") for value in row) for row in features)
            ys = tuple(_finite(value, "targets") for value in targets)
        except TypeError as exc:
            raise ValueError("features and targets must be finite numeric sequences") from exc
        if len(rows) != len(ids) or len(ys) != len(ids):
            raise ValueError("IDs, feature rows, and targets must have equal lengths")
        if not rows or not rows[0]:
            raise ValueError("each batch needs at least one feature per example")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("feature rows must have a consistent width")
        object.__setattr__(self, "example_ids", ids)
        object.__setattr__(self, "features", rows)
        object.__setattr__(self, "targets", ys)

    @property
    def feature_count(self) -> int:
        return len(self.features[0])


@dataclass(frozen=True)
class AdaptationTrace:
    """Auditable evidence that a candidate graph reached a fresh learner."""

    candidate_id: str
    before_graph_hash: str
    adapted_graph_hash: str
    support_example_ids: tuple[str, ...]
    support_input_hash: str
    adapted_input_hash: str
    initial_model_hash: str
    adapted_model_hash: str
    fit_calls: int
    query_mse: float | None = None


class StructuralRidgeAdapter:
    """Apply graph candidates and adapt a fresh ridge learner on fixed support.

    The relation vocabulary is fixed at construction, so every candidate has
    identical input dimensionality. Graph summaries are combined with sample
    features and their products; this makes the learner input depend on the
    edited structure instead of merely recording a graph hash.
    """

    def __init__(
        self,
        base_graph: StructuralGraph,
        *,
        relation_vocabulary: Sequence[str],
        no_change_candidate_id: str = "no-change",
        alpha: float = 1.0,
    ) -> None:
        if not isinstance(base_graph, StructuralGraph):
            raise TypeError("base_graph must be a StructuralGraph")
        vocabulary = tuple(relation_vocabulary)
        if not vocabulary or any(not isinstance(x, str) or not x.strip() for x in vocabulary):
            raise ValueError("relation_vocabulary must contain non-empty strings")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("relation_vocabulary values must be unique")
        if not isinstance(no_change_candidate_id, str) or not no_change_candidate_id.strip():
            raise ValueError("no_change_candidate_id must be non-empty")
        self.base_graph = base_graph
        self.relation_vocabulary = vocabulary
        self.no_change_candidate_id = no_change_candidate_id
        self.alpha = _finite(alpha, "alpha")
        if self.alpha <= 0:
            raise ValueError("alpha must be strictly positive")
        self._initial_model_hash = _digest({
            "estimator": "RidgeFewShotRegressor",
            "alpha": self.alpha,
            "fit_intercept": True,
            "state": "unfitted",
        })

    def materialize(self, candidate: Candidate) -> StructuralGraph:
        """Decode and apply one candidate to the immutable episode base graph."""
        if not isinstance(candidate, Candidate):
            raise TypeError("candidate must be a Candidate")
        if candidate.candidate_id == self.no_change_candidate_id:
            return self.base_graph
        intervention = intervention_from_candidate(candidate)
        if intervention.candidate_id != candidate.candidate_id:
            raise ValueError("candidate ID and intervention payload ID do not match")
        result = apply_intervention(self.base_graph, intervention)
        if result.before_hash != self.base_graph.canonical_hash():
            raise RuntimeError("intervention did not start from the immutable base graph")
        if result.after_hash != result.graph.canonical_hash():
            raise RuntimeError("intervention graph hash does not match materialized graph")
        return result.graph

    def graph_features(self, graph: StructuralGraph) -> tuple[float, ...]:
        """Encode graph counts/weights in a fixed vocabulary-defined layout."""
        if not isinstance(graph, StructuralGraph):
            raise TypeError("graph must be a StructuralGraph")
        unknown = sorted({edge.relation for edge in graph.relationships} - set(self.relation_vocabulary))
        if unknown:
            raise ValueError(f"graph contains relations outside the frozen vocabulary: {unknown}")
        values = [float(len(graph.nodes)), float(len(graph.relationships))]
        for relation in self.relation_vocabulary:
            matching = [edge for edge in graph.relationships if edge.relation == relation]
            values.extend((float(len(matching)), fsum(edge.weight for edge in matching)))
        return tuple(values)

    def _model_inputs(
        self, graph: StructuralGraph, batch: RegressionBatch
    ) -> tuple[tuple[float, ...], ...]:
        graph_vector = self.graph_features(graph)
        rows = []
        for sample in batch.features:
            # Fixed width across all candidate graphs; structural features are
            # explicit inputs and interact with every sample feature.
            interactions = tuple(x * g for x in sample for g in graph_vector)
            rows.append(tuple(sample) + graph_vector + interactions)
        return tuple(rows)

    def certify_stability_pair(
        self,
        continuous_candidate: Candidate,
        reference_candidate: Candidate,
        support: RegressionBatch,
    ) -> dict[str, str | bool | int]:
        """Certify M4 minimizer stability for two candidates on one support set.

        The certificate covers the exact centered float feature matrices
        materialized here. It does not certify graph-feature semantics,
        source-data provenance, or centering error relative to ideal reals.
        """
        if not isinstance(support, RegressionBatch):
            raise TypeError("support must be a RegressionBatch")
        continuous_graph = self.materialize(continuous_candidate)
        reference_graph = self.materialize(reference_candidate)
        continuous_x = self._model_inputs(continuous_graph, support)
        reference_x = self._model_inputs(reference_graph, support)
        n = len(support.example_ids)
        width = support.feature_count + len(self.graph_features(continuous_graph)) * (support.feature_count + 1)
        if len(continuous_x) != n or len(reference_x) != n:
            raise RuntimeError("paired support feature construction changed row count")
        if any(len(row) != width for row in (*continuous_x, *reference_x)):
            raise RuntimeError("paired support feature construction changed feature width")
        means_c = tuple(fsum(row[j] for row in continuous_x) / n for j in range(width))
        means_r = tuple(fsum(row[j] for row in reference_x) / n for j in range(width))
        # M4 compares structures using a common centered support-label vector.
        # Each design is centered by its own column means, matching fit().
        centered_c = tuple(tuple(row[j] - means_c[j] for j in range(width)) for row in continuous_x)
        centered_r = tuple(tuple(row[j] - means_r[j] for j in range(width)) for row in reference_x)
        target_mean = fsum(support.targets) / n
        centered_y = tuple(value - target_mean for value in support.targets)
        result = certify_ridge_minimizer_stability(
            centered_c, centered_r, centered_y, alpha=self.alpha
        )
        # Fit the same centered systems used by RidgeFewShotRegressor.fit.
        # fit_intercept=False avoids a second centering pass; the matrices and
        # labels above are already centered using the adapter's fit convention.
        continuous_fit = RidgeFewShotRegressor(
            self.alpha, fit_intercept=False
        ).fit(centered_c, centered_y)
        reference_fit = RidgeFewShotRegressor(
            self.alpha, fit_intercept=False
        ).fit(centered_r, centered_y)
        continuous_residual = certify_ridge_solver_residual(
            centered_c, centered_y, continuous_fit.coef_, alpha=self.alpha
        )
        reference_residual = certify_ridge_solver_residual(
            centered_r, centered_y, reference_fit.coef_, alpha=self.alpha
        )
        minimizer_distance = result["coefficient_distance_upper"]
        computed_distance = add_decimal_upper_bounds(
            minimizer_distance,
            continuous_residual["solver_coefficient_error_upper"],
            reference_residual["solver_coefficient_error_upper"],
        )
        return {
            **result,
            "exact_minimizer_distance_upper": minimizer_distance,
            "continuous_solver_gradient_residual_upper": continuous_residual["gradient_residual_norm_upper"],
            "continuous_solver_error_upper": continuous_residual["solver_coefficient_error_upper"],
            "reference_solver_gradient_residual_upper": reference_residual["gradient_residual_norm_upper"],
            "reference_solver_error_upper": reference_residual["solver_coefficient_error_upper"],
            "coefficient_distance_upper": computed_distance,
            "solver_error_basis": "exact rational gradient residual plus strong-convexity error bound",
            "continuous_candidate_id": continuous_candidate.candidate_id,
            "reference_candidate_id": reference_candidate.candidate_id,
            "support_ids_sha256": _digest(support.example_ids),
            "centering": "per-candidate feature means; common support-target mean",
        }

    def adapt_and_score(
        self,
        candidate: Candidate,
        support: RegressionBatch,
        evaluation: RegressionBatch,
    ) -> AdaptationTrace:
        """Fit a fresh learner on support only and score a separate partition."""
        if not isinstance(support, RegressionBatch) or not isinstance(evaluation, RegressionBatch):
            raise TypeError("support and evaluation must be RegressionBatch values")
        if support.feature_count != evaluation.feature_count:
            raise ValueError("support and evaluation feature dimensions must match")
        if set(support.example_ids) & set(evaluation.example_ids):
            raise ValueError("support and evaluation example IDs must be disjoint")
        graph = self.materialize(candidate)
        support_x = self._model_inputs(graph, support)
        evaluation_x = self._model_inputs(graph, evaluation)
        support_hash = _digest({
            "ids": support.example_ids,
            "features": support_x,
            "targets": support.targets,
        })
        evaluation_hash = _digest({
            "ids": evaluation.example_ids,
            "features": evaluation_x,
        })
        learner = RidgeFewShotRegressor(self.alpha)
        learner.fit(support_x, support.targets)
        predictions = learner.predict(evaluation_x)
        mse = fsum((prediction - target) ** 2 for prediction, target in zip(predictions, evaluation.targets)) / len(predictions)
        model_hash = _digest({
            "coefficients": learner.coef_,
            "intercept": learner.intercept_,
            "n_support": learner.n_support_,
        })
        return AdaptationTrace(
            candidate_id=candidate.candidate_id,
            before_graph_hash=self.base_graph.canonical_hash(),
            adapted_graph_hash=graph.canonical_hash(),
            support_example_ids=support.example_ids,
            support_input_hash=support_hash,
            adapted_input_hash=evaluation_hash,
            initial_model_hash=self._initial_model_hash,
            adapted_model_hash=model_hash,
            fit_calls=1,
            query_mse=mse,
        )

    def measure_candidate(
        self,
        candidate: Candidate,
        support: RegressionBatch,
        future_partition: Sequence[RegressionBatch],
        retention: Sequence[RegressionBatch],
    ) -> dict[str, tuple[float, ...]]:
        """Return paired future gains and old-task damages versus no-change."""
        future = tuple(future_partition)
        old = tuple(retention)
        if len(future) < 2 or len(old) < 2:
            raise ValueError("future and retention partitions each need at least two tasks")
        baseline = Candidate(
            self.no_change_candidate_id,
            "fixed-structure no-change control",
            payload="",
        )
        future_gains = []
        for task in future:
            baseline_loss = self.adapt_and_score(baseline, support, task).query_mse
            candidate_loss = self.adapt_and_score(candidate, support, task).query_mse
            assert baseline_loss is not None and candidate_loss is not None
            future_gains.append(baseline_loss - candidate_loss)
        old_damages = []
        for task in old:
            baseline_loss = self.adapt_and_score(baseline, support, task).query_mse
            candidate_loss = self.adapt_and_score(candidate, support, task).query_mse
            assert baseline_loss is not None and candidate_loss is not None
            old_damages.append(candidate_loss - baseline_loss)
        return {
            "future_gains": tuple(future_gains),
            "old_task_damages": tuple(old_damages),
        }

    def query_evaluator(
        self, candidate: Candidate, support: RegressionBatch, query: RegressionBatch
    ) -> float:
        """Evaluate query labels only after the episode runner freezes selection."""
        result = self.adapt_and_score(candidate, support, query)
        assert result.query_mse is not None
        return result.query_mse


__all__ = ["AdaptationTrace", "RegressionBatch", "StructuralRidgeAdapter"]
