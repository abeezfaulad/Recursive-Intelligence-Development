"""S4 v2: fixed-development-quality resource curves.

Synthetic benchmark harness only. Query data are evaluated after the
training-size choice is frozen from development data.
"""
from __future__ import annotations
import math
import statistics
import time
import tracemalloc
import numpy as np


def _design(x, relational, pairs):
    if not relational:
        return x
    products = np.column_stack([x[:, left] * x[:, right] for left, right in pairs])
    return np.column_stack((x, products))


def _fit_predict(x_train, y_train, x_eval, *, relational, pairs, ridge):
    train = _design(x_train, relational, pairs)
    evaluation = _design(x_eval, relational, pairs)
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    train, evaluation = (train-mean)/scale, (evaluation-mean)/scale
    train = np.column_stack((np.ones(len(train)), train))
    evaluation = np.column_stack((np.ones(len(evaluation)), evaluation))
    penalty = np.eye(train.shape[1]) * ridge
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(train.T @ train + penalty, train.T @ y_train)
    return evaluation @ coefficients


def run_s4_fixed_quality(*, seeds=20, train_sizes=(64,128,256,512),
                         development_size=512, query_size=512,
                         quality_target=0.20, repetitions=7, ridge=0.1):
    """Select sample size on development MSE, then evaluate query exactly once."""
    sizes = tuple(int(v) for v in train_sizes)
    if seeds < 2 or repetitions < 3:
        raise ValueError("S4 needs at least two seeds and three repetitions")
    if not sizes or any(v < 16 for v in sizes) or tuple(sorted(set(sizes))) != sizes:
        raise ValueError("train_sizes must be unique, strictly increasing integers >=16")
    if development_size < 32 or query_size < 32:
        raise ValueError("development_size and query_size must be >=32")
    if not math.isfinite(quality_target) or quality_target <= 0:
        raise ValueError("quality_target must be finite and positive")
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")

    pairs = ((0,1),(2,3),(4,5))
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(20261209 + seed)
        dimension = 12
        weights = rng.normal(scale=0.35, size=dimension)
        def sample(count):
            x = rng.normal(size=(count, dimension))
            y = x @ weights + 0.4*x[:,0]*x[:,1] + rng.normal(scale=0.12,size=count)
            return x,y
        x_train,y_train = sample(max(sizes))
        x_dev,y_dev = sample(development_size)
        x_query,y_query = sample(query_size)
        for method,relational in (("linear",False),("relational",True)):
            curve=[]
            for size in sizes:
                pred=_fit_predict(x_train[:size],y_train[:size],x_dev,
                                  relational=relational,pairs=pairs,ridge=ridge)
                curve.append((size,float(np.mean((pred-y_dev)**2))))
            selected=next((item for item in curve if item[1] <= quality_target),curve[-1])
            selected_size,dev_loss=selected
            def operation():
                return _fit_predict(x_train[:selected_size],y_train[:selected_size],x_dev,
                                    relational=relational,pairs=pairs,ridge=ridge)
            operation()
            if tracemalloc.is_tracing():
                raise RuntimeError("S4 requires tracemalloc to be inactive")
            timings=[]
            tracemalloc.start()
            try:
                for _ in range(repetitions):
                    started=time.perf_counter()
                    operation()
                    timings.append(time.perf_counter()-started)
                _,peak=tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            # Query data first enter the evaluation after development selection.
            query_pred=_fit_predict(x_train[:selected_size],y_train[:selected_size],x_query,
                                    relational=relational,pairs=pairs,ridge=ridge)
            rows.append({
                "seed":seed,"method":method,"selected_train_rows":selected_size,
                "quality_target":float(quality_target),
                "quality_target_met_on_development":bool(dev_loss<=quality_target),
                "development_mse_at_selected_size":dev_loss,
                "query_mse":float(np.mean((query_pred-y_query)**2)),
                "median_fit_plus_dev_predict_seconds":statistics.median(timings),
                "timing_repetitions":repetitions,"peak_traced_python_bytes":int(peak),
                "parameter_count_including_intercept":int(dimension+1+(len(pairs) if relational else 0)),
                "measurement_scope":"synthetic CPU fit+development prediction; Python tracemalloc; no FLOPs/energy claim",
            })
    paired={}
    for metric in ("selected_train_rows","median_fit_plus_dev_predict_seconds",
                   "peak_traced_python_bytes","query_mse"):
        delta=[
            next(r[metric] for r in rows if r["seed"]==seed and r["method"]=="relational")
            - next(r[metric] for r in rows if r["seed"]==seed and r["method"]=="linear")
            for seed in range(seeds)
        ]
        mean=statistics.fmean(delta)
        se=statistics.stdev(delta)/math.sqrt(seeds)
        paired[metric+"_relational_minus_linear"]={
            "mean":mean,"seed_level_normal_95_interval":[mean-1.96*se,mean+1.96*se]
        }
    summary={
        "seeds":seeds,"independent_seed_units":seeds,"quality_target":float(quality_target),
        "linear_target_rate":statistics.fmean(float(r["quality_target_met_on_development"]) for r in rows if r["method"]=="linear"),
        "relational_target_rate":statistics.fmean(float(r["quality_target_met_on_development"]) for r in rows if r["method"]=="relational"),
        "paired_differences":paired,
        "warning":"Exploratory synthetic fixed-quality resource curve; not real-data or hardware-general efficiency evidence.",
    }
    return rows,summary
