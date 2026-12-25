"""Phase 36 evaluation and reliability qualification."""
import pytest
from rid_v3 import TensorEngine
from rid_v3.evaluation import (ReliabilityPolicy, classification_metrics,
    compare_regression_models, feature_drift, regression_metrics)


def test_regression_metrics():
    e=TensorEngine(4*1024*1024)
    result=regression_metrics(e.tensor([1.,3.,2.],(3,)),e.tensor([1.,2.,4.],(3,)))
    assert result["mae"] == pytest.approx(4/3)
    assert result["mse"] == pytest.approx(5/3)


def test_classification_logits_confusion_matrix():
    e=TensorEngine(4*1024*1024)
    result=classification_metrics(e.tensor([3,1,0,0,3,1,0,2,3],(3,3)),
        e.tensor([0,1,2],(3,)),logits=True)
    assert result["accuracy"] == 1
    assert result["confusion_matrix"] == ((1,0,0),(0,1,0),(0,0,1))


def test_paired_bootstrap_is_reproducible_and_directional():
    e=TensorEngine(4*1024*1024); y=e.tensor([1.,2.,3.,4.,5.],(5,))
    h=e.tensor([2.,3.,4.,5.,6.],(5,)); c=e.tensor([1.,2.,3.,4.,5.],(5,))
    result=compare_regression_models(c,h,y,bootstrap_samples=500,seed=3)
    assert result["decision"] == "candidate_better"
    assert result["confidence_interval"][1] < 0
    assert result == compare_regression_models(c,h,y,bootstrap_samples=500,seed=3)


def test_feature_drift_detects_shifted_feature():
    e=TensorEngine(4*1024*1024)
    ref=e.tensor([v for i in range(20) for v in (float(i), 1.0)],(20,2))
    cur=e.tensor([v for i in range(20) for v in (float(i)+30, 1.0)],(20,2))
    report=feature_drift(ref,cur,bins=5,threshold=.2)
    assert 0 in report["drifted_features"]
    assert 1 not in report["drifted_features"]


def test_reliability_policy_fails_closed_for_missing_or_bad_evidence():
    policy=ReliabilityPolicy(minimum_accuracy=.9,maximum_mae=.1,maximum_drift_psi=.2)
    report=policy.assess({"accuracy":.95,"mae":.05},{"features":({"psi":.3},)})
    assert not report["passed"]
    assert report["failed_checks"] == ("maximum_drift_psi",)
    assert policy.assess({"accuracy":.95,"mae":.05},{"features":({"psi":.1},)})["passed"]


def test_invalid_shapes_and_classes_rejected():
    e=TensorEngine(4*1024*1024)
    with pytest.raises(ValueError):
        regression_metrics(e.tensor([1.],(1,)),e.tensor([1.,2.],(2,)))
    with pytest.raises(ValueError):
        classification_metrics(e.tensor([-1.],(1,)),e.tensor([0.],(1,)))


def test_classification_calibration_and_brier_score_are_reported():
    from rid_v3.evaluation import classification_calibration
    e=TensorEngine(4*1024*1024)
    probabilities=e.tensor([0.9,0.1,0.2,0.8,0.6,0.4,0.1,0.9],(4,2))
    targets=e.tensor([0.,1.,0.,1.],(4,))
    result=classification_calibration(probabilities,targets,bins=5)
    assert result["ece"] == pytest.approx(0.15)
    assert result["brier_score"] == pytest.approx(0.085)
    logits=e.tensor([2.,0.,0.,2.],(2,2))
    assert classification_calibration(logits,e.tensor([0.,1.],(2,)),logits=True)["ece"] > 0


def test_reliability_policy_can_gate_calibration_metrics():
    policy=ReliabilityPolicy(maximum_ece=0.1,maximum_brier_score=0.2)
    assert policy.assess({"ece":0.05,"brier_score":0.1})["passed"]
    assert not policy.assess({"ece":0.2,"brier_score":0.1})["passed"]
