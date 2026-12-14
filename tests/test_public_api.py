"""The public API is available from the canonical rid namespace."""


def test_rid_public_api_exports_core_framework_and_modules():
    from rid import (
        Candidate,
        FLISApproximation,
        FullFaceThirdDerivativeCertificate,
        FLISRegularityCertificate,
        FLISResult,
        approximate_flis_from_loss_derivatives,
        audit_flis_approximation,
        explain_candidate_evaluation,
        append_retention_record,
        RetentionBudgetExceeded,
        HypothesisRegistry,
        RIDFramework,
        SQLiteKnowledgeStore,
        ScenarioOutcome,
        VersionedKnowledgeStore,
        compare_scenarios,
        compute_flis,
    )

    assert Candidate is not None
    assert FLISApproximation is not None
    assert FullFaceThirdDerivativeCertificate is not None
    assert FLISRegularityCertificate is not None
    assert FLISResult is not None
    assert callable(approximate_flis_from_loss_derivatives)
    assert callable(audit_flis_approximation)
    assert callable(explain_candidate_evaluation)
    assert callable(append_retention_record)
    assert RetentionBudgetExceeded is not None
    assert HypothesisRegistry is not None
    assert RIDFramework is not None
    assert SQLiteKnowledgeStore is not None
    assert ScenarioOutcome is not None
    assert VersionedKnowledgeStore is not None
    assert callable(compare_scenarios)
    assert callable(compute_flis)


def test_rid_submodule_imports_share_public_implementations():
    from rid import RIDFramework as RootFramework
    from rid.api import RIDFramework as ApiFramework
    from rid.engine import RIDFramework as EngineFramework

    assert RootFramework is ApiFramework
    assert ApiFramework is EngineFramework


def test_public_flis_approximation_documents_all_corner_matching_contract():
    from rid import approximate_flis_from_loss_derivatives

    doc = approximate_flis_from_loss_derivatives.__doc__ or ""
    assert "continuous extension" in doc
    assert "L(1_C) = L(C)" in doc
    assert "every coalition C" in doc
    assert "Matching only" in doc
    assert "does not construct or infer this extension" in doc
