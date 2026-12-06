"""The public API is available from the canonical rid namespace."""


def test_rid_public_api_exports_core_framework_and_modules():
    from rid import (
        Candidate,
        FLISApproximation,
        FLISResult,
        approximate_flis_from_loss_derivatives,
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
    assert FLISResult is not None
    assert callable(approximate_flis_from_loss_derivatives)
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
