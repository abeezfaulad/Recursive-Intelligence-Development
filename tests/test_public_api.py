"""The public API must remain importable without optional GNN dependencies."""


def test_public_api_exports_core_framework_and_modules():
    from rid.api import (
        Candidate,
        FLISResult,
        HypothesisRegistry,
        RIDFramework,
        SQLiteKnowledgeStore,
        ScenarioOutcome,
        VersionedKnowledgeStore,
        compare_scenarios,
        compute_flis,
    )

    assert Candidate is not None
    assert FLISResult is not None
    assert HypothesisRegistry is not None
    assert RIDFramework is not None
    assert SQLiteKnowledgeStore is not None
    assert ScenarioOutcome is not None
    assert VersionedKnowledgeStore is not None
    assert callable(compare_scenarios)
    assert callable(compute_flis)


def test_top_level_import_is_dependency_light():
    import rid

    assert callable(rid.RIDFramework)
    assert isinstance(rid.__version__, str)
