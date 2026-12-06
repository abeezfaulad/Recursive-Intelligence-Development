"""The public API is available under relavect and remains compatible with rid."""


def test_relavect_public_api_exports_core_framework_and_modules():
    from relavect import (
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


def test_relavect_submodule_imports_share_legacy_implementations():
    from relavect.api import RIDFramework as ApiFramework
    from relavect.engine import RIDFramework
    from rid import RIDFramework as LegacyFramework

    assert ApiFramework is LegacyFramework
    assert RIDFramework is LegacyFramework


def test_legacy_import_remains_available():
    import rid
    import relavect

    assert relavect.RIDFramework is rid.RIDFramework
    assert relavect.__version__ == rid.__version__
