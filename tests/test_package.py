import rid
import rid.api


def test_package_has_version():
    assert rid.__version__ == "2.0.0a1"


def test_public_api_is_exported():
    assert rid.RIDFramework is not None
    assert rid.RIDPipeline is not None


def test_all_stable_api_exports_are_reexported():
    for name in rid.api.__all__:
        assert getattr(rid, name) is getattr(rid.api, name)
