from importlib.metadata import version as distribution_version

import rid
import rid.api


def test_package_has_version():
    assert rid.__version__ == distribution_version("ridpy")
    assert rid.__version__


def test_public_api_is_exported():
    assert rid.RIDFramework is not None
    assert rid.RIDPipeline is not None


def test_all_stable_api_exports_are_reexported():
    for name in rid.api.__all__:
        assert getattr(rid, name) is getattr(rid.api, name)
