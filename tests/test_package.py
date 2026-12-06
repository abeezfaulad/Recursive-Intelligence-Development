import rid


def test_package_has_version():
    assert rid.__version__ == "0.3.1a1"


def test_public_api_is_exported():
    assert rid.RIDFramework is not None
    assert rid.RIDPipeline is not None
