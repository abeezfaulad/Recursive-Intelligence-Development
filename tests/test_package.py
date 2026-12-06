import relavect
import rid


def test_package_has_version():
    assert relavect.__version__ == "0.3.0a1"
    assert rid.__version__ == relavect.__version__


def test_legacy_and_canonical_api_share_class_identity():
    assert rid.RIDFramework is relavect.RIDFramework
