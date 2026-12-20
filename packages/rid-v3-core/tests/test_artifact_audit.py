import io
import tarfile
import zipfile

import pytest

from tools.audit_artifacts import _safe_member_name, _unique_names, audit_sdist, audit_wheel


@pytest.mark.parametrize(
    "name",
    ["", "/absolute.py", "../escape.py", "src/../escape.py", "src//module.py", "src\\\\module.py", "./module.py"],
)
def test_archive_member_paths_reject_unsafe_names(name):
    with pytest.raises(ValueError, match="unsafe archive member"):
        _safe_member_name(name)


def test_archive_member_inventory_rejects_duplicates():
    with pytest.raises(ValueError, match="duplicate"):
        _unique_names(["rid_v3/tensor.py", "rid_v3/tensor.py"], "wheel")


def test_wheel_audit_rejects_duplicate_entries(tmp_path):
    wheel = tmp_path / "malicious.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("rid_v3/tensor.py", "safe")
        archive.writestr("rid_v3/tensor.py", "shadow")
    with pytest.raises(ValueError, match="duplicate"):
        audit_wheel(wheel)


def test_wheel_audit_rejects_symlink_entries(tmp_path):
    wheel = tmp_path / "malicious.whl"
    info = zipfile.ZipInfo("rid_v3/link.py")
    info.create_system = 3
    info.external_attr = (0o120777 << 16)
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(info, "outside")
    with pytest.raises(ValueError, match="symbolic link"):
        audit_wheel(wheel)


def test_sdist_audit_rejects_symbolic_links(tmp_path):
    sdist = tmp_path / "malicious.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        member = tarfile.TarInfo("rid-v3-core-0.1.0/link")
        member.type = tarfile.SYMTYPE
        member.linkname = "../../outside"
        archive.addfile(member)
    with pytest.raises(ValueError, match="link or special"):
        audit_sdist(sdist)


def test_sdist_audit_rejects_duplicate_entries(tmp_path):
    sdist = tmp_path / "malicious.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        for _ in range(2):
            payload = b"x"
            member = tarfile.TarInfo("rid-v3-core-0.1.0/README.md")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    with pytest.raises(ValueError, match="duplicate"):
        audit_sdist(sdist)
