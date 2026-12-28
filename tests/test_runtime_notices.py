import json

import pytest

from tools.docker.runtime.stage_native_notices import install_context


@pytest.fixture
def notices(tmp_path):
    source = tmp_path / "notices"
    files = {
        "rust/crate-inventory.json": json.dumps(
            [{"name": "example", "version": "1.0.0", "license": "MIT"}]
        ),
        "rust/example-1.0.0/LICENSE-MIT": "crate license",
        "rust/example-1.0.0/vendor/COPYING": "vendored license",
        "fla_core-0.5.2.dist-info/licenses/LICENSE": "FLA license",
        "triton-3.6.0.dist-info/licenses/LICENSE": "Triton license",
        "nlohmann-json3-dev/copyright": "Debian copyright",
    }
    for name, content in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return source


def test_installs_native_notices(notices, tmp_path):
    output = tmp_path / "output"
    install_context(notices, output)
    for path in notices.rglob("*"):
        if path.is_file():
            assert (output / path.relative_to(notices)).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("change", ["extra-file", "symlink", "missing-crate-license", "binary"])
def test_rejects_incomplete_or_mixed_notice_context(notices, tmp_path, change):
    crate = notices / "rust/example-1.0.0"
    if change == "extra-file":
        (crate / "notes.csv").write_text("local working file")
    elif change == "symlink":
        (crate / "NOTICE").symlink_to(crate / "LICENSE-MIT")
    elif change == "binary":
        (crate / "NOTICE").write_bytes(b"binary\x00data")
    else:
        (crate / "LICENSE-MIT").unlink()
        (crate / "vendor/COPYING").unlink()
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        install_context(notices, output)
    assert not output.exists()
