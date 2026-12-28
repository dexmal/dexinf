"""Keep generated stage declarations stable without weakening ABI validation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import shutil
import sys

import pytest

from dexinf.models.pi05.building import stage_api


EXTENSIONS_SHA256 = "7181d77ee54170b249629eb6a5b45cd3865422d76006187f7f7cea937c8ddb16"
EXPORT = re.compile(r'extern "C"\s+' + stage_api.DECLARATION + r"\s*\{")
FUNCTION = "pi05_snapflow_update_device"


@pytest.fixture
def source(tmp_path, monkeypatch):
    original = stage_api.SOURCE
    for name in {"stage_api.h", "stage_api_extensions.h", *(row[1] for row in stage_api.STAGES)}:
        shutil.copy2(original / name, tmp_path / name)
    monkeypatch.setattr(stage_api, "SOURCE", tmp_path)
    return tmp_path


def rewrite_function(source: Path, transform) -> None:
    for filename in sorted({row[1] for row in stage_api.STAGES}):
        path = source / filename
        content = path.read_text()
        for match in EXPORT.finditer(content):
            if match.group(2) == FUNCTION:
                path.write_text(
                    content[: match.start()] + transform(match) + content[match.end() :]
                )
                return
    raise AssertionError(f"test source lacks {FUNCTION}")


def reformat_exports(source: Path) -> None:
    for filename in sorted({row[1] for row in stage_api.STAGES}):
        path = source / filename
        path.write_text(
            EXPORT.sub(
                lambda match: 'extern "C"\n' + re.sub(r"\s+", "\n    ", match.group(1)) + "\n{",
                path.read_text(),
            )
        )


def test_checked_in_stage_headers_have_frozen_bytes():
    headers = stage_api.render_headers()
    assert (
        hashlib.sha256(headers["stage_api.h"].encode()).hexdigest() == stage_api.STAGE_ABI_V1_SHA256
    )
    assert (
        hashlib.sha256(headers["stage_api_extensions.h"].encode()).hexdigest() == EXTENSIONS_SHA256
    )
    for name, content in headers.items():
        assert content.encode() == (stage_api.SOURCE / name).read_bytes()


def test_source_layout_changes_preserve_generated_bytes(source):
    expected = {
        name: (source / name).read_bytes() for name in ("stage_api.h", "stage_api_extensions.h")
    }
    reformat_exports(source)
    assert {name: text.encode() for name, text in stage_api.render_headers().items()} == expected


def test_changed_extension_signature_is_rejected(source):
    rewrite_function(
        source,
        lambda match: 'extern "C" '
        + re.sub(r"void\s*\*", "float*", match.group(1), count=1)
        + " {",
    )
    with pytest.raises(ValueError, match=f"extension declaration missing or changed: {FUNCTION}"):
        stage_api.render_headers()


def test_missing_extension_export_is_rejected(source):
    rewrite_function(source, lambda match: "static " + match.group(1) + " {")
    with pytest.raises(ValueError, match=f"extension declaration missing or changed: {FUNCTION}"):
        stage_api.render_headers()


def test_duplicate_export_is_rejected(source):
    rewrite_function(
        source,
        lambda match: 'extern "C" ' + match.group(1) + ' {}\nextern "C" ' + match.group(1) + " {",
    )
    with pytest.raises(ValueError, match=f"Duplicate PI0.5 stage declaration: {FUNCTION}"):
        stage_api.render_headers()


def test_new_extensions_have_deterministic_layout(source):
    path = source / sorted({row[1] for row in stage_api.STAGES})[0]
    with path.open("a") as output:
        output.write('\nextern "C" int pi05_z_new(void *handle, int count) {}\n')
        output.write('extern "C" void pi05_a_new(void * handle) {}\n')
    headers = stage_api.render_headers()
    assert headers["stage_api_extensions.h"].endswith(
        "void pi05_a_new(void* handle);\nint pi05_z_new(void* handle, int count);\n}\n"
    )
    reformat_exports(source)
    assert stage_api.render_headers() == headers


@pytest.mark.parametrize("edit", ["extra_newline", "crlf"])
def test_check_rejects_changed_generated_output(source, monkeypatch, edit):
    path = source / "stage_api_extensions.h"
    # Even a whitespace-only output edit is rejected; SOURCE signatures match.
    original = path.read_bytes()
    path.write_bytes(
        original + b"\n" if edit == "extra_newline" else original.replace(b"\n", b"\r\n")
    )
    monkeypatch.setattr(sys, "argv", ["stage_api", "--check"])
    with pytest.raises(
        SystemExit, match="generated stage declarations differ: stage_api_extensions.h"
    ):
        stage_api.main()
