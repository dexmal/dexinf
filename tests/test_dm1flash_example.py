"""Exercise the standard-library example against a captured HTTP request."""

import io
import json
import sys
from email.parser import BytesParser
from pathlib import Path
from urllib.error import HTTPError

import pytest

from examples.dm1flash import infer

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "docs/examples/dm1flash/head.png"
GEOMETRY = ROOT / "runtime/crates/dexinf-runtime/src/adapters/dm1/geometry/python-reference.json"


@pytest.mark.parametrize("explicit", [False, True])
def test_composite_joint_feedback_and_session(tmp_path, monkeypatch, explicit):
    states = tmp_path / "state.json"
    states.write_text(json.dumps([0] * 12))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer.py",
            "--robot=so101_nexarm",
            "--instruction=pick up the block",
            f"--states={states}",
            *([f"--image={IMAGE}"] * 3),
            "--session-id=episode1",
            "--current-action-step=30",
            "--include-joint-commands",
            "--include-ik-diagnostics",
            "--include-history-diagnostics",
            *(["--calibration-sha256=" + "b" * 64] if explicit else []),
        ],
    )
    metadata = json.loads(GEOMETRY.read_text())["so101_nexarm"]["metadata"]
    assert set(metadata["calibration_sha256"]) == {"left"}
    metadata["calibration_sha256"]["left"] = "c" * 64
    methods = []

    def capture(req, timeout):
        methods.append(req.get_method())
        if req.get_method() == "GET":
            assert req.full_url.endswith("/so101_nexarm/metadata")
            return io.BytesIO(json.dumps(metadata).encode())
        assert req.full_url.endswith("/v1/infer")
        raw = f"Content-Type: {req.get_header('Content-type')}\r\n\r\n".encode() + req.data
        parts = BytesParser().parsebytes(raw).get_payload()
        fields = {
            part.get_param("name", header="Content-Disposition"): part.get_payload()
            for part in parts
            if part.get_filename() is None
        }
        assert [p.get_filename() for p in parts if p.get_filename()] == [
            "view1.png",
            "view2.png",
            "view3.png",
        ]
        assert json.loads(fields["joint_units"]) == {
            "left": "lerobot_degrees",
            "right": "urdf_radians",
        }
        assert json.loads(fields["calibration_sha256"]) == {"left": ("b" if explicit else "c") * 64}
        assert fields["mode"] == "no_cot"
        assert fields["robot_type"] == "so101_nexarm"
        assert fields["output"] == "tcp"
        assert fields["session_id"] == "episode1"
        assert fields["current_action_step"] == "30"
        assert fields["state_space"] == "joint"
        assert json.loads(fields["image_keys"]) == ["head", "left_wrist", "right_wrist"]
        assert all(
            fields[key] == "true"
            for key in (
                "include_joint_commands",
                "include_ik_diagnostics",
                "include_history_diagnostics",
            )
        )
        return io.BytesIO(b"{}")

    monkeypatch.setattr(infer, "urlopen", capture)
    infer.main()
    assert methods == (["POST"] if explicit else ["GET", "POST"])


def test_normalized_so101_requires_calibration_before_upload(tmp_path, monkeypatch, capsys):
    states = tmp_path / "state.json"
    states.write_text(json.dumps([0] * 6))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer.py",
            "--instruction=test",
            "--robot=so101",
            f"--states={states}",
            *([f"--image={IMAGE}"] * 2),
            "--joint-units=lerobot_normalized",
        ],
    )
    monkeypatch.setattr(infer, "urlopen", lambda *_a, **_k: pytest.fail("unexpected upload"))
    with pytest.raises(SystemExit, match="1"):
        infer.main()
    assert "--joint-units lerobot_normalized requires --calibration" in capsys.readouterr().err


def example_args(tmp_path, monkeypatch, robot, state_space, *options):
    fixture = json.loads(GEOMETRY.read_text())[robot]
    states = tmp_path / "states.json"
    states.write_text(json.dumps(fixture["geometry"][state_space]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer.py",
            "--instruction=test",
            f"--states={states}",
            *([f"--robot={robot}"] if robot != "piperx" else []),
            f"--state-space={state_space}",
            *([f"--image={IMAGE}"] * len(fixture["metadata"]["images"])),
            *options,
        ],
    )


@pytest.mark.parametrize(
    ("robot", "state_space"),
    [
        ("piperx", "joint"),
        ("so101", "joint"),
        ("so101_nexarm", "tcp"),
        ("so101_nexarm", "eef"),
    ],
)
def test_pose_and_other_robots_post_without_calibration_lookup(
    tmp_path, monkeypatch, robot, state_space
):
    example_args(tmp_path, monkeypatch, robot, state_space)
    methods = []

    def capture(req, timeout):
        methods.append(req.get_method())
        assert req.full_url.endswith("/v1/infer")
        assert b' name="calibration_sha256"' not in req.data
        assert b' name="joint_units"' not in req.data
        return io.BytesIO(b"{}")

    monkeypatch.setattr(infer, "urlopen", capture)
    infer.main()
    assert methods == ["POST"]


@pytest.mark.parametrize(
    "response",
    [
        b'{"robot":"other","calibration_sha256":{"left":"a"}}',
        b'{"robot":"so101_nexarm"}',
        b'{"robot":"so101_nexarm","calibration_sha256":{"left":"invalid"}}',
        b"invalid json",
        None,
    ],
)
def test_unusable_metadata_prevents_post(tmp_path, monkeypatch, response, capsys):
    example_args(tmp_path, monkeypatch, "so101_nexarm", "joint")

    def get(req, timeout):
        assert req.get_method() == "GET" and req.full_url.endswith("/so101_nexarm/metadata")
        if response is None:
            raise HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"not ready"))
        return io.BytesIO(response)

    monkeypatch.setattr(infer, "urlopen", get)
    with pytest.raises(SystemExit, match="1"):
        infer.main()
    if response is None:
        assert "HTTP 503" in capsys.readouterr().err


def test_empty_calibration_override_is_rejected_before_network(tmp_path, monkeypatch, capsys):
    example_args(tmp_path, monkeypatch, "so101_nexarm", "joint", "--calibration-sha256=")
    monkeypatch.setattr(infer, "urlopen", lambda *a, **k: pytest.fail("unexpected request"))
    with pytest.raises(SystemExit, match="1"):
        infer.main()
    assert "--calibration-sha256 must be" in capsys.readouterr().err


def test_json_body(tmp_path, monkeypatch):
    example_args(tmp_path, monkeypatch, "piperx", "joint")
    sys.argv.extend(["--transport=json", "--mode=cot"])

    def capture(req, timeout):
        assert req.full_url.endswith("/v1/infer")
        assert req.get_header("Content-type") == "application/json"
        body = json.loads(req.data)
        assert body["mode"] == "cot" and body["robot_type"] == "piperx"
        assert body["output"] == "tcp" and body["state_space"] == "joint"
        assert len(body["states"]) == 14 and len(body["images"]) == 3
        assert body["images"][0].startswith("iVBOR")
        return io.BytesIO(b"{}")

    monkeypatch.setattr(infer, "urlopen", capture)
    infer.main()


@pytest.mark.parametrize("flag", ["--output", "--control"])
@pytest.mark.parametrize("transport", ["json", "multipart"])
def test_eef_output_defaults_to_native_poses(tmp_path, monkeypatch, flag, transport):
    example_args(tmp_path, monkeypatch, "piperx", "eef", f"{flag}=eef", f"--transport={transport}")
    sys.argv.remove("--state-space=eef")

    def capture(req, timeout):
        assert req.full_url.endswith("/v1/infer")
        if transport == "json":
            fields = json.loads(req.data)
        else:
            raw = f"Content-Type: {req.get_header('Content-type')}\r\n\r\n".encode() + req.data
            fields = {
                part.get_param("name", header="Content-Disposition"): part.get_payload()
                for part in BytesParser().parsebytes(raw).get_payload()
                if part.get_filename() is None
            }
        assert fields["output"] == fields["state_space"] == "eef"
        return io.BytesIO(b"{}")

    monkeypatch.setattr(infer, "urlopen", capture)
    infer.main()


def test_eef_rejects_joint_feedback(tmp_path, monkeypatch, capsys):
    example_args(tmp_path, monkeypatch, "piperx", "joint", "--output=eef")
    monkeypatch.setattr(infer, "urlopen", lambda *_a, **_k: pytest.fail("unexpected upload"))
    with pytest.raises(SystemExit, match="1"):
        infer.main()
    assert "requires native EEF poses" in capsys.readouterr().err
