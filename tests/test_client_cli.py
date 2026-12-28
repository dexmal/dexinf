import base64
import io
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from dexinf import Client
from dexinf.cli import main, parser


@pytest.mark.parametrize(
    "plan,target",
    [
        ("bf16_mixed", "nvidia/rtx4090d"),
        ("bf16_mixed", "nvidia/thor"),
        ("thor_fp8", "nvidia/thor"),
    ],
)
def test_cli_precision_target_reaches_builder(tmp_path, monkeypatch, plan, target):
    from types import SimpleNamespace
    from dexinf.build.core import BuildResult

    source = SimpleNamespace(definition={"family": "dm05"})
    monkeypatch.setattr("dexinf.cli.resolve_model", lambda *a, **kw: source)
    calls = []

    def build(model, **kwargs):
        calls.append((model, kwargs))
        return BuildResult("planned", str(tmp_path), kwargs["plan"], {"name": kwargs["target"]}, {})

    monkeypatch.setattr("dexinf.models.dm05.build._build_model", build)
    argv = [
        "optimize",
        "--model",
        "fixture",
        "--plan",
        plan,
        "--target",
        target,
        "--out",
        str(tmp_path),
        "--dry-run",
    ]
    if plan == "thor_fp8":
        argv += ["--thor-quantized-weights", "fixture.pack"]
    assert main(argv) == 0
    assert calls[0][0] is source
    assert calls[0][1]["plan"] == plan
    assert calls[0][1]["target"]["name"] == target
    assert calls[0][1].get("thor_quantized_weights") == (
        "fixture.pack" if plan == "thor_fp8" else None
    )


def test_cli_rejects_removed_prefix_fp8_plan(tmp_path, capsys):
    from test_artifacts_models import make_model

    source = make_model(tmp_path / "source")
    output = tmp_path / "out"
    assert (
        main(
            [
                "optimize",
                "--model",
                str(source),
                "--plan",
                "prefix_fp8",
                "--target",
                "nvidia/rtx4090d",
                "--out",
                str(output),
            ]
        )
        != 0
    )
    assert "Unknown dm05 precision recipe" in capsys.readouterr().err
    assert not output.exists()


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def fake_client(monkeypatch):
    model = {
        "schema_version": 1,
        "model_id": "dm05-libero",
        "bundle_sha256": "a" * 64,
        "cameras": ["agentview_image", "robot0_eye_in_hand_image"],
        "state_dim": 8,
        "chunk_size": 10,
        "action_dim": 7,
    }
    client = Client("http://localhost:8000")
    payloads = []

    def post(url, json, timeout):
        payloads.append(json)
        return Response(
            {
                "schema_version": 1,
                "model_id": model["model_id"],
                "bundle_sha256": model["bundle_sha256"],
                "shape": [10, 7],
                "actions": np.full((10, 7), len(payloads)).tolist(),
                "request_id": json.get("request_id"),
            }
        )

    monkeypatch.setattr(client._session, "get", lambda *a, **kw: Response(model))
    monkeypatch.setattr(client._session, "post", post)
    return client, payloads, model


def test_rgb_encoding_and_output_ownership(monkeypatch):
    client, payloads, _ = fake_client(monkeypatch)
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)[:, ::-1]
    images = {"robot0_eye_in_hand_image": rgb, "agentview_image": rgb}
    first = client.infer(instruction="move", images=images, state=np.zeros(8), request_id="r1")
    second = client.infer(instruction="move", images=images, state=np.zeros(8))
    assert np.all(first.actions == 1) and np.all(second.actions == 2)
    assert list(payloads[0]["images"]) == ["agentview_image", "robot0_eye_in_hand_image"]
    encoded = payloads[0]["images"]["agentview_image"]
    assert encoded["encoding"] == "png"
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded["data"]))))
    np.testing.assert_array_equal(pixels, rgb)
    assert "path" not in encoded
    assert payloads[0]["expected_bundle_sha256"] == first.bundle_sha256 == "a" * 64
    assert first.noise_sha256 is None
    assert first.execution_mode is None


@pytest.mark.parametrize("execution_mode", [None, "thorFP8"])
def test_optional_execution_mode_is_preserved(monkeypatch, execution_mode):
    client, _, model = fake_client(monkeypatch)
    payload = {
        "schema_version": 1,
        "model_id": model["model_id"],
        "bundle_sha256": model["bundle_sha256"],
        "shape": [10, 7],
        "actions": np.zeros((10, 7)).tolist(),
        "execution_mode": execution_mode,
    }
    monkeypatch.setattr(client._session, "post", lambda *a, **kw: Response(payload))
    images = {name: np.zeros((2, 2, 3), dtype=np.uint8) for name in model["cameras"]}
    result = client.infer(instruction="move", images=images, state=np.zeros(8))
    assert result.execution_mode == execution_mode
    payload["execution_mode"] = {"unexpected": "object"}
    with pytest.raises(ValueError, match="execution_mode must be a string or null"):
        client.infer(instruction="move", images=images, state=np.zeros(8))


@pytest.mark.parametrize("operation", ["build", "optimize"])
def test_incomplete_build_is_nonzero_but_dry_run_succeeds(tmp_path, monkeypatch, operation):
    from types import SimpleNamespace
    from dexinf.build.contracts import BuildResult

    source = SimpleNamespace(definition={"family": "dm05"})
    monkeypatch.setattr("dexinf.cli.resolve_model", lambda *a, **kw: source)
    monkeypatch.setattr(
        "dexinf.models.dm05.build._build_model",
        lambda model, **kw: BuildResult(
            "planned",
            str(tmp_path),
            "bf16_mixed",
            {"name": "nvidia/rtx4090d"},
            {},
            requirements=["missing external build dependency"],
        ),
    )
    argv = [
        operation,
        "--model",
        "fixture",
        "--plan",
        "bf16_mixed",
        "--target",
        "nvidia/rtx4090d",
        "--out",
        str(tmp_path),
    ]
    assert main(argv) == 2
    assert main([*argv, "--dry-run"]) == 0


def test_optional_noise_hash_is_validated_and_propagated(monkeypatch):
    client, _, model = fake_client(monkeypatch)
    noise_sha = "c" * 64
    payload = {
        "schema_version": 1,
        "model_id": model["model_id"],
        "bundle_sha256": model["bundle_sha256"],
        "shape": [10, 7],
        "actions": np.zeros((10, 7)).tolist(),
        "request_id": "paired",
        "noise_sha256": noise_sha,
    }
    monkeypatch.setattr(client._session, "post", lambda *a, **kw: Response(payload))
    images = {name: np.zeros((2, 2, 3), dtype=np.uint8) for name in model["cameras"]}
    result = client.infer(instruction="move", images=images, state=np.zeros(8), request_id="paired")
    assert result.noise_sha256 == noise_sha
    payload["noise_sha256"] = "invalid"
    with pytest.raises(ValueError, match="noise_sha256 is invalid"):
        client.infer(instruction="move", images=images, state=np.zeros(8), request_id="paired")


def test_invalid_observations_rejected_before_inference(monkeypatch):
    client, payloads, _ = fake_client(monkeypatch)
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    images = {"agentview_image": rgb, "robot0_eye_in_hand_image": rgb}
    with pytest.raises(ValueError, match="finite state"):
        client.infer(instruction="move", images=images, state=[float("nan")] * 8)
    with pytest.raises(ValueError, match="images named"):
        client.infer(instruction="move", images={"head": rgb}, state=np.zeros(8))
    with pytest.raises(ValueError, match="uint8"):
        client.infer(
            instruction="move",
            images={k: v.astype(float) for k, v in images.items()},
            state=np.zeros(8),
        )
    assert not payloads


def test_server_response_cannot_silently_change_model(monkeypatch):
    client, _, model = fake_client(monkeypatch)
    monkeypatch.setattr(
        client._session,
        "post",
        lambda *a, **kw: Response({"schema_version": 1, "model_id": "other"}),
    )
    with pytest.raises(ValueError, match="model identity"):
        client.infer(
            instruction="move",
            images={k: np.zeros((2, 2, 3), dtype=np.uint8) for k in model["cameras"]},
            state=np.zeros(8),
        )


def test_restart_with_same_model_id_cannot_silently_change_bundle(monkeypatch):
    client, _, model = fake_client(monkeypatch)
    monkeypatch.setattr(
        client._session,
        "post",
        lambda *a, **kw: Response(
            {"schema_version": 1, "model_id": model["model_id"], "bundle_sha256": "b" * 64}
        ),
    )
    with pytest.raises(ValueError, match="another bundle"):
        client.infer(
            instruction="move",
            images={k: np.zeros((2, 2, 3), dtype=np.uint8) for k in model["cameras"]},
            state=np.zeros(8),
        )


@pytest.mark.parametrize("command", ["serve", "serve-reference"])
def test_offline_cli_rejects_serving_commands(command):
    with pytest.raises(SystemExit) as error:
        parser().parse_args([command, "--bundle", "model"])
    assert error.value.code == 2


def test_package_import_and_cli_help_do_not_import_torch():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, dexinf; from dexinf.cli import parser; parser(); assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_incomplete_selection_fails_with_next_action(capsys):
    result = main(
        [
            "select",
            "--run-dir",
            "runs/example",
            "--quality-baseline",
            "hf://Dexmal/DM05-libero",
            "--protocol",
            "dm05-libero/selection-confirmation",
            "--out",
            "selected.json",
        ]
    )
    assert result == 2
    assert "real evaluations" in capsys.readouterr().err


@pytest.mark.parametrize("scope", ["all", "prefix", "explicit"])
def test_cli_selection_scope_reaches_public_api(tmp_path, monkeypatch, scope):
    from types import SimpleNamespace
    from test_snapflow_selection import _run
    from dexinf.distill._io import read_json, write_json

    root, records, confirmation, baseline = _run(tmp_path)
    for name, value in [
        ("candidate1", records[0]),
        ("candidate2", records[1]),
        ("confirm", confirmation),
        ("base", baseline),
    ]:
        write_json(tmp_path / f"{name}.json", value)
    monkeypatch.setattr(
        "dexinf.cli.resolve_model",
        lambda _: SimpleNamespace(model_id="dm05-libero", identity={"model_sha256": "parent"}),
    )
    out = tmp_path / "selected.json"
    scope_args = {
        "all": [],
        "prefix": ["--through-step", "2"],
        "explicit": ["--candidate-steps", "2"],
    }[scope]
    paths = [str(tmp_path / "candidate2.json")]
    if scope != "explicit":
        paths.insert(0, str(tmp_path / "candidate1.json"))
    assert (
        main(
            [
                "select",
                "--run-dir",
                str(root),
                "--quality-baseline",
                "base-model",
                "--protocol",
                "dm05-libero/selection-confirmation",
                *scope_args,
                "--selection-records",
                *paths,
                "--confirmation-record",
                str(tmp_path / "confirm.json"),
                "--baseline-record",
                str(tmp_path / "base.json"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = read_json(out)
    assert result["selected"]["step"] == 2
    if scope == "explicit":
        assert result["candidate_steps"] == [2]
        assert [c["step"] for c in result["candidate_coverage"]["skipped_checkpoints"]] == [1]
    else:
        assert len(result["candidates"]) == 2
        assert "candidate_coverage" not in result


def test_cli_selection_scope_flags_are_mutually_exclusive():
    from dexinf.cli import parser

    with pytest.raises(SystemExit) as exc:
        parser().parse_args(
            [
                "select",
                "--run-dir",
                "run",
                "--quality-baseline",
                "base",
                "--protocol",
                "dm05-libero/selection-confirmation",
                "--out",
                "selected.json",
                "--through-step",
                "2000",
                "--candidate-steps",
                "2000",
            ]
        )
    assert exc.value.code == 2
