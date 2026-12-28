import importlib.util
import json
from pathlib import Path

import pytest


def module():
    path = Path(__file__).parents[1] / "tools/scripts/export_opendm_reference.py"
    spec = importlib.util.spec_from_file_location("export_opendm_reference", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_select_actual_validation_in_recorded_order(tmp_path):
    for i, split in enumerate(("calibration", "validation", "validation")):
        (tmp_path / f"{i}.json").write_text(json.dumps({"split": split, "source_row": i}))
    (tmp_path / "index.json").write_text(json.dumps(["0.json", "2.json", "1.json"]))
    cases = module().select_requests(tmp_path, split="validation", limit=2)
    assert [case[1]["source_row"] for case in cases] == [2, 1]
    with pytest.raises(ValueError, match="Need 3"):
        module().select_requests(tmp_path, split="validation", limit=3)


def test_request_index_rejects_duplicate_and_escaping_files(tmp_path):
    index = tmp_path / "index.json"
    index.write_text(json.dumps(["request.json", "request.json"]))
    with pytest.raises(ValueError, match="unique"):
        module().select_requests(tmp_path, split="validation", limit=1)
    index.write_text(json.dumps(["../request.json"]))
    with pytest.raises(ValueError):
        module().select_requests(tmp_path, split="validation", limit=1)


def test_named_camera_mapping_preserves_order_and_prompt_metadata():
    request = {"text": "pick up the book", "states": [0.0] * 8}
    result = module().native_request(request, ["head", "wrist"], ["0.png", "1.png"], "case0")
    assert result["images"] == {"head": {"path": "0.png"}, "wrist": {"path": "1.png"}}
    assert result["state"] == request["states"]
    with pytest.raises(ValueError, match="metadata"):
        module().native_request(
            {**request, "speed": "1.0"}, ["head", "wrist"], ["0.png", "1.png"], "case0"
        )


def test_existing_vision_routing_cannot_rebuild_or_switch_asset(tmp_path):
    path = tmp_path / "vision.engine"
    path.write_bytes(b"existing engine")
    resolver = module().existing_vision_resolver(path, 2)
    assert resolver(checkpoint="model", engine_path=path, num_images=2) == path
    with pytest.raises(ValueError, match="explicitly supplied"):
        resolver(checkpoint="model", engine_path=path, num_images=3)
    with pytest.raises(ValueError, match="explicitly supplied"):
        resolver(checkpoint="model", engine_path=path, num_images=2, force_rebuild=True)


def test_bf16_noise_export_preserves_all_320_bits(tmp_path):
    torch = pytest.importorskip("torch")
    import numpy as np

    noise = torch.randn(
        (1, 10, 32),
        generator=torch.Generator(device="cpu").manual_seed(20260915),
        dtype=torch.bfloat16,
    )
    record = module().export_tensor(tmp_path / "noise.bf16", noise)
    assert record["size_bytes"] == 640
    assert record["shape"] == [1, 10, 32]
    bits = np.fromfile(tmp_path / "noise.bf16", dtype="<u2")
    assert np.array_equal(bits, noise.view(torch.uint16).numpy().reshape(-1))
    with pytest.raises(ValueError, match="actual BF16"):
        module().export_tensor(tmp_path / "wrong.bf16", noise.float())
