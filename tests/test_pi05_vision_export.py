"""The standalone PI0.5 vision exporter needs no evaluation observation."""

import numpy as np

from dexinf.models.pi05.building.export_vision import synthetic_observation


def test_synthetic_vision_build_observation_is_valid_and_repeatable():
    first = synthetic_observation()
    second = synthetic_observation()
    for key in ("observation/image", "observation/wrist_image"):
        assert first[key].shape == (224, 224, 3)
        assert first[key].dtype == np.uint8
        np.testing.assert_array_equal(first[key], second[key])
    assert not np.array_equal(first["observation/image"], first["observation/wrist_image"])
    assert first["observation/state"].shape == (8,)
    assert first["prompt"]
