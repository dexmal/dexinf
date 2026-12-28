import copy
import random

import numpy as np
import pytest

from dexinf.distill.data import epoch_batch_indices
from dexinf.distill.sampler import (
    balanced_replacement_plan,
    replacement_epoch,
    replacement_plan,
    validate_replacement_plan,
)


def test_pcg64_golden_and_independent_random_states():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    plan = replacement_plan(17, 4, 2, 42)
    values, record = replacement_epoch(plan, 17, 0)
    assert values.tolist() == [
        1,
        13,
        11,
        7,
        7,
        14,
        1,
        11,
        3,
        1,
        8,
        16,
        12,
        12,
        12,
        13,
        8,
        2,
        14,
        7,
        8,
        6,
        3,
        15,
    ]
    assert (
        record["draw_sha256"] == "cc091c2c07d95ba85a8d7b2bbb35a149651d25d8b0dd1b2a2668386a15750363"
    )
    assert values.dtype == np.int64 and not values.flags.writeable
    assert random.getstate() == python_state
    after = np.random.get_state()
    assert (
        after[0] == numpy_state[0]
        and np.array_equal(after[1], numpy_state[1])
        and after[2:] == numpy_state[2:]
    )
    assert replacement_epoch(plan, 17, 0)[1] == record
    assert replacement_epoch(plan, 17, 1)[1]["draw_sha256"] != record["draw_sha256"]
    assert len(set(values)) < len(values)  # repeated frames are valid new draws


def test_ddp_partition_covers_every_draw_once_without_second_shuffle():
    class Dataset:
        manifest = {"kind": "snapflow_opendm_raw", "schema_version": 2}

        def __len__(self):
            return 24

        def set_epoch(self, epoch):
            self.epoch = epoch

    dataset = Dataset()
    ranks = [epoch_batch_indices(dataset, seed=99, epoch=2, rank=r, world_size=8) for r in range(8)]
    assert ranks == [list(range(r, 24, 8)) for r in range(8)]
    assert dataset.epoch == 2
    # Each group of eight rank-local batches remains in the original global draw order.
    assert [x for step in zip(*ranks) for x in step] == list(range(24))
    assert epoch_batch_indices(dataset, seed=12345, epoch=2, rank=0, world_size=8) == ranks[0]


@pytest.mark.parametrize("kind", ["snapflow_opendm_raw", "snapflow_prepared_batches"])
def test_v1_retains_exact_old_batch_shuffle(kind):
    class Dataset:
        manifest = {"kind": kind, "schema_version": 1}

        def __len__(self):
            return 40

        def set_epoch(self, epoch):
            pytest.fail("v1 must never initialize replacement draws")

    expected = list(range(40))
    random.Random(42 + 2).shuffle(expected)
    for rank in range(8):
        assert (
            epoch_batch_indices(Dataset(), seed=42, epoch=2, rank=rank, world_size=8)
            == expected[rank::8]
        )


@pytest.mark.parametrize("seed", [None, True, -1, 2**64, 1.5])
def test_invalid_sampling_seeds_fail_closed(seed):
    with pytest.raises(ValueError, match="sampling_seed"):
        replacement_plan(17, 4, 2, seed)


@pytest.mark.parametrize(
    "mutation",
    [
        {"tail_policy": "repeat_head"},
        {"sample_exposures_per_epoch": 17},
        {"world_size": 1},
        {"shuffle": "runner_epoch_shuffle_of_batches_only"},
        {"sampling": {"algorithm": "PCG64DXSM"}},
        {"sampling": {"numpy_version": "unknown"}},
        {"sampling": {"replacement": False}},
        {"sampling": {"replacement": 1}},
    ],
)
def test_incompatible_schedule_or_algorithm_is_rejected(mutation):
    plan = replacement_plan(17, 4, 2, 42)
    changed = copy.deepcopy(plan)
    if "sampling" in mutation:
        changed["sampling"].update(mutation["sampling"])
    else:
        changed.update(mutation)
    with pytest.raises(ValueError, match="contract differs"):
        validate_replacement_plan(changed, 17, 4, 2)


def test_actual_dataset_draw_count_is_rounded_replacement_not_repeat_head():
    plan = replacement_plan(558206, 8, 8, 42)
    values, record = replacement_epoch(plan, 558206, 0)
    assert plan["sample_exposures_per_epoch"] == len(values) == 558208
    assert "repeated_head_samples" not in plan
    assert len(values) // 64 == 8722
    assert 0 <= values.min() and values.max() < 558206
    assert 340000 < len(set(values)) < 370000
    assert record["epoch_seed"] == 42


def test_task_setting_episode_sampler_is_deterministic_and_hierarchical():
    episodes = [
        {"task": "task_b", "setting": "randomized", "samples": 1000},
        {"task": "task_a", "setting": "clean", "samples": 1000},
        {"task": "task_b", "setting": "clean", "samples": 1000},
        {"task": "task_a", "setting": "randomized", "samples": 1},
        {"task": "task_a", "setting": "randomized", "samples": 1000},
    ]
    plan = balanced_replacement_plan(episodes, 4, 2, 42)
    values, record = replacement_epoch(plan, 4001, 0, episodes)
    assert plan["sampling"]["stratum_count"] == 4
    assert plan["sampling"]["task_count"] == 2
    assert plan["sampling"]["distribution"] == "uniform_task_setting_then_episode_then_valid_frame"
    assert len(values) == 4008 and values.dtype == np.int64 and not values.flags.writeable
    assert record == replacement_epoch(plan, 4001, 0, episodes)[1]
    assert record["algorithm"] == "numpy_pcg64_task_setting_episode_frame_v1"
    # The one-frame episode receives about half of its stratum despite the
    # neighboring episode being 1000x longer; this distinguishes episode-first
    # sampling from frame weighting.
    one_frame_draws = int(np.count_nonzero(values == 3000))
    assert 400 < one_frame_draws < 600
    assert 0 <= values.min() and values.max() < 4001


def test_balanced_sampler_requires_complete_settings_and_binds_inventory():
    episodes = [
        {"task": "task", "setting": "clean", "samples": 2},
        {"task": "task", "setting": "randomized", "samples": 3},
    ]
    plan = balanced_replacement_plan(episodes, 1, 1, 7)
    changed = copy.deepcopy(episodes)
    changed[0]["samples"] = 1
    with pytest.raises(ValueError, match="contract differs|sample_count"):
        validate_replacement_plan(plan, 5, 1, 1, changed)
    with pytest.raises(ValueError, match="both clean and randomized"):
        balanced_replacement_plan(episodes[:1], 1, 1, 7)


def test_data_sampler_preserves_torch_model_rng():
    torch = pytest.importorskip("torch")
    state = torch.random.get_rng_state().clone()
    replacement_epoch(replacement_plan(17, 4, 2, 42), 17, 0)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_prepare_data_cli_only_exposes_explicit_product_sampling():
    from dexinf.cli import parser

    base = [
        "prepare-data",
        "--model",
        "teacher",
        "--jsonl-dir",
        "data",
        "--image-dir",
        "video",
        "--opendm-source",
        "opendm",
        "--out",
        "raw.json",
    ]
    defaults = parser().parse_args(base)
    assert defaults.sampling is None and defaults.sampling_seed is None
    args = parser().parse_args(base + ["--sampling", "frame-replacement", "--sampling-seed", "42"])
    assert args.sampling == "frame-replacement" and args.sampling_seed == 42
    balanced = parser().parse_args(
        base + ["--sampling", "task-setting-episode-replacement", "--sampling-seed", "42"]
    )
    assert balanced.sampling == "task-setting-episode-replacement"
    for mode in ("A_roles", "B_epoch", "C_replacement"):
        with pytest.raises(SystemExit):
            parser().parse_args(base + ["--sampling", mode])
