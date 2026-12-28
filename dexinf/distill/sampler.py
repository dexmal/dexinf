"""Versioned global frame draws; independent of training/model random state."""

import hashlib
import json


ALGORITHM = "numpy_pcg64_integers_int64_v1"
BALANCED_ALGORITHM = "numpy_pcg64_task_setting_episode_frame_v1"


def validate_sampling_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("sampling_seed must be an integer in [0, 2**64)")


def _base_plan(sample_count, batch_size, world_size):
    for name, value in (
        ("sample_count", sample_count),
        ("batch_size", batch_size),
        ("world_size", world_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    global_batch = batch_size * world_size
    draws = ((sample_count + global_batch - 1) // global_batch) * global_batch
    return {
        "batch_size": batch_size,
        "world_size": world_size,
        "tail_policy": "round_epoch_draw_count_up_to_global_batch",
        "sample_exposures_per_epoch": draws,
        "population_order": "index_insertion_order_then_frame_ascending",
        "shuffle": "none_after_global_frame_draws",
    }


def replacement_plan(sample_count, batch_size, world_size, seed):
    import numpy as np

    validate_sampling_seed(seed)
    return {
        **_base_plan(sample_count, batch_size, world_size),
        "sampling": {
            "mode": "frame-replacement",
            "replacement": True,
            "distribution": "uniform_over_valid_frames",
            "seed": seed,
            "epoch_seed": "seed_plus_epoch",
            "algorithm": ALGORITHM,
            "numpy_version": np.__version__,
            "index_dtype": "int64",
            "rank_partition": "contiguous_local_batches_then_rank_stride",
            "role_assignment": "unchanged_recipe_batch_positions",
        },
    }


def _balanced_inventory(episodes):
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Balanced sampling requires a nonempty nested episode inventory")
    groups, records, start = {}, [], 0
    for index, episode in enumerate(episodes):
        task, setting, samples = (
            episode.get("task"),
            episode.get("setting"),
            episode.get("samples"),
        )
        if not isinstance(task, str) or not task or setting not in {"clean", "randomized"}:
            raise ValueError(
                "Balanced sampling requires task and clean/randomized on every episode"
            )
        if type(samples) is not int or samples <= 0:
            raise ValueError("Balanced sampling requires positive episode sample counts")
        record = {
            "episode_index": index,
            "task": task,
            "setting": setting,
            "sample_start": start,
            "samples": samples,
        }
        records.append(record)
        groups.setdefault((task, setting), []).append((start, samples))
        start += samples
    tasks = sorted({task for task, _ in groups})
    expected = {(task, setting) for task in tasks for setting in ("clean", "randomized")}
    if set(groups) != expected:
        raise ValueError(
            "Balanced sampling requires both clean and randomized episodes for every task"
        )
    raw = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return [groups[key] for key in sorted(groups)], {
        "episode_inventory_sha256": hashlib.sha256(raw).hexdigest(),
        "task_count": len(tasks),
        "setting_count": 2,
        "stratum_count": len(groups),
        "settings": ["clean", "randomized"],
        "sample_count": start,
    }


def balanced_replacement_plan(episodes, batch_size, world_size, seed):
    """Equal task/setting strata, then equal episodes, then equal valid frames."""
    import numpy as np

    validate_sampling_seed(seed)
    _, inventory = _balanced_inventory(episodes)
    return {
        **_base_plan(inventory["sample_count"], batch_size, world_size),
        "sampling": {
            "mode": "task-setting-episode-replacement",
            "replacement": True,
            "distribution": "uniform_task_setting_then_episode_then_valid_frame",
            "seed": seed,
            "epoch_seed": "seed_plus_epoch",
            "algorithm": BALANCED_ALGORITHM,
            "numpy_version": np.__version__,
            "index_dtype": "int64",
            "strata_order": "task_then_setting_ascending",
            "rank_partition": "contiguous_local_batches_then_rank_stride",
            "role_assignment": "unchanged_recipe_batch_positions",
            **inventory,
        },
    }


def validate_replacement_plan(plan, sample_count, batch_size, world_size, episodes=None):
    if not isinstance(plan, dict) or not isinstance(plan.get("sampling"), dict):
        raise ValueError("Raw v2 requires an explicit replacement-sampling batching contract")
    mode = plan["sampling"].get("mode")
    if mode == "frame-replacement":
        expected = replacement_plan(
            sample_count, batch_size, world_size, plan["sampling"].get("seed")
        )
    elif mode == "task-setting-episode-replacement":
        expected = balanced_replacement_plan(
            episodes, batch_size, world_size, plan["sampling"].get("seed")
        )
        if expected["sampling"]["sample_count"] != sample_count:
            raise ValueError("Balanced episode inventory does not match sample_count")
    else:
        raise ValueError("Unknown raw v2 replacement sampling mode")
    # Canonical JSON equality also distinguishes booleans from integer fields.
    if json.dumps(plan, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError(
            "Raw v2 batching/PCG64/NumPy contract differs from recipe/WORLD_SIZE/runtime"
        )


def replacement_epoch(plan, sample_count, epoch, episodes=None):
    """Return global draw indices and their reproducible byte identity."""
    import numpy as np

    if type(epoch) is not int or epoch < 0:
        raise ValueError("Sampling epoch must be a nonnegative integer")
    validate_replacement_plan(plan, sample_count, plan["batch_size"], plan["world_size"], episodes)
    seed = plan["sampling"]["seed"] + epoch
    generator = np.random.Generator(np.random.PCG64(seed))
    if plan["sampling"]["mode"] == "frame-replacement":
        indices = generator.integers(
            0, sample_count, size=plan["sample_exposures_per_epoch"], dtype=np.int64
        )
    else:
        groups, _ = _balanced_inventory(episodes)
        count = plan["sample_exposures_per_epoch"]
        choices = generator.integers(0, len(groups), size=count, dtype=np.int64)
        indices = np.empty(count, dtype=np.int64)
        for group_index, group in enumerate(groups):
            positions = np.flatnonzero(choices == group_index)
            if not len(positions):
                continue
            starts = np.asarray([item[0] for item in group], dtype=np.int64)
            lengths = np.asarray([item[1] for item in group], dtype=np.int64)
            episode_choices = generator.integers(0, len(group), size=len(positions), dtype=np.int64)
            frame_offsets = generator.integers(0, lengths[episode_choices], dtype=np.int64)
            indices[positions] = starts[episode_choices] + frame_offsets
    record = {
        "epoch": epoch,
        "epoch_seed": seed,
        "algorithm": plan["sampling"]["algorithm"],
        "draw_count": len(indices),
        "draw_bytes": "little_endian_int64",
        "draw_sha256": hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest(),
    }
    indices.flags.writeable = False
    return indices, record
