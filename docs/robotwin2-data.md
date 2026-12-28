# RoboTwin2 raw training data

`dexinf.distill.opendm_data` indexes the JSONL/MP4 dataset at preparation time
and runs the pinned OpenDM transforms and `TrainingCollator` when loading
a batch. Obtain the [required OpenDM revision](../tutorial/installation.en.md)
before preparing the manifest.

## Prepare and load

```bash
python -m dexinf prepare-data --model ./models/DM05-robotwin2 \
  --jsonl-dir ./data/robotwin2.0 --image-dir ./data/robotwin2.0/video \
  --opendm-source ./opendm-builder --batch-size 8 --world-size 1 \
  --sampling frame-replacement --sampling-seed 42 \
  --out ./data/robotwin2-manifest.json
```

```python
import torch

from dexinf.models import resolve_model
from dexinf.distill.config import SnapFlowRecipe
from dexinf.distill.opendm_data import OpenDMRawBatches

source = resolve_model("./models/DM05-robotwin2")
data = OpenDMRawBatches(
    "./data/robotwin2-manifest.json",
    source,
    SnapFlowRecipe(batch_size=8),
)
batch = data.load(0, device="cpu", dtype=torch.float32)
```

The manifest kind is `snapflow_opendm_raw`. `len(data)` returns batch count,
`data.entries[i]["samples"]` exposes dataset/episode/frame identities, and `load` returns
exactly `input_ids`, `attention_mask`, `token_type_ids`, `pixel_values`, `action`, and
`action_mask`.

## Transform contract

1. Build 50-step absolute actions from following 14D states.
2. Decode head, left-wrist and right-wrist RGB frames in that order.
3. Pad to square and resize to 448×448 without augmentation.
4. Apply teacher q01/q99 state/action normalization with clipping.
5. Tokenize the `Aloha RoboTwin2` prompt, state and camera labels at maximum length 1024.
6. Pad action width to 32 and collate; the first 14 dimensions are valid and the rest masked.

The final observation is excluded. A short future horizon repeats the last state according
to the upstream transform. Preparation hashes the index, referenced JSONL/video files,
norm/processor assets and transform source; construction and loading recheck them.

## Layout, index and sampling

Nested input is `jsonl/<task>/{clean,randomized}/episodeN.jsonl` with matching videos under
`video/<task>/<setting>/episodeN/`. Generate the absolute-path `index_cache.json` once with
OpenDM's `build_index_cache`, retain its order, and never overwrite an indexed dataset in use.

| `--sampling` | Stable behavior |
|---|---|
| default | Ordered population; `repeat_head` pads a complete global batch |
| `frame-replacement` | Uniform replacement over all valid frames using the explicit seed |
| `task-setting-episode-replacement` | Replacement by task/setting, then episode, then frame |

Replacement modes require `--sampling-seed`; schema v2 records the algorithm, NumPy version,
population order, draw count and rank sharding. Prepare-time batch size must match the recipe, and world size must match
the launch's `WORLD_SIZE`. The example above uses one process. For an eight-rank
launch, prepare a separate manifest with `--world-size 8`. The v2 loader initializes
epoch zero. Call `data.set_epoch(epoch)` to select subsequent draws. Sampling
does not consume global Python, NumPy or model Torch RNG state.

## Validation

```bash
python -m pytest -q tests/test_frame_sampler.py tests/test_opendm_distill_data.py
```

These CPU tests cover manifests, sampling and tamper rejection. Supplying
`DEXINF_TEST_RAW_OPENDM_SOURCE`, `DEXINF_TEST_RAW_TEACHER`,
`DEXINF_TEST_RAW_EPISODE`, and `DEXINF_TEST_RAW_IMAGE_DIR` also compares one
decoded batch with the pinned OpenDM pipeline.
