# SnapFlow reference evaluation image

This layer prepares the **Python quality-evaluation reference**, separate from
the Rust native serving bundle. Use the validated OpenDM environment as
`BASE_IMAGE`, with Python at `/opt/conda/envs/opendm/bin/python`.

The build context contains this Dockerfile, a clean checkout of the unpublished OpenDM revision in
`opendm/` (including its local Git identity), and the dexinf wheel in `wheels/`.
Never include credentials, datasets or model weights. The OpenDM revision is
checked in the build and again by the evaluation entry at startup.

```bash
docker build --network none --build-arg BASE_IMAGE=YOUR_FIXED_IMAGE_DIGEST \
  -t dexinf-reference:local /path/to/context
```

The image sets `DEXINF_OPENDM_SOURCE=/opt/opendm`, so you
can run the frozen `tools/scripts/eval/serve_snapflow_reference.py` using its
standard model/port arguments. The service code checkout and student package
remain separate, recorded inputs; use a checkout compatible with the student's
recipe schema. No training or evaluation is performed by building this image.
