# Native serving

Each execution bundle includes its own native `runtime/bin/dexinf` executable.
For DM1-Flash weights, use the [Docker quick start](dm1flash.md). For DM0.5 or
PI0.5, [build a bundle](../tutorial/README.md) from original weights. The
[prebuilt PI0.5 bundle](model-cards/pi05-libero-rtx4090d-bundle/README.md) is not publicly distributed.

## Serve model assets in Docker

Set `MODEL_ASSETS` to the absolute path of a bundle built for the visible GPU.
The [Docker Hub image](docker.md#publish-to-docker-hub) includes DM1 profiles.
DM0.5 and PI0.5 need their complete bundle and matching dependencies.
With a [custom image](docker.md), you can also supply an asset-only directory
for an included profile. Keep the original schema 2 manifest and all files
except `runtime/bin/dexinf` and `runtime/lib/`. The container stages those
missing files in its writable layer before startup.

```bash
docker run --rm --gpus 'device=0' -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$MODEL_ASSETS",dst=/bundle,readonly \
  dexmal/dexinf:runtime-0.1.1 serve --bundle /bundle --host 0.0.0.0 --candidate
```

For a custom image, use its local tag in the command above.

## Start a service

After [building PI0.5 on RTX 4090D](../tutorial/pi05-inference.en.md#download-and-build-on-rtx-4090d),
run these commands from the checkout root. Adjust `BUNDLE_DIR` for other bundles. Keep
the environment for later `infer` calls. Bundles built from the RTX 4090D asset
kit also need their [host provider libraries](pi05-environment.md#host-environment-for-a-prebuilt-pi05-asset-kit).

```bash
export BUNDLE_DIR="$PWD/bundles/pi05-libero-rust"
export LD_LIBRARY_PATH="$BUNDLE_DIR/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$BUNDLE_DIR/runtime/bin/dexinf" serve \
  --bundle "$BUNDLE_DIR" --candidate \
  --device cuda:0 --host 127.0.0.1 --port 8000
```

A newly built bundle needs `--candidate` until a matching fixed-input parity
record has been attached. Startup always verifies file hashes, executable
identity and target compatibility before loading the model and warming up.

## Check readiness

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/ready
curl --fail http://127.0.0.1:8000/v1/model
```

`/v1/model` reports the bundle identity, camera keys and tensor dimensions.
Send DM05 and PI0.5 observations with the [Python client](../tutorial/quickstart.en.md).
Use the [DM1-Flash multipart API](dm1flash.md#process-frame-schema) for DM1-Flash observations.
The [evaluation guide](../tutorial/evaluation.en.md) covers the external
LIBERO/RoboTwin2 client and its `/process_frame` compatibility transport.

## Infer from a file

```bash
"$BUNDLE_DIR/runtime/bin/dexinf" infer \
  --bundle "$BUNDLE_DIR" --candidate \
  --request ./observation.json --out ./actions.json
```

The JSON request contains `instruction`, `images` and `state`. Camera keys and
dimensions must match the bundle. Image paths such as `{"path": "head.png"}`
are resolved relative to the request file. This command loads the model and exits;
use a persistent HTTP service for a control loop.
