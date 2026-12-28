# Client integration

English · [中文](quickstart.zh-CN.md)

Install the [Python client](installation.en.md), build a
[DM05](dm05-inference.en.md) or [PI0.5](pi05-inference.en.md) bundle, and start it using
[Native serving](../docs/serving.md). That guide uses port 8000; the README's prebuilt
PI0.5 example uses 8001. Match the URL to your service.

## Check readiness and model identity

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/ready
curl --fail http://127.0.0.1:8000/v1/model
```

`/v1/model` reports bundle SHA-256, model ID, camera names, state width and action
shape. `Client` checks these contracts and the identity returned by inference.

## Send a test observation

Run the [Python client example](../README.md#call-from-python) from the checkout root. It reads the [two JPEGs and example state](assets/README.md), resizes the images to 224 × 224 for PI0.5, and prints the action shape. Set the URL to the port of your service.

The client accepts RGB PIL images, RGB `uint8` arrays shaped `(H, W, 3)`, encoded image bytes, or local image paths. It encodes images on the client and checks the camera names, state and action dimensions, and bundle identity. Use images and measured state from the same observation when integrating a robot.

## Inputs and control loop

| Model | Camera keys | State | Returned actions | Evaluated replan interval |
| --- | --- | --- | --- | --- |
| DM05 LIBERO | `agentview_image`, `robot0_eye_in_hand_image` | 8 | `10×7` | 10 actions |
| PI0.5 LIBERO | `agentview_image`, `robot0_eye_in_hand_image` | 8 | `10×7` | 5 actions |
| DM05 RoboTwin2 | `head_camera_rgb`, `left_camera_rgb`, `right_camera_rgb` | 14 | `50×14` absolute qpos | Controller/evaluator configuration |

Execute the configured part of an action chunk, acquire a new observation, then infer
again. Returning 10 actions does not require executing all 10 before replanning.

PI0.5's identity-bound `/v1/infer` requires two **224×224 RGB uint8** images. Its
multipart benchmark adapter additionally accepts the external client's 256×256 images
and resizes them to 224×224. DM05 handles model-specific resize/padding.

The external LIBERO client flips raw simulator images on both axes and converts EEF
quaternions to axis-angle. Send already adapted observations without repeating these
transforms in the service. The benchmark client's `legacy` multipart `/process_frame`
transport differs from dexinf's `/v1/infer` JSON schema; see
[Evaluation](evaluation.en.md).

Next: [Benchmarking](benchmarking.en.md), [Evaluation](evaluation.en.md), or
[Distillation](distillation.en.md).
