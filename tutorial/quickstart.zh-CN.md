# 客户端集成

中文 · [English](quickstart.en.md)

按[安装指南](installation.zh-CN.md)安装 Python 客户端，用[原生服务指南](../docs/serving.md)启动 DM05 或 PI0.5 bundle。下例使用 8000 端口。使用 4090D 预构建 PI0.5 示例时，将端口改为 8001。

## 检查服务

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/ready
curl --fail http://127.0.0.1:8000/v1/model
```

`/v1/model` 返回模型名称、bundle SHA256、相机名称、状态和动作维度。

## 图像和状态

[Python 调用示例](../README.zh-CN.md#python-调用)直接使用
[tutorial/assets 中的图片和状态](assets/README.md)，
并在客户端将图片转为 PI0.5 所需的 224×224 RGB。示例中的服务 URL 应与启动端口一致。样例的零状态仅用于接口测试；
实际控制时应使用同一次观测的图像与状态。客户端编码图像后发送，服务端无需访问本地文件路径。

`images` 也接受 RGB `uint8` 数组，形状为 `(H, W, 3)`。`Client` 检查相机名称、状态维度、
返回动作和 bundle 身份；HTTP 错误及超时以异常返回。

## 模型输入与输出

| 模型 | 相机名称 | State | Actions |
|---|---|---:|---:|
| DM05 LIBERO | `agentview_image`, `robot0_eye_in_hand_image` | 8D | `10×7` |
| PI0.5 LIBERO | `agentview_image`, `robot0_eye_in_hand_image` | 8D | `10×7` |
| DM05 RoboTwin2 | `head_camera_rgb`, `left_camera_rgb`, `right_camera_rgb` | 14D | `50×14` absolute qpos |

PI0.5 的身份绑定 `/v1/infer` 要求两张图像均为 **224×224 RGB uint8**；外部 benchmark
经 `/process_frame` 发送的 256×256 图像会在 multipart 适配层缩放到 224×224。DM05 服务
按模型配置执行 resize/padding。

外部 [dexbotic-benchmark](https://github.com/dexmal/dexbotic-benchmark) 客户端对 LIBERO 原始
仿真图像做两轴翻转，将 EEF quaternion 转为 axis-angle。已有适配后的观测可以直接发送，
服务不会再次执行这些变换。

## 控制循环

推理返回一个动作块。使用控制器执行其中一段，取得新观测后再次调用：

| 模型 | 返回动作数 | 已验证的每轮执行步数 |
|---|---:|---:|
| DM05 LIBERO | 10 | 10 |
| PI0.5 LIBERO | 10 | 5 |
| DM05 RoboTwin2 | 50 | 由目标评测或机器人控制器配置 |

## 测速与评测

- [性能测量](benchmarking.zh-CN.md)：预热、Model/API 计时与 P50/P99。
- [评测](evaluation.zh-CN.md)：固定输入对齐，以及通过外部 dexbotic-benchmark 客户端运行闭环评测。
- [蒸馏](distillation.zh-CN.md)：训练、导出 student 和构建一步推理 bundle。
