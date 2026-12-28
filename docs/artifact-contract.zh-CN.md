# 模型、部署包与请求格式

## Portable model package

`model_package` 使用 schema 1。根目录的 `manifest.json` 记录 `model_id`、
`family`、`variant`、`definition`、`effective_config`、`source` 和 `files`。
`files` 按相对路径列出 loader 使用的文件大小和 SHA-256。

DM0.5 需要完整的 `model.safetensors`、config、tokenizer/processor 和 normalization
文件。`resolve_model` 按注册的文件身份解析模型，保留原始 config，再依据模型定义生成
`effective_config`。例如 DM0.5 LIBERO 的原始 chunk 为 50，推理取 10，而 RoboTwin2
保持 50。两者内部 action 宽度均为 32，返回的物理 action 宽度分别为 7 和 14。

## Target execution bundle

`execution_bundle` 使用 schema 2。manifest 另含 `plan`、`target` 和 `runtime`。
`runtime.executable` 指向文件清单中可执行的 `runtime/bin/dexinf`，其子命令包括
`serve` 和 `infer`。DM0.5 还将 `runtime.dm05.config` 及相应 backend 的运行资产列入清单。
loader 校验文件大小、哈希和路径，随后由模型 adapter 校验采样、几何形状和 backend。

`bundle_sha256` 是 `manifest.json` **原始字节**的 SHA-256。验证记录保存在
`validation/` 并引用这个哈希。正常启动需要 `status.json` 中的 `bundle_sha256`
匹配，`fixed_input.status` 为 `passed`，且所引用记录的路径和 SHA-256 可校验。
记录绑定源模型、输入、噪声和输出覆盖范围。[固定输入记录 schema](../dexinf/contracts/schemas/fixed-input-parity-v1.json)

`--candidate` 允许在 fixed-input parity 待验时启动，仍会验证文件、程序、目标 GPU
及模型配置。修改权重、引擎或程序后，需为新 bundle 建立对应的验证记录。

## HTTP 接口

`GET /v1/model` 返回 `model_id`、`family`、`variant`、`bundle_sha256`、相机顺序
和 state/action 维度。对 DM0.5、PI0.5，Python `Client` 读取这些字段，在请求中
发送 `expected_bundle_sha256` 并检查响应身份。同一 URL 的服务重启后，原客户端
也能检测 bundle 变化。

`POST /v1/infer` 在 JSON 中接收指令、未归一化的 state 和按相机命名的图像。
图像为 base64 编码的 PNG/JPEG 字节，Python 客户端默认使用 PNG。响应包含
模型和 bundle 身份、actions、shape、timings 及 request ID。
[请求 schema](../dexinf/contracts/schemas/inference-request-v1.json) · [DM1-Flash multipart 接口](dm1flash.zh-CN.md#process-frame-schema)

## 闭环评测记录

使用外部 [dexbotic-benchmark](https://github.com/dexmal/dexbotic-benchmark) 客户端
运行 LIBERO 或 RoboTwin2，保存 benchmark commit、配置、镜像 digest、bundle 身份和
逐 episode 输出。DM0.5 的 `validate --record` 需要 bundle 已通过 fixed-input parity，再导入与原始模型及 bundle 匹配的 `quality_record`。
只有汇总成功率时无法还原这份记录。[评测和导入步骤](../tutorial/evaluation.zh-CN.md)
