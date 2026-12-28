# 评测与验收

中文 · [English](evaluation.en.md)

## 四层证据

1. artifact：文件、来源和 provider 完整；
2. parity：相同输入/噪声下完整 normalized/actions 对照；
3. quality：具体环境、任务、初始状态和 seed 的闭环成功率；
4. release：同一个 bundle 同时绑定以上证据与正式时延。

candidate 构建不等于 parity；parity 不等于任务质量；旧 bundle 的记录不能转移到新字节。

## PI0.5 fixed-input parity

对原权重 `base` bundle，使用相同模型和采样配置生成的 fixture 比较归一化输出和最终动作。

```bash
python -m tools.diagnostics.pi05_rust_execution_smoke \
  --bundle ./bundles/pi05-libero \
  --fixtures /path/to/policy-reference-fixtures \
  --normalized-reference /path/to/expected.normalized.f32 \
  --out ./eval/pi05-candidate-smoke \
  --port 18095
```

核对通过的记录后，挂接 parity sidecar 并验证常规启动。

```bash
python -m tools.diagnostics.pi05_rust_attach_parity \
  --bundle ./bundles/pi05-libero \
  --smoke ./eval/pi05-candidate-smoke \
  --fixtures /path/to/policy-reference-fixtures \
  --normalized-reference /path/to/expected.normalized.f32
python -m tools.diagnostics.pi05_rust_execution_smoke \
  --bundle ./bundles/pi05-libero \
  --fixtures /path/to/policy-reference-fixtures \
  --normalized-reference /path/to/expected.normalized.f32 \
  --out ./eval/pi05-ordinary-start-smoke \
  --port 18095 --require-parity
```

检查覆盖全部 320 个归一化值和 70 个动作值，并核对请求、噪声和文件身份。挂接操作只写验证 sidecar。`snapflow1` 需要匹配该 student 的参考输出和验证记录。

## 闭环评测统一使用外部客户端

本仓库不再内置 LIBERO 或 RoboTwin2 环境循环。两类闭环评测统一由
[dexbotic-benchmark](https://github.com/dexmal/dexbotic-benchmark) 发起；dexinf 只提供模型服务。
下面的命令按已核对的 `a95078624bd6d6ba5922071a5dd347d0d604ee8c` 修订编写。正式结果必须记录
实际 benchmark commit、配置、镜像 digest、bundle SHA256、seed 和原始输出目录。

```bash
git clone https://github.com/dexmal/dexbotic-benchmark.git
cd dexbotic-benchmark
git checkout a95078624bd6d6ba5922071a5dd347d0d604ee8c
git submodule update --init --recursive
```

先让 bundle 服务监听 benchmark 默认端口。未完成 parity 的产物保留 `--candidate`；这不会
跳过 bundle 身份或输入检查。

```bash
/path/to/dexinf-eval/bundles/MODEL/runtime/bin/dexinf serve \
  --bundle /path/to/dexinf-eval/bundles/MODEL --candidate \
  --device cuda:0 --host 0.0.0.0 --port 7891

curl --fail http://127.0.0.1:7891/ready
curl --fail http://127.0.0.1:7891/v1/model
```

外部客户端使用其 `legacy` API，经 multipart `POST /process_frame` 调用服务。不要选
`api_style: v1`：dexbotic-benchmark 的 v1 JSON 是它自己的兼容格式，不等同于 dexinf 的
身份绑定 `/v1/infer` 合同。

| 评测 | benchmark 配置 | 必须保持的字段 | 返回动作 |
|---|---|---|---|
| DM05 LIBERO | `evaluation/configs/libero/example_dm05_libero.yaml` | `api_style: legacy`、两张图、`send_state: true`、`replan_step: 10` | `10×7` |
| PI0.5 LIBERO | `evaluation/configs/libero/example_pi0_libero.yaml` | `api_style: legacy`、两张图、`send_state: true`、`replan_step: 5` | `10×7` |
| DM05 RoboTwin2 | `evaluation/configs/robotwin2/example_robotwin2.yaml` | `api_style: legacy`、三张图、`action_mode: absolute`、`action_horizon: 50` | `50×14` |

把 `base_url` 设为 `http://localhost:7891`。RoboTwin2 仓库内示例当前默认是
`action_horizon: 8`、`action_mode: relative`，运行 dexinf 前必须在复制出的配置里改为表中的
`50` 和 `absolute`。LIBERO 的 `benchmark` 可选
`libero_spatial`、`libero_goal`、`libero_object` 或 `libero_10`；每次运行前复制示例配置，
把最终配置与结果一起保存。benchmark 客户端负责相机翻转、resize、quaternion 到 axis-angle、
环境 reset 和动作执行。PI0.5 multipart 适配层只把客户端的 256×256 图像缩放到模型原生的
224×224；服务端不会重复相机或机器人状态变换。

### LIBERO

外部仓库推荐使用其镜像作为评测客户端：

```bash
cd /path/to/dexbotic-benchmark
docker run --rm --gpus all --network host \
  -v "$PWD:/workspace" -w /workspace \
  docker.io/dexmal/dexbotic_benchmark:latest \
  bash /workspace/scripts/env_sh/libero.sh \
  /workspace/evaluation/configs/libero/example_dm05_libero.yaml
```

PI0.5 将最后一个配置路径换成 `example_pi0_libero.yaml`。四套 suite 都需要分别执行；
单 task/单 episode smoke 只能检查接线，不能替代完整质量协议。输出保存在外部仓库配置的
`output_dir`（shell 入口会创建带时间戳的结果目录）。

### RoboTwin2

先按外部仓库文档下载 RoboTwin2 assets，再运行：

```bash
cd /path/to/dexbotic-benchmark
docker run --rm --gpus all --network host \
  -v /path/to/assets:/app/assets \
  -v /path/to/assets:/app/RoboTwin/assets \
  -v "$PWD/evaluation:/app/evaluation" \
  -v "$PWD/scripts:/app/scripts" \
  -v "$PWD/result_test:/app/result_test" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  docker.io/dexmal/dexbotic_benchmark:latest \
  bash scripts/env_sh/robotwin2.sh \
  evaluation/configs/robotwin2/example_robotwin2.yaml
```

### 导入质量记录

在 dexinf 仓库根目录执行，bundle 须已通过 fixed-input parity。`--reference` 指定构建
candidate bundle 的模型包，`--quality-baseline` 指定在同一批场景评测的原始模型。

**RoboTwin2 已有评测结果。** 将一步 candidate 和十步 baseline 的完整导出文件分别保存为 `eval/candidate-run.json` 和 `eval/baseline-run.json`。每份文件需包含 48 个成功的 shard 和逐 episode 结果。
[评测协议](../dexinf/evaluation/protocols/robotwin2-dexinfer-confirmation-20260915-v1.json)
固定 evaluator、baseline、50 个 task、两种 setting，以及每个组合的 100 个 seed。

```bash
python -m dexinf validate --bundle ./bundles/dm05flash-robotwin2 \
  --reference ./models/dm05flash-robotwin2 --quality-baseline ./models/DM05-robotwin2 \
  --suite robotwin2-full --candidate-run-json eval/candidate-run.json \
  --baseline-run-json eval/baseline-run.json --out eval/robotwin2-quality.json
```

该命令将质量记录写入 `--out` 并导入 bundle。再次导入时，将两个 run 导出参数和 `--out`
替换为 `--record eval/robotwin2-quality.json`。历史收据可沿用当时的协议 manifest SHA
和 evaluator 路径；导入后的收据只保存 evaluator 路径的哈希。

**已有收据。** LIBERO 使用 schema 1 的 `quality_record`，其中包含 bundle、reference、
baseline 身份和双方按场景配对的 2,000 个 episode 结果。单个汇总成功率不能还原这些数据。

```bash
python -m dexinf validate --bundle ./bundles/dm05flash-libero \
  --reference ./models/dm05flash-libero --quality-baseline ./models/DM05-libero \
  --suite libero-full --record eval/native-libero-full.json
```

导入后的收据在 bundle 的 `validation/quality.json`，判定结果在 `validation/status.json`。
符合固定协议的 RoboTwin2 结果，观测成功率降幅不超过 2.0 个百分点时退出码为 0。
完整的 LIBERO 收据或无固定协议的 RoboTwin2 收据会返回 2：成功数持平或上升时保存为
`imported_pending_protocol`，下降时保存为 `failed`。PI0.5 的任务评测记录单独保存。
[性能与任务质量](../docs/performance.md)
