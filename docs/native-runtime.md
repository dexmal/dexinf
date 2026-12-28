# DM05 native runtime

DM0.5 uses Rust preprocessing, a C ABI, and C++/CUDA execution. Both build
plans use FP16 TensorRT vision. `bf16_mixed` uses a BF16 prefix and `thor_fp8`
adds the quantized Thor kernels. See the [DM0.5 build reference](build.zh-CN.md).

## Build

Run CPU tests with Rust 1.97.1 and a C/C++ compiler for the tokenizer:

```bash
cargo test --workspace --locked
```

After setting the CUDA and TensorRT paths in the build reference, use
`cargo build --locked --release -p dexinf-runtime --features native-runtime`
to compile the executable for the default native target. The weight packer
(`dexinf pack-weights`) includes the 102 BF16 prefix MLP matrices in the base
pack. Use `python -m dexinf optimize` to assemble the deployment bundle.

## Loading and execution

The bundle selects `runtime.dm05.config`; paths in that TOML are relative to the
bundle root. Packed weights bind the source safetensors and effective configuration.
Engine records bind the source model, vision asset, calibration, target and numerical
libraries. The loader verifies those records and keeps sealed file snapshots for
the session lifetime. See [artifact formats](artifact-contract.zh-CN.md).

One thread owns the native runtime, stream, workspaces and TensorRT contexts. Calls
are serialized and synchronize before returning caller-owned outputs. Shutdown drains
admitted work before destroying the session on its owning thread.

| Profile | Images | Prefix buckets | Returned actions |
|---|---|---|---|
| LIBERO | 2 × RGB 448×448 after preprocessing | Defined by the model and build plan | 10×7 |
| RoboTwin2 | 3 × RGB 448×448 after preprocessing | 896, 1024 | 50×14 absolute qpos |

RoboTwin2 uses head/left/right cameras, 14 quantile-normalized state bins and a
1024-token limit. Its full-attention RoPE retains linear factor 8. It selects the
first 14 columns of the normalized 50×32 actions and denormalizes q01/q99 without
adding the observation state. History is unsupported.

The multipart `/process_frame` route accepts ordered LIBERO or RoboTwin2
observations from the external evaluator. RoboTwin2 transport batches are
validated before admission, then executed serially with model batch size one.
[Client integration](../tutorial/quickstart.en.md) · [Evaluation](../tutorial/evaluation.en.md)

## Public SnapFlow students

The loader checks the package's definition, weights, recipe and teacher/data
provenance, including the four trained target-time parameters. With current
time 1 and target time 0, the student executes one suffix pass and applies
`(masked_noise - clamp(velocity, -20, 20)) * action_mask`.

- Action projections use FP32 operands. The input projection rounds to BF16; the
  output projection, bias, velocity clamp and update retain FP32.
- Q/K/V projections retain separate GEMMs and original weight layouts. Prefix
  output and MLP projections use the actual token count and clear unused bucket rows.
- RMSNorm, RoPE, GELU, gated products and residual additions retain their BF16
  rounding boundaries and reference reduction order.
- Public prefix and suffix attention use the pinned PyTorch/CUTLASS efficient-attention
  kernel. Suffix KV is compacted to actual prefix length plus suffix length, with
  eight-element bias alignment. Empty query rows are zeroed.
- cuBLASLt plans that use split-K partial reduction require FP32 compute-type reduction;
  the public cuBLAS projection path retains its own reference policy.

With the original matrix layouts, prefix output requires 340 MiB, the BF16
prefix MLP 5,100 MiB, suffix output 136 MiB and suffix MLP 816 MiB. The
historical TensorRT FP8 prefix path omits the 5,100 MiB copy. The suffix
attention workspace is 4,916,704 bytes at 1024 prefix and 50 suffix tokens.

## CUDA Graph cache

Public sessions retain up to 64 graphs, keyed by bucket and actual token count, with
LRU eviction. A hit replays one graph. A miss performs two eager warmups, capture,
one validation replay and the request replay: four prefix/suffix executions using the same
request noise; vision runs once before this cache lookup. Logical policy counters advance once. `model_ms` and `graph_ms` include
this cold work; the latter also includes CPU capture/instantiation gaps on a miss.

Graph variants share stable bucket buffers. Each prefix layer retains its configured
TensorRT context; capture must not change its shape, address or context selection.
Execution synchronizes before resource reuse or eviction. `DM05_GRAPH_CACHE_LOG=1`
enables cache and logical-request diagnostics.

## Numerical regression tools

`tests/native/run_public_*_regression.py` exercises production operators with recorded
weights/inputs, graph replay, changed inputs and invalid-buffer cases. The tests cover
QKV, QK norm/RoPE, attention, output projections, MLPs and normalization.
[BF16 reduction regression](../tests/native/run_bf16_reduction_regression.py)
checks native QKV and fixed-bias modulation with recorded inputs.

`tests/native/public_graph_cache_regression.rs` loads a real candidate with fixed
noise and visits 66 token lengths over 141 requests, including eviction/revisit and
image changes. Compile it against the current native libraries. Its executable has a
separate identity from the bundle's deployed binary.

Use `DM05_DEBUG_DUMP_DIR` for intermediate comparisons. Read each dump's dtype and
shape metadata: public action outputs are FP32, while historical dumps can be BF16.
Fused attention omits unmaterialized logits/probabilities and records that omission;
stale files at those paths are rejected.

## Generated assets

Native builds consume checked-in SM89 AOT sources. Regeneration requires the pinned
OpenDM/Torch/Triton environment:

```bash
python -m dexinf.build.native_build.robotwin_aot --output-dir /new/workdir/robotwin2_suffix50
python -m dexinf.build.native_build.snapflow_aot --help
```

The first command requires an empty output directory; `--dry-run` prints its compile
specifications without importing Torch/Triton. The attention header closure, source
hashes, reconstruction script and licenses live under
`runtime/native/dm05/third_party/public_attention/`.

## Thor FP8 运行与验证

先按 [Thor 构建说明](build.zh-CN.md#thor-fp8-构建与组装)生成 bundle 和 ABI 11 诊断共享库。
从仓库根目录运行，沿用 `THOR_BUNDLE`、`THOR_WORK`、`THOR_REFERENCE`、
`THOR_CHECKPOINT`、`THOR_CALIBRATION` 和 `THOR_DIAGNOSTIC_LIBRARY`。
参考端需安装 `dexinf-thor` 的 Python GPU 依赖、Rust 图片预处理扩展和 Flask，
使用 Python 3.10 时另需 `tomli`。

[对齐脚本](../tools/scripts/native/validate_dm05_thor.py)从 bundle 读取 engine、
权重和采样配置。它支持 legacy Euler 十步（native mode 0）及历史 SnapFlow 单步
（mode 1）。公开 `model_package` student 使用 mode 2 的 FP32 action projection/update，
需要单独的参考实现。LIBERO fixture 的 robot label 为 `franka`，RoboTwin2 为
`Aloha RoboTwin2`。

| bundle | 图片顺序 | 返回动作 | 默认 buckets | 30 次回放 |
| --- | --- | --- | --- | --- |
| dm05-libero | Head、Left wrist | `10×7` | 576/704/768/896/1024 | 3 cases × 5 buckets × 2 repeats |
| dm05-robotwin2 | Head、Left wrist、Right wrist | `50×14` | 896/1024 | 3 cases × 2 buckets × 5 repeats |

### 1. 导出参考 fixture

```bash
# 与 build.zh-CN.md 的 LIBERO 示例相配。RoboTwin2 需加上右腕图像并设 THOR_REPEATS=5。
THOR_IMAGES=(/absolute/path/to/head.png /absolute/path/to/left-wrist.png)
export THOR_REPEATS=2

# 每次导出使用独立空目录；脚本拒绝覆盖已有 fixture 或报告。
export THOR_VALIDATION=$(mktemp -d "$THOR_WORK/validation.XXXXXX")

python tools/scripts/native/validate_dm05_thor.py reference \
  --bundle "$THOR_BUNDLE" \
  --reference "$THOR_REFERENCE" --checkpoint "$THOR_CHECKPOINT" \
  --calibration "$THOR_CALIBRATION" \
  --reference-preprocess rust --images "${THOR_IMAGES[@]}" \
  --cases 0 1 2 \
  --full-request-fixture --output "$THOR_VALIDATION"
```

每个 bucket 输出三个 `b<bucket>-case<case>.npz`，包括 token、mask、图片、
实际 BF16 噪声和 `chunk×32` 参考 normalized actions。完整请求另存为
`request.json`、`noise.bf16` 和 `full-request-reference.npz`。`fixtures.json`
记录 bundle、参考源码和各输入输出的哈希。参考进程退出后再回放，以释放显存。

### 2. 回放 30 次固定输入

```bash
python tools/scripts/native/validate_dm05_thor.py native \
  --bundle "$THOR_BUNDLE" \
  --library "$THOR_DIAGNOSTIC_LIBRARY" \
  --cases 0 1 2 --repeats "$THOR_REPEATS" \
  --output "$THOR_VALIDATION"
```

同一个 runtime 实例按升序、降序交替访问 bundle 的所有桶，每桶三个 case。
上表的两种配置各执行 30 次；其他 repeat 数按 `桶数 × 3 × repeats` 记录真实次数。
`parity.json` 只有在全部输出有限且逐元素完全相等、实际桶正确、每次 suffix
执行计数匹配 bundle 的采样配置时才为 `passed`。失败返回非零并保留报告。
此步骤检查 prepared tensors 的完整动作输出；原始图片解码、Rust 预处理和
动作反归一化由下一步单独检查。

### 3. 完整图片请求对齐

```bash
"$THOR_BUNDLE/runtime/bin/dexinf" infer \
  --bundle "$THOR_BUNDLE" --candidate --device cuda:0 \
  --request "$THOR_VALIDATION/request.json" \
  --noise-bf16 "$THOR_VALIDATION/noise.bf16" \
  --out "$THOR_VALIDATION/full-request-native.json"

python tools/scripts/native/validate_dm05_thor.py full-request \
  --bundle "$THOR_BUNDLE" \
  --native-result "$THOR_VALIDATION/full-request-native.json" \
  --output "$THOR_VALIDATION"
```

使用 bundle 内的可执行程序，以满足其可执行文件身份检查。
`full-request-parity.json` 检查当前 bundle 的 `chunk×action_dim` 返回动作完全相等、
`execution_mode="thorFP8"` 和实际 BF16 噪声哈希，并记录 bundle/request 身份。
`--noise-bf16` 是本地诊断入口；HTTP 请求没有此 override 字段。

### 4. HTTP 延迟测量

先启动 native 服务（终端 A）：

```bash
"$THOR_BUNDLE/runtime/bin/dexinf" serve \
  --bundle "$THOR_BUNDLE" --candidate \
  --device cuda:0 --host 127.0.0.1 --port 18981
```

确认 `/ready` 返回成功后，在已设置 `THOR_BUNDLE` 和 `THOR_VALIDATION` 的终端 B 运行。
HTTP 图片、指令和状态从已验证的 `request.json` 读取：

```bash
curl --fail http://127.0.0.1:18981/ready
python tools/scripts/native/benchmark_dm05_thor_http.py \
  --bundle "$THOR_BUNDLE" \
  --implementation native --url http://127.0.0.1:18981 \
  --parity "$THOR_VALIDATION/parity.json" \
  --full-request-parity "$THOR_VALIDATION/full-request-parity.json" \
  --warmup 20 --samples 100 --output "$THOR_VALIDATION/http-native.json"
```

结束 native 服务并等待 GPU 内存释放，再在终端 A 启动参考服务：

```bash
python tools/scripts/native/validate_dm05_thor.py serve-reference \
  --bundle "$THOR_BUNDLE" \
  --reference "$THOR_REFERENCE" --checkpoint "$THOR_CHECKPOINT" \
  --calibration "$THOR_CALIBRATION" \
  --reference-preprocess rust --images "${THOR_IMAGES[@]}" \
  --port 18982 --output "$THOR_VALIDATION"
```

终端 B 使用同一组图片及通过的对齐报告：

```bash
curl --fail http://127.0.0.1:18982/health
python tools/scripts/native/benchmark_dm05_thor_http.py \
  --bundle "$THOR_BUNDLE" \
  --implementation reference --url http://127.0.0.1:18982 \
  --parity "$THOR_VALIDATION/parity.json" \
  --full-request-parity "$THOR_VALIDATION/full-request-parity.json" \
  --warmup 20 --samples 100 --output "$THOR_VALIDATION/http-reference.json"
```

[HTTP 测量脚本](../tools/scripts/native/benchmark_dm05_thor_http.py)校验两份
parity 报告和实际服务身份。上述命令使用单并发、20 次预热和 100 个计时样本。
输出 mean/p50/p90/p99、原始耗时和服务端 timing。客户端计时包含 JSON/HTTP、
图片解码、预处理、模型和后处理，排除图片编码、启动与预热。

闭环任务评测使用外部客户端，配置见[评测教程](../tutorial/evaluation.zh-CN.md)。
