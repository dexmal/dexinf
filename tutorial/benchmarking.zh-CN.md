# 性能测量

中文 · [English](benchmarking.en.md)

先写清边界，再写数字：

- Model：prepared CPU input、H2D、完整推理/同步、CPU output；
- API：新连接或复用连接、图像是否预编码、JSON、服务处理、响应解析；
- robot loop：另含 RGB 编码、仿真/传感、动作执行与重规划。

至少记录硬件、bundle hash、NFE、chunk、精度、batch/concurrency、warmup、样本数、P50/P99、
冷启动和是否 recompile。不同边界不能相减，外部项目不同协议不能混排。

PI0.5 正式矩阵使用每 phase 50 warmups + 1,000 samples × 2，报告两轮 P50 算术均值并保留
各轮 P99。已发布结果及其口径汇总见 [Performance and quality](../docs/performance.md)。
测速期间关闭 trace；诊断输出、首次 CUDA Graph capture、构建和模型加载单列。

<a id="model-and-api"></a>

## 同请求 Model / API

要计算 API 的模型段与额外开销，必须在**同一次请求**中计时，并在模型输出同步到 CPU
后停表。逐请求要求 `API >= Model`。独立 Model benchmark 与另一轮 API benchmark
不是嵌套关系，不能用两列分位数相减来估算 HTTP 开销。

官方 OpenPI/JAX 的 `policy_timing.infer_ms` 在同步输出前结束，不能作为这里的同步
模型段。若适配器同时返回服务端 `api_model_ms` 和客户端 `api_wall_ms`，计算额外开销时
必须先逐请求相减，再统计差值分位数。独立运行的两个 P50 不能相减。

## HTTP 请求总耗时

先[启动 DM05 LIBERO 服务](../docs/serving.md)。示例用 320×240 JPEG 和 8 维状态验证 HTTP 接口。
图片来源见[样例说明](assets/README.md)。测 PI0.5 时，请用 [224×224 客户端示例](quickstart.zh-CN.md)。

在仓库根目录运行[测速脚本](benchmark_http.py)。

```bash
python tutorial/benchmark_http.py --url http://127.0.0.1:8000 --samples 1000
```

每次采样从 JSON 序列化开始，使用一个新建的 TCP 连接，到客户端解析完响应为止。
图片读取、base64 编码和模型信息查询都在计时前完成。每次计时结束后，脚本核对请求和 bundle 标识，
检查 10×7 动作的形状和数值。脚本采样一轮，跳过 warmup，输出客户端 P50/P99 和服务端耗时。
