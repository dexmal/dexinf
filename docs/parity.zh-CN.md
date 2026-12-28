# OpenDM 与 native 固定输入比较

[参考导出器](../tools/scripts/export_opendm_reference.py)在固定 revision 的 OpenDM
上运行 10-NFE base 模型。先按[构建环境](build.zh-CN.md#构建环境)取得该 checkout，
准备同一模型的 vision engine，以及含 `index.json`、请求 JSON 和图片的评测输入目录。
在有 PyTorch、CUDA 和 TensorRT 的环境执行：

```bash
PYTHONPATH=. python tools/scripts/export_opendm_reference.py \
  --opendm-source /sources/opendm \
  --model /models/DM05-libero \
  --requests /requests/libero \
  --vision-engine /engines/libero/vision.engine \
  --limit 4 --output /results/libero-python-reference
```

bucket 默认由 OpenDM 按相机数量选择，可用 `--prefix-buckets` 显式覆盖；比较双方必须使用相同 bucket。运行 native 的镜像还必须提供 CUDA/TensorRT 动态库；pip 安装 TensorRT 时通常需要把其 `tensorrt_libs` 目录加入 `LD_LIBRARY_PATH`，路径取实际镜像安装位置。

所有 case 共用 CPU `torch.Generator`、seed `20260915`、直接以 BF16 生成的 `[1,10,32]` 噪声，保存为 little-endian `noise.bf16`，LIBERO 为 640 bytes。RoboTwin2 的对应 shape 为 `[1,50,32]`。`reference.json` 记录 Torch 版本、噪声 hash、实际模型/engine/源码身份、bucket 与 UTC+8 时间；不要仅依赖 seed 复现不同 Torch 版本的随机数。

每个 case 包含：

- 原始 JSON/PNG；LIBERO 额外生成 named-camera `native-request.json`。
- `input_ids.npy`、`attention_mask.npy`、`token_type_ids.npy`、完整 `pixel_values.npy`、TRT 输入精度的 `pixel_values.fp16` 和 `action_mask.bf16`。
- `normalized_actions.npy` 与 `normalized_actions.bf16`：完整 `[chunk,32]`，尚未裁剪或反归一化。
- `denormalized_actions.npy/json`：OpenDM output transform 得到的 LIBERO `[10,7]` 或 RoboTwin2 `[50,14]`。

先比较输入 token、mask、pixels 和 noise，然后比较完整归一化动作、有效的物理动作维度及反归一化动作。记录 shape、是否有限、max/mean/RMSE、误差最大位置和 BF16 bit mismatch；不要以 padding 维度稀释有效动作误差。native 可用本地诊断参数 `--noise-bf16 /results/libero-python-reference/noise.bf16` 读取同一噪声，调试输出 `action_a.bf16` 用于完整动作比较。开启 dump 的延迟不能作为生产性能数据。

导出完成只标记 `reference_complete`，不更新 bundle manifest 或宣称 native parity/闭环成功率通过。四个固定输入能定位数值差异，不能代替完整任务评测。
