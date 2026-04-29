# 2026-04-29 改动日志

## 概览

- 优化数据加载、训练循环和注意力 mask 构造，降低训练固定开销。
- 修复 AMP 默认开启导致的 `fp16` 训练不稳定、`loss=nan` 和 AUC 崩坏问题。
- 修复 EarlyStopping 在 GPU 上保存整份模型快照导致的显存额外占用。
- 修复禁用 embedding reinit 时仍重建 sparse Adagrad optimizer 的问题。
- 补充 `bf16`、多 epoch 和 reinit 阈值实验，确认主要工程问题与后续优化方向。

## 主要变更

### `dataset.py`

- `PCVRParquetDataset` 新增 `include_metadata` 参数。
- 训练/验证默认不再返回未使用的 `timestamp`、`user_id`。
- 增加 Parquet 列投影，只读取训练所需字段。
- 合并同一 parquet 文件内的 row group 迭代，减少重复打开文件开销。
- 复用 dense/list padding、序列时间戳和时间差计算的 buffer，减少临时数组分配。
- 将负样本下采样提前到 Arrow `RecordBatch` 阶段。
- 验证 DataLoader 新增 `valid_num_workers`，默认使用 `min(4, num_workers)`。
- 暴露 `prefetch_factor` 参数，并在 worker 数大于 0 时启用。

### `trainer.py`

- 使用 `zero_grad(set_to_none=True)` 降低梯度清零开销。
- 新增 `log_every_n_steps`，减少每步 `loss.item()` 引发的 GPU 同步。
- 新增 `grad_clip_norm` 和 `grad_clip_every_n_steps`。
- 默认不在每次验证后执行 `torch.cuda.empty_cache()`。
- 验证阶段改用 `torch.inference_mode()`。
- 支持可选 AMP，默认关闭。
- 修复 `reinit_cardinality_threshold <= 0` 时仍重建 sparse Adagrad optimizer 的问题。
- 修复 Adagrad state 备份判断条件，改为按 `Parameter` 对象匹配。
- 当 reinit 数量为 0 时跳过 sparse optimizer rebuild。

### `model.py`

- `RoPEMultiheadAttention` 的 SDPA attention mask 改为可广播 bool mask，不再显式扩展到 `[B, num_heads, Lq, Lk]`。
- 修复 `reinit_cardinality_threshold=0` 的语义：`0` 表示禁用高基数 embedding 重初始化。
- reinit 日志新增 `skipped_no_embedding`、`max_reinitable_vocab`、`max_skipped_vocab`。

### `train.py`

- 新增数据管道参数：`--valid_num_workers`、`--prefetch_factor`。
- 新增训练循环参数：`--log_every_n_steps`、`--grad_clip_norm`、`--grad_clip_every_n_steps`、`--empty_cache_after_eval`。
- 新增数值/性能参数：`--amp`、`--no_amp`、`--amp_dtype`、`--deterministic`、`--matmul_precision`。
- 修复 AMP 默认行为：只有显式传入 `--amp` 才开启混合精度。
- CUDA 下设置 float32 matmul precision 和 TF32 开关，提升默认 FP32 路径吞吐。

### `utils.py`

- `set_seed(seed, deterministic=False)` 支持显式 deterministic 模式。
- 默认关闭 deterministic cuDNN，开启 cuDNN benchmark。
- `EarlyStopping.best_model` 改为 CPU tensor 快照，避免 GPU 常驻额外模型副本。

## 修复问题

- 修复 `run.sh` 未显式传入 `--amp` 时，`train.py` 自动开启 `fp16` AMP 导致的非有限 loss 和第 1 epoch AUC 异常下降。
- 修复 EarlyStopping 使用 `copy.deepcopy(model.state_dict())` 复制 CUDA tensor，导致第 1 epoch 后 GPU 显存增加约 `1GB` 的问题。
- 修复禁用 reinit 时仍重建 sparse Adagrad optimizer，导致第 2 epoch optimizer state 被扰动的问题。
- 修正 `--reinit_cardinality_threshold 1000000` 实验结论：在当前 `--emb_skip_threshold 1000000` 配置下实际未命中任何可重置 embedding，不能据此判断 reinit 无效。

## 验证结果

- 语法检查通过：

```bash
conda run -n KDD python -m py_compile dataset.py model.py train.py trainer.py utils.py
```

- 默认 FP32、`num_epochs=1`：loss 正常，第 1 epoch `AUC=0.856903`、`LogLoss=0.22943`，与 baseline `AUC=0.85739` 基本一致。
- `--num_epochs 1 --amp --amp_dtype bf16`：训练正常，验证 AUC 约 `0.8569`；GPU 显存约 `8200 MB`，低于原模型约 `10000 MB`。
- `--num_epochs 2` 修复前：第 2 epoch GPU 显存从约 `8200 MB` 增至约 `9300 MB`，第 2 epoch AUC 降至 `0.8438`。
- `--num_epochs 2` 修复 EarlyStopping 和无效 rebuild 后：GPU 显存稳定在约 `8200 MB`；第 2 epoch AUC 约 `0.833`，下降更符合 OneEpoch / data reuse degradation 或过拟合现象。
- `--num_epochs 2 --reinit_sparse_after_epoch 1 --reinit_cardinality_threshold 1000000`：实际 `Re-initialized 0`，表现与不 reinit 基本一致。
- `--num_epochs 2 --reinit_sparse_after_epoch 1 --reinit_cardinality_threshold 500000`：实际 `Re-initialized 3`，第 2 epoch AUC 改善到约 `0.847`，loss 异常有所缓解。
