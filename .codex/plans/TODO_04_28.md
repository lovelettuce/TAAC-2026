# TODO 2026-04-28：AUC 提升改造思路

## 1. 当前 baseline 结论

当前项目代码中没有显式的数据集负采样训练逻辑。

已检查的核心文件：

- `dataset.py`
- `train.py`
- `trainer.py`

当前训练逻辑是 pointwise binary classification：

- `dataset.py` 将 `label_type == 2` 映射为正样本 `1`，其他样本映射为负样本 `0`。
- `get_pcvr_data()` 按 Row Group 划分 train / valid，并直接读取原始 parquet 样本。
- `trainer.py` 使用 `BCEWithLogitsLoss` 或 Focal Loss 训练二分类模型。
- 代码中没有 pairwise ranking、listwise ranking、user 内采样、item 替换负采样、按正负比例重采样等逻辑。

## 2. 改造总原则

目标是在不改变官方训练接口的前提下，修改内部训练逻辑，使模型在线上验证时取得更高 AUC。

需要保持稳定的接口包括：

- `train.py` 的启动方式；
- 官方环境变量：
  - `TRAIN_DATA_PATH`
  - `TRAIN_CKPT_PATH`
  - `TRAIN_LOG_PATH`
  - `TRAIN_TF_EVENTS_PATH`
- `get_pcvr_data(...)` 的返回值：
  - `train_loader`
  - `valid_loader`
  - `pcvr_dataset`
- batch 字段名：
  - `user_int_feats`
  - `item_int_feats`
  - `user_dense_feats`
  - `item_dense_feats`
  - `seq_a / seq_b / seq_c / seq_d`
  - `label`
- checkpoint 产物：
  - `model.pt`
  - `schema.json`
  - `ns_groups.json`
  - `train_config.json`

可以修改的是内部实现：

- `dataset.py` 内部训练样本分布；
- `trainer.py` 内部 loss、优化器、scheduler、EMA；
- `model.py` 内部模型结构；
- `train.py` 内部默认配置和模块组装逻辑。

## 3. 推荐负采样方案

优先采用“训练期原始负样本下采样”，不要随机替换 item 造伪负样本。

推荐逻辑：

- 保留全部正样本；
- 对 `label == 0` 的负样本按概率保留；
- 只在训练集启用；
- 验证集必须保持原始分布；
- 不改变 batch 的字段结构。

建议实现位置：

- 在 `dataset.py` 中完成；
- 可以放在 `_convert_batch()` 之后或 `_flush_buffer()` 之后；
- 对所有 tensor 字段按同一个 row mask 过滤；
- `user_id` 这类 list 字段同步过滤；
- `_seq_domains` 这种元信息不做过滤；
- 如果一个 batch 被过滤为空，需要跳过或保留少量负样本兜底。

默认策略：

- 使用内部默认值，例如 `neg_keep_prob = 0.5`；
- 或从环境变量读取，例如 `NEG_KEEP_PROB`；
- 官方平台不设置环境变量时，也必须能正常训练。

## 4. Loss 与训练稳定性增强

负样本下采样会改变训练集正负比例，需要配合 loss 调整。

推荐方向：

- 在 `trainer.py` 的 `_train_step()` 中支持 weighted BCE；
- 或使用当前已有 Focal Loss，并微调 `focal_alpha / focal_gamma`；
- 可以对负样本下采样引入 importance correction，例如负样本权重约为 `1 / neg_keep_prob`；
- AUC 对整体概率校准不敏感，但训练稳定性仍需要关注。

更可能提升线上 AUC 的训练增强：

- 增加 warmup + cosine learning rate scheduler；
- 增加 EMA 权重，并在验证与保存 best checkpoint 时使用 EMA；
- 对高基数 id embedding 增强 dropout；
- 控制序列特征 dropout，降低过拟合；
- 保持验证集原始分布，避免本地验证指标失真。

## 5. 各文件建议改动边界

### `dataset.py`

建议改动：

- 增加训练期负样本下采样；
- 保持验证集不采样；
- 保持返回 batch 字段名不变；
- 不构造随机伪负样本；
- 不依赖 demo 数据中的固定维度或固定列数量。

### `trainer.py`

建议改动：

- 保持 `_train_step(batch)` 接口不变；
- 保持 `ModelInput` 构造方式不变；
- 增加 weighted BCE / focal loss 改进；
- 可增加 EMA；
- 可增加 scheduler；
- 保持 `evaluate()` 使用原始验证集计算 AUC 和 logloss。

### `train.py`

建议改动：

- 不新增必须 CLI 参数；
- 如果增加参数，应有安全默认值；
- 优先使用环境变量或内部默认值；
- 保持官方训练入口兼容；
- 保持 checkpoint sidecar 文件复制逻辑不变。

### `model.py`

建议改动：

- 保持 `forward(ModelInput) -> logits` 不变；
- 保持 `predict()` 返回格式不变；
- 可以在内部增强 classifier 或增加轻量 user-item interaction；
- 避免大幅增加显存和训练不稳定风险。

## 6. 推荐实施优先级

1. `trainer.py`：增加更稳的 loss weighting、scheduler、EMA。
2. `dataset.py`：增加训练期负样本下采样，验证集不变。
3. `model.py`：小幅增强表达能力，例如更强 classifier 或轻量交叉层。
4. `run.sh`：只调整默认超参，不改变官方传参方式。

## 7. 风险控制

需要避免：

- 改变官方训练入口；
- 改变 checkpoint 必需文件结构；
- 在验证集启用负采样；
- 使用 demo 数据推断真实数据固定分布；
- 写死特征维度、列数量或 schema；
- 构造过多伪负样本导致训练分布偏离线上分布。

## 8. 一句话策略

保持官方平台感知到的训练接口完全不变，只在内部增强类别不平衡处理、训练稳定性和模型泛化能力。负采样应优先做成训练集原始负样本下采样，而不是随机构造伪负样本。
