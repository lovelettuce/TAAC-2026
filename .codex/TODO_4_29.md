# TODO 2026-04-29：负采样后续实验规划

## 1. 当前实验结论

### RankMixer Baseline

- Baseline：最佳验证 AUC = 0.8607，测试 AUC = 0.8108。
- Baseline + Focal Loss（alpha = 0.9）：最佳验证 AUC = 0.8599，测试 AUC = 0.8080。
- Baseline（epoch = 1）：验证 AUC = 0.8557，测试 AUC = 0.7955。
- Baseline + Focal Loss（alpha = 0.7）+ 负采样（neg_keep_prob = 0.5，epoch = 1）：验证 AUC = 0.8548，测试 AUC = 0.79128。

结论：

- RankMixer 下，Focal Loss 没有带来收益，测试 AUC 下降。
- Focal Loss + 负采样的 1 epoch 结果低于同 epoch Baseline，但该实验同时改变了 loss 和采样，不能单独归因于负采样。

### GroupNSTokenizer Baseline

- Baseline：最佳验证 AUC = 0.861796，测试 AUC = 0.811024。
- Baseline + Focal Loss（alpha = 0.9）：最佳验证 AUC = 0.8622608，测试 AUC = 0.804763。

结论：

- GroupNSTokenizer + BCE 是当前测试 AUC 最好的主线。
- Focal Loss（alpha = 0.9）虽然提升了验证 AUC，但测试 AUC 明显下降，说明泛化变差。
- 后续负采样实验应优先基于 GroupNSTokenizer + BCE，不再和 Focal Loss 绑定测试。

## 2. 负采样策略实验原则

- 不再把 Focal Loss 和负采样一起作为首轮实验变量。
- 负采样实验先保持 BCE，只改变 `neg_keep_prob`。
- 验证集必须保持原始分布，不启用负采样。
- `run.sh` 中建议把默认 `--neg_keep_prob` 改为 `1.0`，避免 Baseline 默认被采样污染。
- 负采样比例的语义为：保留全部正样本，负样本按 `neg_keep_prob` 概率保留。

## 3. 下一轮推荐实验

优先使用 GroupNSTokenizer + BCE。

建议实验：

```bash
# 不采样，确认主 baseline
bash run.sh --loss_type bce --neg_keep_prob 1.0

# 温和负采样
bash run.sh --loss_type bce --neg_keep_prob 0.8

# 中等负采样
bash run.sh --loss_type bce --neg_keep_prob 0.7

# 当前已实现默认强度
bash run.sh --loss_type bce --neg_keep_prob 0.5
```

判断标准：

- 优先看测试 AUC，其次看验证 AUC。
- 如果 `neg_keep_prob = 0.8 / 0.7 / 0.5` 均低于 `1.0`，则随机负采样暂时降优先级。
- 如果某个比例验证和测试同时提升，再围绕该比例做小范围搜索。

## 4. 代码改进方向：Importance Correction

当前 `dataset.py` 只丢弃部分负样本，`trainer.py` 仍按普通 BCE 计算 loss。

这会改变训练目标中的正负样本权重。后续建议在 `trainer.py` 中增加 weighted BCE：

```text
正样本 weight = 1
负样本 weight = 1 / neg_keep_prob
```

例如：

- `neg_keep_prob = 0.5` 时，负样本权重为 2.0。
- `neg_keep_prob = 0.8` 时，负样本权重为 1.25。

建议实现方式：

- `train.py` 将 `args.neg_keep_prob` 继续传给 trainer。
- `trainer.py` 保存 `self.neg_keep_prob`。
- `_train_step()` 在 BCE 分支使用 `reduction='none'` 计算逐样本 loss。
- 对负样本乘以 `1 / neg_keep_prob`，再做均值归一化，避免 loss scale 剧烈变化。
- Focal Loss 分支暂时不混用 correction，等 BCE 实验结论稳定后再考虑。

## 5. 代码改进方向：可复现负采样

当前采样方式是 batch 内 Bernoulli 随机采样：

```text
torch.rand(neg_count) < neg_keep_prob
```

优点是实现轻量，适合流式 parquet；缺点是多 worker 和多 epoch 下样本集合可能变化，实验噪声较大。

后续可以改成 hash-based deterministic sampling：

```text
hash(user_id, item_id, timestamp, seed) 落入前 neg_keep_prob 区间则保留
```

优点：

- 同一 seed 下完全可复现。
- 不依赖 DataLoader worker 数。
- 便于比较不同实验。

注意：

- 如果希望每个 epoch 重新采样，需要把 epoch 加入 hash，但当前 `IterableDataset` 不知道 epoch，改动会更大。

## 6. 更强策略：Hard Negative Mining

如果随机负采样没有收益，建议转向 hard negative mining。

推荐流程：

1. 用当前最强的 GroupNSTokenizer + BCE 训练 baseline。
2. 用 baseline 给训练集负样本打分。
3. 负样本保留策略改成：
   - 保留全部正样本；
   - 保留高分负样本，例如负样本分数 top 30%-50%；
   - 再随机保留一部分普通负样本，保持负样本多样性。

目标：

- 让模型更多学习“看起来像正样本但实际未转化”的边界。
- 避免随机采样丢掉过多有价值的排序负例。

## 7. 推荐实施优先级

1. 将 `run.sh` 默认 `--neg_keep_prob` 调整为 `1.0`，明确区分 baseline 与采样实验。
2. 跑 GroupNSTokenizer + BCE + `neg_keep_prob={1.0,0.8,0.7,0.5}`。
3. 在 `trainer.py` 中增加 weighted BCE / importance correction，再重复 `0.8/0.7/0.5`。
4. 如果 weighted BCE 仍无收益，暂停随机负采样，转向 hard negative mining。
5. Focal Loss 暂时降优先级，不与负采样作为主线组合。

## 8. 风险与注意事项

- 当前负采样不会修改单条样本内的历史行为序列，只会减少训练中看到的负标签 user-item 样本。
- 随机负采样可能降低用户、物品、时间段和上下文的负样本覆盖面。
- 对推荐排序任务而言，负样本曝光本身是重要监督信号，过强采样可能削弱排序边界。
- 所有负采样实验必须保留原始验证集分布，否则验证 AUC 不可比较。
