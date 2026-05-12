# Sequence Time Feature Plan

## 背景判断

- 当前做法：将样本 `timestamp` 的日内周期特征加入 `user_dense_feat`。
- 观察结果：离线验证 AUC 上升约 `0.0015`，线上评估 AUC 下降约 `0.005`。
- 主要风险：全量数据只覆盖约一周，样本级时间周期特征容易拟合短期流量、曝光策略、负采样分布或活动周期。
- 核心结论：优先避免直接使用当前样本 `timestamp` 的 `hour/weekday` 作为强全局特征，改为基于用户历史行为序列构造时间特征。

## 推荐方案

### 1. 历史行为 token 级时间特征

这是对“往 seq 里做时间特征”的主要理解。

对用户历史序列中的每条行为增加时间信息，而不是把当前样本时间直接放进 `user_dense_feat`：

```text
seq_token_k = item_emb_k
            + domain_emb_k
            + hist_time_emb(timestamp_k)
            + delta_time_emb(sample_timestamp - timestamp_k)
```

优先特征：

- `time_delta_bucket`：历史行为距当前样本的时间间隔分桶。
- `hist_hour_emb`：历史行为发生小时。
- `hist_weekday_emb`：历史行为发生星期。
- `hist_domain_emb`：历史行为所属 domain。

重点是让 DIN、Transformer、attention pooling 等序列模块学习“某条历史行为在多久以前、什么时间发生，以及它对当前候选的影响”。

### 2. Domain 级历史时间统计特征

对 domain 域做历史时间特征加到 `user_dense_feat`，属于广义历史时间建模，但不是最标准的“往 seq 里做时间特征”。

可作为辅助特征使用，要求所有统计都只能使用 `sample_timestamp` 之前的历史行为：

- `candidate_domain_last_gap`：候选 domain 最近一次行为距今多久。
- `candidate_domain_recent_cnt_1h/6h/24h/7d`：不同窗口内的行为次数。
- `candidate_domain_decay_cnt`：按时间衰减后的行为强度。
- `domain_hist_hour_distribution`：用户在该 domain 下的历史活跃时间分布。

该方案可解释性较强、实现成本较低，但会丢失序列中每条行为的细粒度时间结构。

### 3. Target-aware 序列时间交互

在候选 item 与历史行为做 attention 时加入相对时间信息：

```text
attention_score_k = f(
  candidate_item_emb,
  hist_item_emb_k,
  hist_domain_k,
  time_delta_bucket(sample_timestamp - hist_timestamp_k),
  same_domain(candidate_domain, hist_domain_k)
)
```

该方案适合精排模型，能够学习“当前候选与哪条历史行为相关，以及相关性如何随时间间隔衰减”。

## 实施计划

1. 下线或弱化当前样本 `timestamp` 的直接周期特征，避免 `sample_hour_sin/cos`、`sample_weekday` 作为主模型强特征。
2. 为历史行为序列补充 `hist_timestamp`，构造 `time_delta_bucket`、`hist_hour`、`hist_weekday` 等 token 级时间特征。
3. 将 token 级时间特征接入现有序列模块，优先采用 embedding 后与 `item/domain` embedding 相加或 concat 后过 MLP。
4. 增加 candidate domain 相关的历史时间统计特征，作为 `user_dense_feat` 的辅助输入。
5. 若主模型包含 target attention，再把 `time_delta_bucket`、`same_domain` 等特征加入 attention scoring 网络。

## 验证方案

- 使用严格时间切分验证，训练集与验证集按未来时间划分，避免随机切分放大时间特征收益。
- 对比实验至少包含：
  - baseline：无时间特征。
  - sample timestamp 周期特征。
  - seq token 级时间特征。
  - seq token 级时间特征 + domain 历史时间统计。
- 重点观察线上/离线一致性，而不是只看离线 AUC。
- 分 domain、分小时、分新老用户、分行为序列长度评估，确认收益是否来自稳定的用户兴趣建模。

## 预期结论

当前问题更可能不是“时间特征无效”，而是“样本级当前时间特征语义过强且不稳定”。更稳妥的方向是把时间信息绑定到历史行为序列上，表达用户兴趣的近期性、节奏和 domain 内活跃模式。Domain 级历史时间统计可以作为辅助方案，但主方案应优先落在历史行为 token 级时间特征与 target-aware 时间交互上。
