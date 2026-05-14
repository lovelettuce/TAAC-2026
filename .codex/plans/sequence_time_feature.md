# Sequence Time Feature Plan

## 背景判断

- 当前做法：曾尝试将样本 `timestamp` 的日内周期特征加入 `user_dense_feat`。
- 观察结果：离线验证 AUC 上升约 `0.0015`，线上评估 AUC 下降约 `0.005`。
- 主要风险：全量数据只覆盖约一周，样本级时间周期特征容易拟合短期流量、曝光策略、负采样分布或活动周期。
- 当前已验证方案：
  - 原方案一：将用户历史序列特征 embedding 加到序列 token 上，线上 AUC 提升显著，说明“时间信息绑定到历史行为 token”是有效方向。
  - 原方案三：target-aware 序列时间交互在训练时效果较差，已弃用。
- 核心结论：后续不建议继续强化裸 `sample_hour`、`sample_weekday` 等当前样本全局时间特征；应继续围绕历史行为时间结构做轻量、稳定、可解释的增强。

## 后续推荐方案

### 1. Domain 级历史时间统计特征

这是当前最推荐的补充方案，也是历史 token 级时间特征的自然增强。

核心思路：

- 不只依赖序列模型从 token embedding 中学习时间模式。
- 额外构造用户在候选 domain 下的历史时间统计特征。
- 特征进入 `user_dense_feat`、domain dense tower 或 user-domain 交叉 dense 输入。
- 所有统计只能使用 `sample_timestamp` 之前的历史行为，避免时间穿越。

推荐特征：

```text
candidate_domain_last_gap
candidate_domain_recent_cnt_10min
candidate_domain_recent_cnt_1h
candidate_domain_recent_cnt_6h
candidate_domain_recent_cnt_24h
candidate_domain_recent_cnt_7d
candidate_domain_decay_cnt
candidate_domain_avg_gap
candidate_domain_min_gap
candidate_domain_behavior_days
candidate_domain_recent_ratio_1h_24h
candidate_domain_recent_ratio_24h_7d
```

特征定义示例：

```text
candidate_domain_last_gap =
  sample_timestamp - max(hist_timestamp where hist_domain == candidate_domain)

candidate_domain_recent_cnt_1h =
  count(hist_timestamp >= sample_timestamp - 1h and hist_domain == candidate_domain)

candidate_domain_recent_ratio_1h_24h =
  candidate_domain_recent_cnt_1h / (candidate_domain_recent_cnt_24h + 1)
```

时间衰减统计：

```text
candidate_domain_decay_cnt_tau =
  sum(exp(-gap_hours / tau))
```

建议同时尝试多个时间尺度：

```text
tau = 0.5h / 2h / 12h / 48h
```

深入说明：

该方案直接表达用户对候选 domain 的短期兴趣强度、近期兴趣变化和长期稳定性。历史 token embedding 更偏细粒度行为表达，domain 统计特征则提供聚合后的强监督信号，二者互补性较强。

`recent_ratio` 通常比单纯 count 更稳定，因为它表达的是短期兴趣相对历史兴趣是否增强，而不是用户整体活跃度。对于极活跃用户，count 类特征建议做 `log1p`、clip 或分桶，避免数值规模主导模型。

实现注意事项：

- 严格按 `sample_timestamp` 截断历史行为。
- `7d` 窗口在当前一周数据覆盖下更接近“全历史”，不要解释为稳定周周期。
- 缺失值要显式处理，例如无历史时 `last_gap` 填充特殊值并增加 `has_candidate_domain_hist`。
- count 类特征建议同时保留 `raw/log1p/bucket` 中的一种或两种，不建议全部堆叠。

### 2. 序列 attention 的时间衰减 bias 或 gate

这是对已有效的历史 token 级时间 embedding 的进一步增强，但比 target-aware 时间交互更轻。

核心思路：

- 不再把时间特征放进复杂 target-aware scoring 网络。
- 只在序列 pooling 或 attention 阶段加入轻量的 recency bias。
- 让近期行为天然更容易被关注，同时保留模型学习空间。

形式一：attention score 加可学习时间 bias。

```text
attention_score_k = attention_score_k + delta_time_bias[delta_time_bucket_k]
```

其中：

```text
delta_time_bucket_k = bucket(sample_timestamp - hist_timestamp_k)
delta_time_bias: [num_delta_buckets]
```

`delta_time_bias` 是一维可学习标量参数，不是高维 embedding 或复杂 MLP。

形式二：历史 token 加时间 gate。

```text
gate_k = sigmoid(MLP(delta_time_emb_k))
seq_token_k = seq_token_k * gate_k
```

更保守的写法：

```text
pooled_seq = sum(attn_k * gate_k * seq_token_k)
```

推荐优先实现形式：

```text
attention_score_k += delta_time_bias[delta_time_bucket_k]
```

推荐分桶：

```text
0-5min
5-30min
30min-2h
2-6h
6-24h
1-3d
3-7d
```

如果历史序列更长，可扩展为：

```text
0-1min
1-5min
5-15min
15-30min
30min-1h
1-3h
3-6h
6-12h
12-24h
1-2d
2-4d
4-7d
>7d
```

深入说明：

当前已验证的历史 token 时间 embedding 解决的是“每条历史行为带有时间信息”的问题，但模型未必能稳定学到“不同时间间隔下 attention 权重应如何变化”。attention time bias 将时间间隔直接作用在聚合权重上，比单纯 token 表达更接近序列建模目标。

该方案要保持轻量。原方案三效果较差，说明候选 item、历史 item、domain、delta time、same domain 等特征一起进入复杂 target-aware 交互时，可能引入训练噪声或过拟合。这里建议只使用 `delta_time_bucket -> scalar bias`，先验证时间先验是否带来稳定收益。

实现注意事项：

- 第一版只加一维 `delta_time_bias`，不要同时上复杂 MLP。
- bias 初始化建议为 0，避免训练初期破坏已有 attention 分布。
- 若线上有收益，再尝试 gate；若 bias 无收益，不建议继续扩大该方向复杂度。
- 需要分别观察长序列用户和短序列用户收益，attention 时间偏置通常对长序列更敏感。

### 3. 用户历史活跃时间分布匹配特征

这是更偏个性化时间模式的方案，用于有限、安全地利用当前样本时间。

核心思路：

- 不直接把 `sample_hour`、`sample_weekday` 作为全局强特征输入模型。
- 先统计用户历史在不同 hour、domain-hour 下的活跃分布。
- 再构造“当前样本时间是否符合用户历史习惯”的匹配特征。
- 当前时间只通过用户历史或 candidate domain 历史条件化后进入模型。

推荐特征：

```text
user_hist_hour_cnt_at_sample_hour
user_hist_hour_ratio_at_sample_hour
candidate_domain_hist_hour_cnt_at_sample_hour
candidate_domain_hist_hour_ratio_at_sample_hour
hour_match_score
domain_hour_match_score
```

用户 hour 匹配：

```text
hour_match_score =
  user_hist_hour_cnt[sample_hour] / sum(user_hist_hour_cnt)
```

候选 domain 条件下的 hour 匹配：

```text
domain_hour_match_score =
  user_domain_hour_cnt[candidate_domain][sample_hour]
  / sum(user_domain_hour_cnt[candidate_domain])
```

带平滑版本：

```text
hour_match_score =
  (user_hist_hour_cnt[sample_hour] + alpha * global_hour_prior[sample_hour])
  / (user_hist_total_cnt + alpha)
```

domain 条件化平滑：

```text
domain_hour_match_score =
  (user_domain_hour_cnt[candidate_domain][sample_hour]
   + alpha * domain_global_hour_prior[candidate_domain][sample_hour])
  / (user_domain_total_cnt[candidate_domain] + alpha)
```

深入说明：

裸 `sample_hour` 容易让模型学习全局流量分布、曝光策略或负采样分布，因此曾出现离线涨、线上跌。个性化活跃时间匹配特征的差异在于，它不直接告诉模型“现在是几点”，而是告诉模型“当前时间是否符合这个用户或这个用户在候选 domain 下的历史活跃习惯”。

例如同样是 `sample_hour = 22`：

```text
用户 A 历史上经常在 22 点访问候选 domain
用户 B 历史上几乎不在 22 点访问候选 domain
```

裸 hour 特征无法区分二者，`domain_hour_match_score` 则能表达用户-domain 粒度的时间偏好。

实现注意事项：

- 优先做 hour 分布，不建议先做完整 weekday-hour 交叉。
- 如果数据只有一周，weekday 特征容易不稳定；如需尝试，可先粗化为 `workday/weekend`。
- 短历史用户要使用平滑或 fallback，避免少量行为导致 ratio 极端。
- `global_hour_prior`、`domain_global_hour_prior` 只用于平滑，不建议作为裸特征直接输入模型。

## 推荐实验顺序

1. Domain 级历史时间统计特征。

   优先实现 `last_gap`、多窗口 `recent_cnt`、`recent_ratio`、`decay_cnt`。这是最有可能稳定提升线上 AUC 的方向。

2. attention time bias。

   在已有序列模块上加一维 `delta_time_bias`。第一版不要使用复杂 MLP，也不要加入 target-aware 交互。

3. 用户历史活跃时间分布匹配特征。

   优先实现 `hour_match_score` 和 `domain_hour_match_score`，并严格避免裸 `sample_hour` 作为强特征重新进入模型。

## 不建议优先尝试的方向

```text
sample_hour / sample_weekday 直接作为 dense feature
date_id / day_index embedding
节假日或活动日 embedding
复杂 target-aware time MLP
过细的 weekday-hour 交叉特征
候选 item 与 delta_time 的高阶显式交叉
```

不推荐原因：

- 当前数据窗口短，线上线下时间分布容易错位。
- 裸当前时间特征更容易学习曝光策略、流量变化、负采样分布，而不是用户兴趣。
- 原方案三效果较差，说明复杂 target-aware 时间交互当前收益风险比不高。

## 验证方案

使用严格时间切分验证，训练集与验证集按未来时间划分，避免随机切分放大时间特征收益。

对比实验建议：

```text
baseline：无新增时间特征
baseline + 已有效历史 token 时间 embedding
baseline + 历史 token 时间 embedding + Domain 级历史时间统计
baseline + 历史 token 时间 embedding + attention time bias
baseline + 历史 token 时间 embedding + 个性化活跃时间匹配
baseline + 三个新增方向组合
```

重点观察：

```text
线上 AUC / 离线 AUC 一致性
分 domain AUC
分小时 AUC
分新老用户 AUC
分历史序列长度 AUC
短期兴趣样本 AUC
候选 domain 有无历史行为样本 AUC
```

消融要求：

- 每个方向单独实验，避免一次性全加导致归因困难。
- 对 count 类特征比较 `raw`、`log1p`、bucket 三种形式时，保持其他配置不变。
- 对 attention time bias 做 bias 参数分布检查，确认是否学出合理的近期偏置。
- 对活跃时间匹配特征检查覆盖率和缺失率，尤其关注短历史用户。

## 预期结论

当前问题不是“时间特征无效”，而是“裸当前时间特征语义过强且不稳定”。已验证有效的历史 token 时间 embedding 说明，时间信息应该绑定到历史行为上，用于表达用户兴趣的近期性、行为节奏和 domain 内活跃模式。

后续最优先的方向是 Domain 级历史时间统计，它能直接补充候选 domain 的短期兴趣强度，与历史 token embedding 形成互补。若还需要继续挖掘序列侧收益，应采用轻量的 attention time bias 或 gate，而不是重新引入复杂 target-aware 时间交互。最后可以尝试个性化活跃时间匹配特征，在不暴露裸 `sample_hour` 强全局信号的前提下，利用用户自身的时间偏好。
