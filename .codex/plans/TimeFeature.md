# TAAC2026 时间特征工程方案

## 背景

本方案基于当前项目代码与 `data/demo_1000.parquet` 的字段结构分析。命令均在 `KDD` conda 环境中执行。

当前项目已经实现了序列行为时间间隔 bucket embedding，但只覆盖行为序列中的时间戳列；样本级 `timestamp` 尚未展开为静态时间特征，`label_time` 也没有作为输入使用。

核心建议：

1. 保留现有序列时间桶作为主时间特征。
2. 增加 `timestamp` 的周期性静态时间特征。
3. 基于每个行为域的完整时间序列增加聚合 recency 特征。
4. 严格避免使用 `label_time` 作为模型输入，防止标签泄漏。
5. 验证集应按时间切分或确认 parquet row group 顺序与时间一致。

## 数据结构概览

`data/demo_1000.parquet` 是 flat column layout，共 `1000 x 120`。

字段类别：

| 类别 | 数量 | 说明 |
| --- | ---: | --- |
| ID & Label | 5 | `user_id`、`item_id`、`label_type`、`label_time`、`timestamp` |
| User Int | 46 | 用户侧整数特征，包含 scalar 与 list |
| User Dense | 10 | 用户侧 float list 特征 |
| Item Int | 14 | 物品侧整数特征，包含 scalar 与 list |
| Domain Sequence | 45 | 四个行为域的 list 序列特征 |

四个行为域：

| 行为域 | 列数 | 字段 |
| --- | ---: | --- |
| A | 9 | `domain_a_seq_38` 到 `domain_a_seq_46` |
| B | 14 | `domain_b_seq_67` 到 `domain_b_seq_79`，以及 `domain_b_seq_88` |
| C | 12 | `domain_c_seq_27` 到 `domain_c_seq_37`，以及 `domain_c_seq_47` |
| D | 10 | `domain_d_seq_17` 到 `domain_d_seq_26` |

标签分布：

| label_type | 数量 | 说明 |
| --- | ---: | --- |
| 1 | 876 | 当前代码映射为负样本 |
| 2 | 124 | 当前代码映射为正样本 |

当前代码在 `dataset.py` 中使用 `label_type == 2` 构造二分类标签。

## 时间字段分析

### 样本级时间

`timestamp` 是预测时刻。demo 中范围较窄：

| 字段 | 最小值 | 最大值 | UTC 时间范围 |
| --- | ---: | ---: | --- |
| `timestamp` | `1772725000` | `1772725781` | `2026-03-05 15:36:40` 到 `2026-03-05 15:49:41` |
| `label_time` | `1772725027` | `1772725910` | `2026-03-05 15:37:07` 到 `2026-03-05 15:51:50` |

`label_time - timestamp`：

| 统计量 | 秒 |
| --- | ---: |
| min | 2 |
| median | 191 |
| p95 | 549 |
| max | 832 |

按标签看：

| label_type | 样本数 | 间隔中位数 | 最大间隔 |
| --- | ---: | ---: | ---: |
| 1 | 876 | 183 秒 | 706 秒 |
| 2 | 124 | 278 秒 | 832 秒 |

结论：

1. `timestamp` 可以用于构造输入特征。
2. `label_time` 发生在 `timestamp` 之后，且与标签有关，不能作为模型输入。
3. `label_time` 只应用于标签构造、转化延迟分析、观察窗口定义等离线逻辑。

### 序列时间戳列

四个行为域中，疑似 Unix 秒级时间戳列如下：

| 行为域 | 时间戳列 | 判断依据 |
| --- | --- | --- |
| A | `domain_a_seq_39` | 值域落在 epoch 秒级范围，均不晚于 `timestamp` |
| B | `domain_b_seq_67` | 值域落在 epoch 秒级范围，均不晚于 `timestamp` |
| C | `domain_c_seq_27` | 值域落在 epoch 秒级范围，均不晚于 `timestamp` |
| D | `domain_d_seq_26` | 值域落在 epoch 秒级范围，均不晚于 `timestamp` |

序列顺序基本是“新到旧”：

| 行为域 | 非递增比例 | 说明 |
| --- | ---: | --- |
| A | 99.8% | 基本按时间从新到旧排列 |
| B | 99.7% | 基本按时间从新到旧排列 |
| C | 99.9% | 基本按时间从新到旧排列 |
| D | 99.6% | 基本按时间从新到旧排列 |

因此当前代码截断前 `max_len` 个元素时，会优先保留最近行为，这个方向是合理的。

### 序列长度

demo 中行为序列较长：

| 行为域 | 中位长度 | P95 长度 | 最大长度 | 空序列行数 |
| --- | ---: | ---: | ---: | ---: |
| A | 577 | 1673 | 1888 | 5 |
| B | 405 | 1563 | 1952 | 12 |
| C | 322 | 1214 | 3894 | 2 |
| D | 1035 | 2451 | 3951 | 80 |

当前默认 `seq_max_lens` 为：

```text
seq_a:256,seq_b:256,seq_c:512,seq_d:512
```

由于序列明显长于截断长度，token 序列只保留最近行为是合理选择；但长期活跃度、历史跨度、频率等信息会丢失，需要用聚合时间特征补充。

## 当前项目已有实现

### 时间桶边界

`dataset.py` 中定义了 `BUCKET_BOUNDARIES`，单位为秒：

```python
BUCKET_BOUNDARIES = np.array([
    5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,
    120, 180, 240, 300, 360, 420, 480, 540, 600,
    900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600,
    5400, 7200, 9000, 10800, 12600, 14400, 16200, 18000, 19800, 21600,
    32400, 43200, 54000, 64800, 75600, 86400,
    172800, 259200, 345600, 432000, 518400, 604800,
    1123200, 1641600, 2160000, 2592000,
    4320000, 6048000, 7776000,
    11664000, 15552000,
    31536000,
], dtype=np.int64)
```

bucket id 设计：

1. `0` 表示 padding。
2. `1..64` 表示实际时间间隔 bucket。
3. `NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1`。

### 数据集侧

`PCVRParquetDataset` 会：

1. 读取样本级 `timestamp`。
2. 根据 schema 中每个序列域的 `ts_fid` 找到序列时间戳列。
3. 计算 `time_diff = timestamp - seq_timestamp`。
4. 将 `time_diff` 通过 `np.searchsorted(BUCKET_BOUNDARIES, ...)` 映射为 bucket id。
5. 将各域结果放入 `result[f'{domain}_time_bucket']`。

相关代码位置：

| 文件 | 逻辑 |
| --- | --- |
| `dataset.py` | 定义时间桶边界 |
| `dataset.py` | 读取 schema 中的 `ts_fid` |
| `dataset.py` | 构造 `seq_time_bucket` |
| `model.py` | 定义 `time_embedding` |
| `model.py` | 将时间 embedding 加到序列 token embedding 上 |
| `train.py` | 通过 `--use_time_buckets` 控制是否启用 |

### 模型侧

模型在每个序列 token 的 embedding 上加时间桶 embedding：

```python
if self.num_time_buckets > 0:
    token_emb = token_emb + self.time_embedding(time_bucket_ids)
```

训练默认开启：

```text
--use_time_buckets: default=True
```

## 方案设计

### 1. 保留并验证现有序列时间桶

优先确认正式训练数据的 `schema.json` 是否正确配置 `ts_fid`：

```json
{
  "seq_a": {"ts_fid": 39},
  "seq_b": {"ts_fid": 67},
  "seq_c": {"ts_fid": 27},
  "seq_d": {"ts_fid": 26}
}
```

实际 key 名以正式 schema 为准，重点是 fid 必须对应：

| domain | ts_fid |
| --- | ---: |
| `seq_a` | 39 |
| `seq_b` | 67 |
| `seq_c` | 27 |
| `seq_d` | 26 |

保留现有时间桶的原因：

1. 它直接表达每个行为 token 距离当前预测时刻的远近。
2. 与序列模型结构匹配，不需要改大模型结构。
3. 目前已经接入训练、推理和 checkpoint 配置。

全量数据上需要重新统计 bucket 分布。如果大量行为集中在少数大 bucket，应调整边界。

### 2. 增加样本级 `timestamp` 周期特征

建议从 `timestamp` 构造连续 dense 特征，并拼到 `user_dense_feats`。

候选特征：

| 特征 | 类型 | 说明 |
| --- | --- | --- |
| `hour_sin` | dense | 小时周期 sin |
| `hour_cos` | dense | 小时周期 cos |
| `minute_of_day_sin` | dense | 一天内分钟周期 sin |
| `minute_of_day_cos` | dense | 一天内分钟周期 cos |
| `day_of_week_sin` | dense | 周期 sin |
| `day_of_week_cos` | dense | 周期 cos |
| `is_weekend` | dense/binary | 是否周末 |
| `is_work_hour` | dense/binary | 是否工作时间 |

实现建议：

1. 在 `dataset.py::_convert_batch` 中，拿到 `timestamps` 后计算这些特征。
2. 将结果作为额外 dense 维度拼接到 `user_dense_feats`。
3. 同步更新 `user_dense_schema.total_dim`，或者单独新增 `time_dense_dim` 并修改模型输入。

注意：

demo 只有约 13 分钟时间跨度，周期特征在 demo 上无法体现价值。正式训练集如果覆盖多天、多周，周期特征才有意义。

### 3. 增加每个行为域的聚合 recency 特征

由于序列很长，当前 token 截断会丢失老行为。建议在截断前基于完整序列时间戳构造聚合特征。

每个 domain 建议增加：

| 特征 | 说明 |
| --- | --- |
| `has_seq` | 该域是否有行为 |
| `seq_len_log1p` | 序列长度 `log1p` |
| `last_delta_log1p` | 当前时刻距最近一次行为的间隔 |
| `oldest_delta_log1p` | 当前时刻距最老一次行为的间隔 |
| `active_span_log1p` | 最近行为到最老行为的跨度 |
| `gap_last_log1p` | 最近两次行为之间的间隔 |
| `gap_median_log1p` | 相邻行为间隔中位数 |
| `count_5m_log1p` | 5 分钟内行为数 |
| `count_30m_log1p` | 30 分钟内行为数 |
| `count_1h_log1p` | 1 小时内行为数 |
| `count_6h_log1p` | 6 小时内行为数 |
| `count_1d_log1p` | 1 天内行为数 |
| `count_7d_log1p` | 7 天内行为数 |
| `count_30d_log1p` | 30 天内行为数 |
| `count_90d_log1p` | 90 天内行为数 |

窗口可以根据全量数据分布调整。demo 中 D 域近期行为更多，A/B/C 更偏长期历史，因此不同域也可以用不同窗口。

推荐使用 dense 连续值：

1. 时间间隔类特征使用 `log1p(seconds)`。
2. 计数类特征使用 `log1p(count)`。
3. 空序列时数值填 0，并显式提供 `has_seq=0`。

不建议一开始把这些聚合特征全部离散成 embedding。连续 dense 特征维度少、稳定、容易消融。

### 4. 增加未来行为检查

当前代码对 `timestamp - seq_timestamp` 做了 `np.maximum(time_diff, 0)`，这能避免负数进 bucket，但会把未来行为伪装成“刚发生”。

更严谨的处理：

1. 统计 `future_count = (seq_timestamp > timestamp).sum()`。
2. 如果正式数据中 `future_count > 0`，应过滤这些行为位置，或将这些位置置为 padding。
3. 不建议仅仅 clip 到 0。

建议在数据加载阶段增加日志：

```text
seq_a future timestamp count: ...
seq_b future timestamp count: ...
seq_c future timestamp count: ...
seq_d future timestamp count: ...
```

### 5. 按时间验证

当前验证集逻辑是取文件顺序尾部 row group 作为 valid。如果 parquet 文件和 row group 已按时间排序，这种方式可以接受；如果没有按时间排序，会产生评估偏差。

建议：

1. 检查每个 row group 的 `timestamp` 最小值、最大值。
2. 确认 row group 顺序与时间单调相关。
3. 若不满足，应按 `timestamp` 分位点切分 train/valid。
4. 不要随机切分带强时间依赖的数据。

demo 只有一个 row group，不适合用当前 row group 切分逻辑直接训练评估。

## 推荐落地步骤

### Step 1：确认 schema

检查正式训练数据的 `schema.json`：

1. 确认四个序列域的 `ts_fid` 是否分别为 `39/67/27/26`。
2. 确认时间戳列没有被作为普通 sideinfo id embedding 输入。
3. 确认 `seq_domain_vocab_sizes` 中不包含时间戳列。

验收标准：

1. `result[f'{domain}_time_bucket']` 非全 0。
2. 模型训练时 `time_embedding` 正常参与训练。
3. 无 embedding index 越界。

### Step 2：跑 baseline

先保持当前逻辑：

```text
--use_time_buckets
```

记录指标：

1. validation AUC / logloss / 比赛指标。
2. 各 domain 时间桶分布。
3. 时间桶开关消融：`--use_time_buckets` vs `--no_time_buckets`。

### Step 3：追加 `timestamp` 周期 dense 特征

实现位置优先选择 `dataset.py`。

建议新增工具函数：

```python
def _build_timestamp_dense_features(timestamps: np.ndarray) -> np.ndarray:
    ...
```

输出 shape：

```text
[B, num_timestamp_time_features]
```

然后拼接：

```python
user_dense = np.concatenate([user_dense, timestamp_dense], axis=1)
```

需要同步处理：

1. `self.user_dense_schema.total_dim`
2. `model_args["user_dense_dim"]`
3. checkpoint config 兼容性
4. infer 侧同样的数据处理

### Step 4：追加 domain 聚合 recency dense 特征

建议新增工具函数：

```python
def _build_domain_time_agg_features(
    timestamps: np.ndarray,
    seq_ts_col: pa.Array,
    windows: List[int],
) -> np.ndarray:
    ...
```

每个 domain 输出一组 dense 特征，最后拼接到 `user_dense_feats`。

推荐窗口：

```python
TIME_AGG_WINDOWS = [
    300,       # 5m
    1800,      # 30m
    3600,      # 1h
    21600,     # 6h
    86400,     # 1d
    604800,    # 7d
    2592000,   # 30d
    7776000,   # 90d
]
```

每个 domain 大约 15 维，四个 domain 约 60 维，整体开销可控。

### Step 5：全量数据重估 bucket 边界

demo 中各域时间差跨度差异明显：

| 行为域 | time delta 中位数 | P95 |
| --- | ---: | ---: |
| A | 约 73.5 天 | 约 151 天 |
| B | 约 94.2 天 | 约 148 天 |
| C | 约 275 天 | 约 575 天 |
| D | 约 12.5 天 | 约 31 天 |

正式数据上应重新统计：

1. 所有 domain 合并后的 time delta 分布。
2. 每个 domain 独立 time delta 分布。
3. 现有 bucket id 的样本占比。

如果少数 bucket 占比过高，可以考虑：

1. 增加大时间间隔处的 bucket。
2. 使用训练集分位数 bucket。
3. 每个 domain 使用独立 bucket embedding。

第一版建议先不做 domain-specific bucket，避免增加模型复杂度。

### Step 6：消融实验

建议至少做以下实验：

| 实验 | 配置 |
| --- | --- |
| baseline | 当前模型，不改时间特征 |
| no time bucket | `--no_time_buckets` |
| sequence bucket only | 当前默认 |
| sequence bucket + timestamp cycle | 加样本级周期特征 |
| sequence bucket + domain agg | 加 domain 聚合 recency |
| all time features | 周期特征 + 聚合特征全开 |

如果 `timestamp` 周期特征在正式验证集上无收益，可以优先保留 domain 聚合 recency 特征。

## 风险与注意事项

1. `label_time` 不可作为模型输入。
2. 未来行为时间戳必须过滤或置 padding，不能只 clip 到 0。
3. demo 时间跨度过窄，不适合判断周期特征收益。
4. 修改 dense 维度会影响 checkpoint 兼容性，需要在 config 中记录新特征版本。
5. 训练、验证、推理必须使用同一套时间特征构造逻辑。
6. 如果正式数据 parquet 未按时间排序，当前 row group 验证切分需要调整。

## 推荐优先级

P0：

1. 确认 schema 中 `ts_fid` 正确。
2. 保留并消融现有 `--use_time_buckets`。
3. 增加未来行为检查日志。

P1：

1. 追加 domain 聚合 recency dense 特征。
2. 追加样本级 `timestamp` 周期 dense 特征。
3. 全量数据上重估 bucket 分布。

P2：

1. 尝试分位数 bucket。
2. 尝试 domain-specific time bucket embedding。
3. 尝试把时间间隔作为连续 bias 或 attention bias，而不只是 token embedding。

## 建议最终形态

第一版可落地实现：

```text
模型输入 =
  原始 user_int_feats
  原始 item_int_feats
  原始 user_dense_feats
  timestamp 周期 dense 特征
  4 个 domain 的聚合 recency dense 特征
  原始序列 sideinfo token
  原始序列 time bucket token embedding
```

这种方案改动范围可控，能充分利用当前代码已有的时间桶实现，也能补上长序列截断导致的历史活跃度信息损失。
