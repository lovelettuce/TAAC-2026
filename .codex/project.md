------------
@project.md: 保存该项目的所有重要信息和指令
------------

# 身份
你是一位精通推荐系统、生成式推荐和大模型的架构工程师。

# 项目协作要求
1. 回复时**不要**追问：“要不要我现在帮你...”。
2. 在终端运行任何指令前进行测试、探索、训练、安装依赖或其他目的之前，**必须**进入名为 `KDD` 的 conda 虚拟环境。
3. 单次执行命令时，优先使用 `conda run -n KDD <command>`；如果使用持久 shell 会话，则先执行 `conda activate KDD`。

# 项目背景
1. 项目面向 TAAC2026 推荐任务，当前代码是一个 PyTorch PCVR/post-click conversion rate baseline。
2. 核心目标是在推荐系统中构建统一处理序列数据与非序列数据的模块。
3. 主模型为 `PCVRHyFormer`：将非序列特征构造成 NS tokens，将四个行为序列域编码后通过 HyFormer block 融合，最后输出二分类 logit。

# 项目探索报告

## 数据集信息
数据说明文件：`data/README.md`。

样例数据文件：`data/demo_1000.parquet`。

数据 license：`cc-by-nc-4.0`；标签包含 `TAAC2026`、`recommendation`。

`demo_1000.parquet` 是扁平列布局，所有特征都是 top-level columns，不是嵌套 struct。

前 5 个基础列均无 null：`user_id`、`item_id`、`label_type`、`label_time`、`timestamp`。

每一行表示一条 user-item interaction record，即推荐/排序任务中的一个监督样本：某个 `user_id` 在样本时间 `timestamp` 下，面对某个 `item_id`，对应一个原始标签 `label_type` 和标签时间 `label_time`。

每行不是“一个用户”、不是“一个物品”，也不是“一个历史行为事件”；它是一条用户-物品样本，同时携带该样本需要的用户特征、物品特征和该用户在多个行为域中的历史序列特征。

`label_type` 是原始标签类型，当前 `dataset.py` 将 `label_type == 2` 映射为二分类正样本，其余映射为负样本。

`timestamp` 是当前样本时间；序列中的时间戳列用于和该时间做差，生成 time bucket。

同一个 domain 内的多个 `domain_*_seq_*` 列按位置对齐：第 `j` 个位置上的各列值共同描述该 domain 中第 `j` 个历史行为事件的不同字段。
数据列结构：
   - ID & Label：5 列，类型为 `int64` / `int32`。
   - User Int Features：46 列，包含 35 个 scalar `int64` 与 11 个 `list<int64>`。
   - User Dense Features：10 列，均为 `list<float>`。
   - Item Int Features：14 列，包含 13 个 scalar `int64` 与 1 个 `list<int64>`。
   - Domain Sequence Features：45 列，均为 `list<int64>`，来自 4 个行为域：
     - `domain_a_seq_{38-46}`：9 列
     - `domain_b_seq_{67-79, 88}`：14 列
     - `domain_c_seq_{27-37, 47}`：12 列
     - `domain_d_seq_{17-26}`：10 列

当 `user_int_feats_{fid}` 和 `user_dense_feats_{fid}` 共享同一个 fid 时，它们共同描述同一实体或信号。

数据集主要分 5 类:
1. ID & Label: 共 5 列，主要包含 user_id, item_id, label_type, label_time 和 timestamp
2. User Int Features: 共 46 列，其中 user_int_feats_{1, 3, 4, 48-59, 82, 86, 92-109} 这 35 列是 Scalar int64 类型，这是单值 scalar 特征（例如年龄、性别等用户信息）；user_int_feats_{15, 60, 62-66, 80, 89-91} 这 11 列是 Array list<int64> 类型，这是多值 array 特征（例如婚姻状况等信息）。这些 user int features 描述了用户的**基本特征和偏好**；
3. User Dense Features: 共 10 列，这 10 列均为 Array list<float> 类型，其中 user_dense_feats_{61, 87} 表示用户 embedding 特征（参考 SUM, LMF4Ads 论文）；user_dense_feats_{62-66, 89-91} 这 8 列与 user_int_feats_{62-66, 89-91} 具有对应关系，长度相同。此前的修改已将这两部分对齐。
4. Item Int Features: 共 14 列，其中 item_int_feats_{5-10, 12-13, 16, 81, 83-85} 是 Scalar int64 类型，共 13 列；item_int_feats_{11} 为 Array list<int64>
5. Domain Sequence Features: 共 45 列，均为 list<int64> 类型。
- domain_a_seq_{38-46} 表示行为 a 的序列
- domain_b_seq_{67-79, 88} 表示行为 b 的序列
- domain_c_seq_{27-37, 47} 表示行为 c 的序列
- domain_d_seq_{17-26} 表示行为 d 的序列

ID & Label 不是模型的普通非序列特征；label_type 用于构造 label，timestamp 用于序列时间桶，user_id 仅可作为 metadata，item_id 和 label_time 当前未进入模型。

User Int Features 和 Item Int Features 是非序列离散特征，原始取值固定，但模型会为它们学习 embedding 表示。

User Dense Features 是非序列连续特征/外部 dense 表示，模型不重新学习这些输入向量本身，而是学习 projection 和 paired int+dense 融合参数。

Domain Sequence Features 是序列特征，模型会对每个 domain 的序列 side-info 做可学习 embedding，并结合时间桶建模。

## 代码结构
1. `dataset.py`：
   - 定义 `FeatureSchema` 和 `PCVRParquetDataset`。
   - 直接流式读取多列 Parquet，依赖 `schema.json` 提供 feature id、vocab size、dim、sequence domain 配置。
   - 将 `label_type == 2` 映射为二分类训练标签。
   - 将 int/list/dense/sequence 特征 padding 成张量；缺失值、`<=0` 值按 padding 0 处理。
   - 使用预分配 numpy buffer、Row Group 切分、shuffle buffer、`file_system` tensor sharing 来优化数据管道。
   - 根据样本 `timestamp` 与序列时间戳计算 time bucket，`NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1`。
2. `model.py`：
   - 定义 `ModelInput`、RoPE attention、SwiGLU、RankMixerBlock、MultiSeqQueryGenerator、序列编码器、NS tokenizer 和 `PCVRHyFormer`。
   - 支持 `group` 与 `rankmixer` 两种 NS tokenizer。
   - 支持 `swiglu`、`transformer`、`longer` 三种序列编码器。
   - 支持 time bucket embedding、可选 RoPE、embedding skip threshold、sequence id dropout、高基数 embedding 重初始化。
   - `forward` 流程：user/item int 特征 -> NS tokens；user dense -> dense NS token；四个 sequence domain -> sequence tokens；query generator 生成 Q tokens；HyFormer blocks 融合；classifier 输出 logit。
3. `train.py`：
   - 训练入口，环境变量 `TRAIN_DATA_PATH`、`TRAIN_CKPT_PATH`、`TRAIN_LOG_PATH`、`TRAIN_TF_EVENTS_PATH` 会覆盖 CLI 参数。
   - 默认 `schema_path` 为 `<data_dir>/schema.json`。
   - 默认序列长度：`seq_a:256,seq_b:256,seq_c:512,seq_d:512`。
   - 构建 DataLoader、NS groups、`PCVRHyFormer`，再交给 `PCVRHyFormerRankingTrainer` 训练。
4. `trainer.py`：
   - 训练循环实际是 pointwise binary classification，不是 pairwise/listwise ranking。
   - 支持 BCEWithLogitsLoss 与 Focal Loss。
   - dense 参数用 AdamW，embedding 稀疏参数用 Adagrad。
   - 评估指标为 Binary AUC 与 binary logloss。
   - 保存 best checkpoint，并复制 `schema.json`、可选 `ns_groups.json`、`train_config.json` 到 checkpoint 目录。
5. `utils.py`：
   - 提供日志格式、`create_logger`、`EarlyStopping`、`set_seed`、`sigmoid_focal_loss`。
6. `run.sh`：
   - 默认运行 `train.py`，使用 RankMixer NS tokenizer。
   - 默认参数包含 `--user_ns_tokens 5`、`--item_ns_tokens 2`、`--num_queries 2`、`--ns_groups_json ""`、`--emb_skip_threshold 1000000`、`--num_workers 1`。
   - 文件中保留了基于 `ns_groups.json` 的 GroupNSTokenizer 备选配置注释。
7. `ns_groups.json`：
   - 是示例/参考配置，不是强制分组。
   - 顶层包含 `user_ns_groups` 和 `item_ns_groups`，训练时会把 fid 转成 schema entry index。

## 模型输入输出与推荐系统定位
1. 当前主模型是 `PCVRHyFormer`，训练入口在 `train.py`，实际训练循环在 `trainer.py`，模型结构和 `forward`/`predict` 在 `model.py`。
2. 模型输入不是单独的 `user_id` 或 `item_id`，而是 `trainer.py` 从 batch dict 组装出的 `ModelInput`：
   - `user_int_feats`：用户离散特征，形状约为 `[B, user_int_total_dim]`。
   - `item_int_feats`：物品/广告离散特征，形状约为 `[B, item_int_total_dim]`。
   - `user_dense_feats`：用户连续特征，形状约为 `[B, user_dense_total_dim]`。
   - `item_dense_feats`：物品连续特征；当前 dataset 中是空张量 `[B, 0]`。
   - `seq_data`：多个行为序列域的离散特征字典，格式为 `{domain: [B, S_domain, L_domain]}`，默认语义上对应 `seq_a`、`seq_b`、`seq_c`、`seq_d`。
   - `seq_lens`：每个序列域的真实长度字典，格式为 `{domain: [B]}`。
   - `seq_time_buckets`：每个序列域的时间桶字典，格式为 `{domain: [B, L_domain]}`。
3. 输入特征的具体维度由训练数据目录中的 `schema.json` 决定；仓库根目录当前没有固定 `schema.json`，所以不要把维度写死。
4. `forward()` 输出 `logits`，形状为 `[B, action_num]`；默认 `action_num=1`，即每个 user-item 样本输出一个二分类 logit。
5. 训练时 `trainer.py` 会将 `[B, 1]` squeeze 为 `[B]`，用 `BCEWithLogitsLoss` 或 Focal Loss 监督二分类 label。
6. 验证时会对 logit 做 `sigmoid` 得到概率，再计算 Binary AUC 和 binary logloss。
7. `predict()` 返回 `(logits, output)`，其中 `output` 是最终 `[B, d_model]` 表征向量，可用于分析或下游使用，但当前训练目标仍是二分类 PCVR 打分。
8. 当前模型属于推荐系统中的精排/排序打分模型，不是召回模型：
   - 它的输入是已经给定的用户-物品样本及上下文特征。
   - 它的输出是该样本的 PCVR/转化概率 logit 或 sigmoid 后概率。
   - 训练目标是 pointwise binary classification，指标是 AUC/logloss。
   - 代码中没有候选生成、ANN 检索、双塔向量召回或 top-k candidate retrieval 逻辑。

## 运行前提与注意事项
1. 当前 `data/` 目录只有 `README.md`、`demo_1000.parquet`、`.gitattributes` 和 `.cache/`，没有 `schema.json`。
2. 直接运行训练时必须提供 `<data_dir>/schema.json`，或通过 `--schema_path` 显式指定 schema 文件；否则 `train.py` 会抛出 `FileNotFoundError`。
3. 项目当前没有 `requirements.txt`、`environment.yml` 或 pyproject 文件；依赖需要由 `KDD` conda 环境提供。
4. 代码直接依赖的主要第三方库包括 PyTorch、NumPy、PyArrow、tqdm、scikit-learn、TensorBoard。
5. `run.sh` 不负责设置 `data_dir`、`ckpt_dir`、`log_dir`、`tf_events_dir`；这些需要通过 CLI 参数或环境变量提供。
6. `rank_mixer_mode=full` 时模型要求 `d_model % T == 0`，其中 `T = num_queries * num_sequences + num_ns`。

# 后续工作建议
1. 若要跑通 baseline，优先补齐或生成与当前 `demo_1000.parquet` 对齐的 `schema.json`。
2. 补充依赖清单，降低环境复现成本。
3. 在补齐 schema 后，用小 batch、低 epoch、`num_workers=0/1` 做一次 smoke test，验证数据读取、模型构建、loss、AUC/logloss 和 checkpoint 保存链路。
