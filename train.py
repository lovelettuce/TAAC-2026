"""PCVRHyFormer training entry point (self-contained baseline).

Usage:
    python train.py [--num_epochs 10] [--batch_size 256] ...

Environment variables (take precedence over CLI flags):
    TRAIN_DATA_PATH  Training data directory (*.parquet + schema.json)
    TRAIN_CKPT_PATH  Checkpoint output directory
    TRAIN_LOG_PATH   Log directory
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from utils import set_seed, EarlyStopping, create_logger
from dataset import (
    FeatureSchema,
    PAIRED_USER_FIDS,
    build_paired_user_feature_specs,
    build_user_dense_keep_indices,
    get_pcvr_data,
    NUM_TIME_BUCKETS,
    NUM_HIST_HOUR_BUCKETS,
    NUM_HIST_WEEKDAY_BUCKETS,
    NUM_EXPOSURE_HOUR_BUCKETS,
    DEFAULT_RECENT_BEHAVIOR_ITEM_FIDS_SPEC,
    parse_domain_fid_map,
)
from model import PCVRHyFormer
from trainer import PCVRHyFormerRankingTrainer


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs of the form ``[(vocab_size, offset, length), ...]``
    ordered by the positions recorded in ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")

    # Paths (environment variables take precedence).
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Training data directory (env: TRAIN_DATA_PATH)')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path (defaults to <data_dir>/schema.json)')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Checkpoint output directory (env: TRAIN_CKPT_PATH)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (env: TRAIN_LOG_PATH)')

    # Training hyperparameters.
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for both training and validation')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for dense parameters (AdamW)')
    parser.add_argument('--num_epochs', type=int, default=999,
                        help='Maximum number of training epochs '
                             '(typically terminated earlier by early stopping)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early-stopping patience '
                             '(number of validations without improvement)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, e.g. cuda or cpu')

    # Data pipeline.
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of DataLoader workers')
    parser.add_argument('--valid_num_workers', type=int, default=None,
                        help='Validation DataLoader workers '
                             '(default: min(4, --num_workers))')
    parser.add_argument('--prefetch_factor', type=int, default=2,
                        help='DataLoader prefetch factor when workers > 0')
    parser.add_argument('--buffer_batches', type=int, default=20,
                        help='Shuffle buffer size, in units of batches. '
                             'Lower values reduce memory usage.')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Fraction of training Row Groups to use (takes the first N%%)')
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Fraction of all Row Groups used for validation (takes the tail)')
    parser.add_argument('--eval_every_n_steps', type=int, default=0,
                        help='Run validation every N steps '
                             '(0 = only at the end of each epoch)')
    parser.add_argument('--seq_max_lens', type=str,
                        default='seq_a:256,seq_b:256,seq_c:512,seq_d:512',
                        help='Per-domain sequence truncation, format: seq_d:256,seq_c:128')
    parser.add_argument('--recent_behavior_k', type=int, default=5,
                        help='Number of most recent cross-domain historical '
                             'behaviors added to the user dense token. '
                             'Use <=0 to disable.')
    parser.add_argument('--recent_behavior_item_fids', type=str,
                        default=DEFAULT_RECENT_BEHAVIOR_ITEM_FIDS_SPEC,
                        help='Per-domain object/item fid map for recent behavior '
                             'features, format: seq_a:38,seq_b:69,...')
    parser.add_argument('--recent_behavior_item_hash_size', type=int, default=1000000,
                        help='Hash bucket size for recent behavior object/item ids. '
                             'Use <=0 to disable item-id embedding while keeping '
                             'domain/time embeddings.')
    parser.add_argument('--recent_behavior_dropout', type=float, default=0.2,
                        help='Dropout applied to the pooled recent behavior token '
                             'before adding it to the user dense token.')
    parser.add_argument('--recent_behavior_gate_init', type=float, default=-2.0,
                        help='Initial logit of the learnable recent behavior gate. '
                             'The residual scale is sigmoid(value); -2.0 is about 0.12.')
    parser.add_argument('--neg_keep_prob', type=float, default=None,
                        help='Probability of keeping each raw negative training example. '
                             'Positive examples and validation data are always kept. '
                             'If omitted, dataset.py reads NEG_KEEP_PROB or defaults to 0.5.')
    parser.add_argument('--log_every_n_steps', type=int, default=20,
                        help='Log/progress refresh interval. Larger values reduce '
                             'GPU synchronization overhead from loss.item().')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0,
                        help='Max gradient norm. Use <=0 to disable clipping.')
    parser.add_argument('--grad_clip_every_n_steps', type=int, default=1,
                        help='Apply gradient clipping every N steps when enabled.')
    parser.add_argument('--empty_cache_after_eval', action='store_true', default=False,
                        help='Call torch.cuda.empty_cache() after validation. '
                             'Disabled by default because it slows repeated eval/train transitions.')
    parser.add_argument('--amp', dest='amp', action='store_true', default=False,
                        help='Enable CUDA automatic mixed precision. Disabled by '
                             'default because fp16 can produce non-finite loss '
                             'for large recommender models.')
    parser.add_argument('--no_amp', dest='amp', action='store_false',
                        help='Disable CUDA automatic mixed precision')
    parser.add_argument('--amp_dtype', type=str, default='fp16', choices=['fp16', 'bf16'],
                        help='AMP autocast dtype')
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help='Enable deterministic CUDA/cuDNN behavior. This can reduce throughput.')
    parser.add_argument('--matmul_precision', type=str, default='high',
                        choices=['highest', 'high', 'medium'],
                        help='Float32 matmul precision; high/medium can enable faster TF32 paths.')

    # Model hyperparameters.
    parser.add_argument('--d_model', type=int, default=64,
                        help='Backbone hidden dimension (output size of each block)')
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Per-Embedding-table dimension (before projection)')
    parser.add_argument('--num_queries', type=int, default=1,
                        help='Number of Query tokens generated independently per sequence domain')
    parser.add_argument('--num_hyformer_blocks', type=int, default=2,
                        help='Number of stacked MultiSeqHyFormerBlock layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must satisfy d_model %% num_heads == 0)')
    parser.add_argument('--seq_encoder_type', type=str, default='transformer',
                        choices=['swiglu', 'transformer', 'longer'],
                        help='Sequence encoder variant: '
                             'swiglu = SwiGLU without attention, '
                             'transformer = standard self-attention, '
                             'longer = Top-K compressed encoder '
                             '(only this variant consumes --seq_top_k / --seq_causal)')
    parser.add_argument('--hidden_mult', type=int, default=4,
                        help='FFN inner-dim multiplier relative to d_model')
    parser.add_argument('--dropout_rate', type=float, default=0.01,
                        help='Dropout rate for the backbone '
                             '(seq id-embedding dropout is twice this value)')
    parser.add_argument('--seq_top_k', type=int, default=50,
                        help='Number of most-recent tokens kept by LongerEncoder '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--seq_causal', action='store_true', default=False,
                        help='Whether the LongerEncoder self-attention uses a causal mask '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--action_num', type=int, default=1,
                        help='Classifier output dimension '
                             '(1 = single binary-classification logit; >1 = multi-label)')
    parser.add_argument('--use_time_buckets', action='store_true', default=True,
                        help='Enable the time-bucket embedding (default on). '
                             'The actual bucket count is uniquely determined by '
                             'dataset.BUCKET_BOUNDARIES; this flag is a pure on/off switch.')
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false',
                        help='Disable the time-bucket embedding')
    parser.add_argument('--use_seq_hist_time', action='store_true', default=True,
                        help='Enable historical hour/weekday embeddings on sequence tokens')
    parser.add_argument('--no_seq_hist_time', dest='use_seq_hist_time', action='store_false',
                        help='Disable historical hour/weekday embeddings on sequence tokens')
    parser.add_argument('--use_seq_exposure_hour', action='store_true', default=True,
                        help='Enable exposure timestamp hour-in-day embeddings on sequence tokens')
    parser.add_argument('--no_seq_exposure_hour', dest='use_seq_exposure_hour', action='store_false',
                        help='Disable exposure timestamp hour-in-day embeddings on sequence tokens')
    parser.add_argument('--rank_mixer_mode', type=str, default='full',
                        choices=['full', 'ffn_only', 'none'],
                        help='RankMixerBlock mode: '
                             'full = token mixing + per-token FFN (requires d_model divisible by T), '
                             'ffn_only = per-token FFN only, '
                             'none = identity passthrough')
    parser.add_argument('--use_rope', action='store_true', default=False,
                        help='Enable RoPE positional encoding in sequence attention')
    parser.add_argument('--rope_base', type=float, default=10000.0,
                        help='RoPE base frequency (default 10000)')

    # Loss function.
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'focal'],
                        help='Loss type: bce = BCEWithLogits, focal = Focal Loss')
    parser.add_argument('--focal_alpha', type=float, default=0.1,
                        help='Focal Loss positive-class weight alpha '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss focusing parameter gamma '
                             '(effective only when --loss_type=focal)')

    # Sparse optimizer.
    parser.add_argument('--sparse_lr', type=float, default=0.05,
                        help='Learning rate for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0,
                        help='Weight decay for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--reinit_sparse_after_epoch', type=int, default=1,
                        help='Starting from the N-th epoch, at the end of every epoch '
                             're-initialize Embeddings with vocab_size > '
                             '--reinit_cardinality_threshold and rebuild the Adagrad '
                             'optimizer state (cold-restart trick for high-cardinality '
                             'features to reduce overfitting)')
    parser.add_argument('--reinit_cardinality_threshold', type=int, default=0,
                        help='Cardinality threshold used by the re-init strategy: '
                             'Embeddings whose vocab_size exceeds this value are reset '
                             'at each epoch end (0 = never reset any Embedding)')

    # Embedding construction control.
    parser.add_argument('--emb_skip_threshold', type=int, default=0,
                        help='At model construction time, features whose vocab_size '
                             'exceeds this value get no Embedding and are represented '
                             'by a zero vector at forward time (0 = no skipping; '
                             'all features get an Embedding). Useful for saving GPU '
                             'memory on ultra-high-cardinality features.')
    parser.add_argument('--seq_id_threshold', type=int, default=10000,
                        help='Within the sequence tokenizer, features with vocab_size '
                             'exceeding this value are treated as id features and receive '
                             'extra dropout(rate*2) during training to reduce overfitting. '
                             'Features at or below this threshold are treated as side-info '
                             'and receive no extra dropout.')

    _default_ns_groups = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=_default_ns_groups,
                        help='Path to the NS-groups JSON file. If it does not exist, '
                             'each feature is placed in its own singleton group.')

    # NS tokenizer variant.
    parser.add_argument('--ns_tokenizer_type', type=str, default='rankmixer',
                        choices=['group', 'rankmixer'],
                        help='NS tokenizer variant: '
                             'group = project each group to one token, '
                             'rankmixer = concatenate all embeddings then split into '
                             'equal-size chunks (token count is tunable)')
    parser.add_argument('--user_ns_tokens', type=int, default=0,
                        help='Number of user NS tokens in rankmixer mode '
                             '(0 = automatically use the number of user groups)')
    parser.add_argument('--item_ns_tokens', type=int, default=0,
                        help='Number of item NS tokens in rankmixer mode '
                             '(0 = automatically use the number of item groups)')

    args = parser.parse_args()

    # Environment variables take precedence.
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')
    return args


def main() -> None:
    args = parse_args()

    # Create output directories.
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)

    # Initialize logger and RNG.
    set_seed(args.seed, deterministic=args.deterministic)
    if str(args.device).startswith('cuda'):
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision(args.matmul_precision)
        torch.backends.cuda.matmul.allow_tf32 = args.matmul_precision != 'highest'
        torch.backends.cudnn.allow_tf32 = args.matmul_precision != 'highest'
    create_logger(os.path.join(args.log_dir, 'train.log'))
    logging.info(f"Args: {vars(args)}")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir)

    # ---- Data loading ----
    if args.schema_path:
        schema_path = args.schema_path
    else:
        schema_path = os.path.join(args.data_dir, 'schema.json')

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema file not found at {schema_path}")

    # Parse per-domain sequence-length overrides.
    seq_max_lens = {}
    if args.seq_max_lens:
        for pair in args.seq_max_lens.split(','):
            k, v = pair.split(':')
            seq_max_lens[k.strip()] = int(v.strip())
        logging.info(f"Seq max_lens override: {seq_max_lens}")

    recent_behavior_k = max(0, int(args.recent_behavior_k))
    recent_behavior_item_fids: Dict[str, int] = parse_domain_fid_map(
        args.recent_behavior_item_fids)
    logging.info(
        f"Recent behavior summary: k={recent_behavior_k}, "
        f"item_fids={recent_behavior_item_fids}, "
        f"item_hash_size={args.recent_behavior_item_hash_size}, "
        f"dropout={args.recent_behavior_dropout}, "
        f"gate_init={args.recent_behavior_gate_init}")

    logging.info("Using Parquet data format (IterableDataset)")
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        valid_num_workers=args.valid_num_workers,
        buffer_batches=args.buffer_batches,
        prefetch_factor=args.prefetch_factor,
        seed=args.seed,
        seq_max_lens=seq_max_lens,
        neg_keep_prob=args.neg_keep_prob,
        recent_behavior_k=recent_behavior_k,
        recent_behavior_item_fids=recent_behavior_item_fids,
    )
    effective_neg_keep_prob = float(pcvr_dataset.neg_keep_prob)
    train_config = vars(args).copy()
    train_config['neg_keep_prob'] = effective_neg_keep_prob
    train_config['recent_behavior_k'] = recent_behavior_k
    train_config['recent_behavior_num_time_buckets'] = (
        NUM_TIME_BUCKETS if recent_behavior_k > 0 else 0)
    train_config['recent_behavior_item_hash_size'] = (
        max(0, int(args.recent_behavior_item_hash_size))
        if recent_behavior_k > 0 else 0)
    train_config['recent_behavior_dropout'] = (
        float(args.recent_behavior_dropout) if recent_behavior_k > 0 else 0.0)
    train_config['recent_behavior_gate_init'] = (
        float(args.recent_behavior_gate_init) if recent_behavior_k > 0 else None)
    train_config['num_exposure_hour_buckets'] = (
        NUM_EXPOSURE_HOUR_BUCKETS if args.use_seq_exposure_hour else 0)

    # ---- NS groups ----
    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        logging.info(f"Loading NS groups from {args.ns_groups_json}")
        with open(args.ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['item_ns_groups'].values()]
        logging.info(f"User NS groups ({len(user_ns_groups)}): {list(ns_groups_cfg['user_ns_groups'].keys())}")
        logging.info(f"Item NS groups ({len(item_ns_groups)}): {list(ns_groups_cfg['item_ns_groups'].keys())}")
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    # ---- Build model ----
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)
    paired_user_feature_specs = build_paired_user_feature_specs(
        pcvr_dataset.user_int_schema,
        pcvr_dataset.user_dense_schema,
    )
    user_dense_keep_indices = build_user_dense_keep_indices(
        pcvr_dataset.user_dense_schema,
    )
    logging.info(f"Paired user fids: {list(PAIRED_USER_FIDS)}")
    logging.info(f"Paired user feature specs: {paired_user_feature_specs}")
    logging.info(
        f"User dense FFN keeps {len(user_dense_keep_indices)} / "
        f"{pcvr_dataset.user_dense_schema.total_dim} dims")

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "paired_user_feature_specs": paired_user_feature_specs,
        "user_dense_keep_indices": user_dense_keep_indices,
        "d_model": args.d_model,
        "emb_dim": args.emb_dim,
        "num_queries": args.num_queries,
        "num_hyformer_blocks": args.num_hyformer_blocks,
        "num_heads": args.num_heads,
        "seq_encoder_type": args.seq_encoder_type,
        "hidden_mult": args.hidden_mult,
        "dropout_rate": args.dropout_rate,
        "seq_top_k": args.seq_top_k,
        "seq_causal": args.seq_causal,
        "action_num": args.action_num,
        "num_time_buckets": NUM_TIME_BUCKETS if args.use_time_buckets else 0,
        "num_hist_hour_buckets": (
            NUM_HIST_HOUR_BUCKETS if args.use_seq_hist_time else 0),
        "num_hist_weekday_buckets": (
            NUM_HIST_WEEKDAY_BUCKETS if args.use_seq_hist_time else 0),
        "num_exposure_hour_buckets": train_config['num_exposure_hour_buckets'],
        "rank_mixer_mode": args.rank_mixer_mode,
        "use_rope": args.use_rope,
        "rope_base": args.rope_base,
        "emb_skip_threshold": args.emb_skip_threshold,
        "seq_id_threshold": args.seq_id_threshold,
        "recent_behavior_num_time_buckets": train_config['recent_behavior_num_time_buckets'],
        "recent_behavior_item_hash_size": train_config['recent_behavior_item_hash_size'],
        "recent_behavior_dropout": train_config['recent_behavior_dropout'],
        "recent_behavior_gate_init": train_config['recent_behavior_gate_init'],
        "ns_tokenizer_type": args.ns_tokenizer_type,
        "user_ns_tokens": args.user_ns_tokens,
        "item_ns_tokens": args.item_ns_tokens,
    }

    model = PCVRHyFormer(**model_args).to(args.device)

    # Log model sizing info.
    num_sequences = len(pcvr_dataset.seq_domains)
    num_ns = model.num_ns
    T = args.num_queries * num_sequences + num_ns
    logging.info(f"PCVRHyFormer model created: num_ns={num_ns}, T={T}, d_model={args.d_model}, rank_mixer_mode={args.rank_mixer_mode}")
    logging.info(f"User NS groups: {user_ns_groups}")
    logging.info(f"Item NS groups: {item_ns_groups}")
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    # ---- Training ----
    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
        patience=args.patience,
        label='model',
    )

    ckpt_params = {
        "layer": args.num_hyformer_blocks,
        "head": args.num_heads,
        "hidden": args.d_model,
    }

    trainer = PCVRHyFormerRankingTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=early_stopping,
        loss_type=args.loss_type,
        neg_keep_prob=effective_neg_keep_prob,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        sparse_lr=args.sparse_lr,
        sparse_weight_decay=args.sparse_weight_decay,
        reinit_sparse_after_epoch=args.reinit_sparse_after_epoch,
        reinit_cardinality_threshold=args.reinit_cardinality_threshold,
        ckpt_params=ckpt_params,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        eval_every_n_steps=args.eval_every_n_steps,
        train_config=train_config,
        log_every_n_steps=args.log_every_n_steps,
        grad_clip_norm=args.grad_clip_norm,
        grad_clip_every_n_steps=args.grad_clip_every_n_steps,
        empty_cache_after_eval=args.empty_cache_after_eval,
        use_amp=args.amp,
        amp_dtype=args.amp_dtype,
    )

    trainer.train()
    writer.close()

    logging.info("Training complete!")


if __name__ == "__main__":
    main()
