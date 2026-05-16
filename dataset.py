"""PCVR Parquet dataset module (performance-tuned).

Reads raw multi-column Parquet directly and obtains feature metadata from
``schema.json``.

Optimizations:
- Pre-allocated numpy buffers to eliminate ``np.zeros`` + ``np.stack`` overhead.
- Fused padding loop over sequence domains that writes directly into a 3D buffer.
- Pre-computed column-index lookup to avoid per-row string lookups.
- ``file_system`` tensor-sharing strategy to work around ``/dev/shm`` exhaustion
  when using many DataLoader workers.
"""

import os
import logging
import random
import json
import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.multiprocessing
from torch.utils.data import IterableDataset, DataLoader
from typing import Any, Dict, Iterator, List, Optional, Tuple

# numpy.typing is available since numpy >= 1.20; on older numpy fall back to a
# no-op shim so that forward-referenced annotations like ``npt.NDArray[np.int64]``
# keep working as plain strings without raising at import time.
try:
    import numpy.typing as npt  # noqa: F401
except ImportError:  # pragma: no cover
    class _NptFallback:  # type: ignore[no-redef]
        NDArray = Any

    npt = _NptFallback()  # type: ignore[assignment]


# ─────────────────────────── Feature Schema ──────────────────────────────────


class FeatureSchema:
    """Records ``(feature_id, offset, length)`` for each feature so downstream
    code can locate the segment of the flattened tensor that belongs to a
    specific feature id.

    For int features:
      - int_value: length = 1
      - int_array: length = array length
      - int_array_and_float_array: int part length
    For dense features:
      - float_value: length = 1
      - float_array: length = array length
      - int_array_and_float_array: float part length
    """

    def __init__(self) -> None:
        # Ordered list of (feature_id, offset, length).
        self.entries: List[Tuple[int, int, int]] = []
        self.total_dim: int = 0
        # Quick lookup from fid to its (offset, length).
        self._fid_to_entry: Dict[int, Tuple[int, int]] = {}

    def add(self, feature_id: int, length: int) -> None:
        """Append a feature to the schema."""
        offset = self.total_dim
        self.entries.append((feature_id, offset, length))
        self._fid_to_entry[feature_id] = (offset, length)
        self.total_dim += length

    def get_offset_length(self, feature_id: int) -> Tuple[int, int]:
        """Get ``(offset, length)`` for a feature_id."""
        return self._fid_to_entry[feature_id]

    @property
    def feature_ids(self) -> List[int]:
        """Return all feature_ids in their insertion order."""
        return [fid for fid, _, _ in self.entries]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (for JSON dumping)."""
        return {
            'entries': self.entries,
            'total_dim': self.total_dim,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'FeatureSchema':
        """Reconstruct a :class:`FeatureSchema` from its dict form."""
        schema = cls()
        for fid, offset, length in d['entries']:
            schema.entries.append((fid, offset, length))
            schema._fid_to_entry[fid] = (offset, length)
        schema.total_dim = d['total_dim']
        return schema

    def __repr__(self) -> str:
        lines = [f"FeatureSchema(total_dim={self.total_dim}, features=["]
        for fid, offset, length in self.entries:
            lines.append(f"  fid={fid}: offset={offset}, length={length}")
        lines.append("])")
        return "\n".join(lines)


PAIRED_USER_FIDS: Tuple[int, ...] = (62, 63, 64, 65, 66, 89, 90, 91)
PairedUserFeatureSpec = Tuple[int, int, int, int, int]


def build_paired_user_feature_specs(
    user_int_schema: FeatureSchema,
    user_dense_schema: FeatureSchema,
    paired_fids: Tuple[int, ...] = PAIRED_USER_FIDS,
) -> List[PairedUserFeatureSpec]:
    """Build metadata for aligned ``user_int``/``user_dense`` list features.

    Each returned tuple is ``(fid, int_fid_idx, int_offset, dense_offset,
    length)``. The model uses ``int_fid_idx`` to replace that fid's normal
    int-only pooled embedding with a paired ``id + dense value`` fusion.
    """
    user_int_fid_to_idx = {
        fid: i for i, (fid, _, _) in enumerate(user_int_schema.entries)
    }
    user_dense_fids = set(user_dense_schema.feature_ids)
    specs: List[PairedUserFeatureSpec] = []

    for fid in paired_fids:
        if fid not in user_int_fid_to_idx:
            raise ValueError(f"paired user fid {fid} missing from user_int_schema")
        if fid not in user_dense_fids:
            raise ValueError(f"paired user fid {fid} missing from user_dense_schema")

        int_offset, int_length = user_int_schema.get_offset_length(fid)
        dense_offset, dense_length = user_dense_schema.get_offset_length(fid)
        if int_length != dense_length:
            raise ValueError(
                f"paired user fid {fid} length mismatch: "
                f"user_int length={int_length}, user_dense length={dense_length}"
            )
        specs.append((
            fid,
            user_int_fid_to_idx[fid],
            int_offset,
            dense_offset,
            int_length,
        ))

    return specs


def build_user_dense_keep_indices(
    user_dense_schema: FeatureSchema,
    excluded_fids: Tuple[int, ...] = PAIRED_USER_FIDS,
) -> List[int]:
    """Return dense column positions that stay on the ordinary dense FFN path."""
    excluded = set(excluded_fids)
    keep: List[int] = []
    for fid, offset, length in user_dense_schema.entries:
        if fid in excluded:
            continue
        keep.extend(range(offset, offset + length))
    return keep

# Use filesystem-based tensor sharing (instead of /dev/shm) to avoid running
# out of shared memory when many DataLoader workers are active.
torch.multiprocessing.set_sharing_strategy('file_system')

# Time-delta bucket boundaries (64 edges -> 65 buckets: 0=padding, 1..64).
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

# Total number of time-bucket embedding slots (= number of boundaries + 1, with
# padding=0 included).
#
# This constant is uniquely determined by the length of BUCKET_BOUNDARIES; on
# the model side, ``nn.Embedding(num_embeddings=NUM_TIME_BUCKETS)`` must match
# this value exactly, otherwise an IndexError may be raised at runtime.
#
# That is why ``train.py`` / ``infer.py`` only expose the boolean flag
# ``--use_time_buckets`` and derive the concrete bucket count from here.
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1

# Default object/item fid used by the recent cross-domain behavior summary.
# The schema has no semantic names, so keep this configurable from train.py.
DEFAULT_RECENT_BEHAVIOR_ITEM_FIDS: Dict[str, int] = {
    'seq_a': 38,
    'seq_b': 69,
    'seq_c': 47,
    'seq_d': 22,
}
DEFAULT_RECENT_BEHAVIOR_ITEM_FIDS_SPEC = ','.join(
    f'{domain}:{fid}'
    for domain, fid in DEFAULT_RECENT_BEHAVIOR_ITEM_FIDS.items()
)


def parse_domain_fid_map(spec: Optional[str]) -> Dict[str, int]:
    """Parse ``seq_a:38,seq_b:69`` style fid maps."""
    if spec is None:
        return dict(DEFAULT_RECENT_BEHAVIOR_ITEM_FIDS)
    spec = spec.strip()
    if not spec:
        return {}

    result: Dict[str, int] = {}
    for pair in spec.split(','):
        pair = pair.strip()
        if not pair:
            continue
        if ':' not in pair:
            raise ValueError(
                f"Invalid domain fid pair {pair!r}; expected '<domain>:<fid>'")
        domain, fid_str = pair.split(':', 1)
        domain = domain.strip()
        if not domain:
            raise ValueError(f"Invalid empty domain in {pair!r}")
        result[domain] = int(fid_str.strip())
    return result

# Historical behavior time-of-day / day-of-week buckets used as token-level
# sequence features. 0 is reserved for padding/missing timestamp.
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR
UNIX_EPOCH_WEEKDAY_OFFSET = 4  # 1970-01-01 is Thursday when Monday=0.
NUM_HIST_HOUR_BUCKETS = 25     # 0=padding, 1..24=hour 0..23
NUM_HIST_WEEKDAY_BUCKETS = 8   # 0=padding, 1..7=Monday..Sunday
NUM_EXPOSURE_HOUR_BUCKETS = 25  # 0=padding, 1..24=exposure hour 0..23


class PCVRParquetDataset(IterableDataset):
    """PCVR dataset that reads raw multi-column Parquet directly.

    - int features: scalar or list (multi-hot); values <= 0 are mapped to 0 (padding).
    - dense features: ``list<float>``, variable-length padded up to ``max_dim``.
    - sequence features: ``list<int64>``, grouped by domain; includes side-info
      columns and an optional timestamp column (used for time-bucketing).
    - label: mapped from ``label_type == 2``.
    """

    def __init__(
        self,
        parquet_path: str,
        schema_path: str,
        batch_size: int = 256,
        seq_max_lens: Optional[Dict[str, int]] = None,
        shuffle: bool = True,
        buffer_batches: int = 20,
        row_group_range: Optional[Tuple[int, int]] = None,
        clip_vocab: bool = True,
        is_training: bool = True,
        neg_keep_prob: float = 1.0,
        include_metadata: bool = True,
        recent_behavior_k: int = 0,
        recent_behavior_item_fids: Optional[Dict[str, int]] = None,
    ) -> None:
        """
        Args:
            parquet_path: either a directory containing ``*.parquet`` files or
                a single parquet file path.
            schema_path: path of the schema JSON describing feature layouts.
            batch_size: fixed batch size used for the pre-allocated buffers.
            seq_max_lens: optional per-domain override of sequence truncation,
                e.g. ``{'seq_d': 256}``. Domains not listed fall back to the
                schema default of 256.
            shuffle: whether to shuffle within a ``buffer_batches``-sized window.
            buffer_batches: shuffle buffer size in units of batches.
            row_group_range: ``(start, end)`` slice of Row Groups; ``None`` to
                use all Row Groups.
            clip_vocab: if True, clip out-of-bound ids to 0; if False, raise.
            is_training: if True, derive ``label`` from ``label_type == 2``;
                if False, return an all-zeros label column.
            neg_keep_prob: probability of keeping each raw negative example.
                Positive examples are always kept. Use 1.0 to disable
                downsampling.
            include_metadata: if True, include ``timestamp`` and ``user_id`` in
                yielded batches. Training does not consume them after time
                buckets are built, so get_pcvr_data disables this to avoid
                needless device copies and Python list handling.
            recent_behavior_k: if positive, emit the top-K most recent
                cross-domain historical behaviors as compact id tensors.
            recent_behavior_item_fids: per-domain fid used as the behavior's
                object/item id for the recent behavior summary.
        """
        super().__init__()

        neg_keep_prob = float(neg_keep_prob)
        if not 0.0 < neg_keep_prob <= 1.0:
            raise ValueError(
                f"neg_keep_prob must be in (0, 1], got {neg_keep_prob}")

        # Accept either a directory or a single file path.
        if os.path.isdir(parquet_path):
            import glob
            files = sorted(glob.glob(os.path.join(parquet_path, '*.parquet')))
            if not files:
                raise FileNotFoundError(f"No .parquet files in {parquet_path}")
            self._parquet_files = files
        else:
            self._parquet_files = [parquet_path]

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buffer_batches = buffer_batches
        self.clip_vocab = clip_vocab
        self.is_training = is_training
        self.neg_keep_prob = neg_keep_prob
        self.include_metadata = include_metadata
        self.recent_behavior_k = max(0, int(recent_behavior_k))
        self.recent_behavior_item_fids = dict(recent_behavior_item_fids or {})
        # Out-of-bound statistics:
        #   {(group, col_idx): {'count': N, 'max': M, 'min_oob': M, 'vocab': V}}
        self._oob_stats: Dict[Tuple[str, int], Dict[str, int]] = {}

        # Build the list of Row Groups.
        self._rg_list = []
        for f in self._parquet_files:
            pf = pq.ParquetFile(f)
            for i in range(pf.metadata.num_row_groups):
                self._rg_list.append((f, i, pf.metadata.row_group(i).num_rows))

        if row_group_range is not None:
            start, end = row_group_range
            self._rg_list = self._rg_list[start:end]

        self.num_rows = sum(r[2] for r in self._rg_list)

        # Load schema.json.
        self._load_schema(schema_path, seq_max_lens or {})
        self._validate_recent_behavior_item_fids()

        # ---- Pre-compute column index lookup ----
        pf = pq.ParquetFile(self._parquet_files[0])
        schema_names = pf.schema_arrow.names
        source_col_idx = {name: i for i, name in enumerate(schema_names)}
        required_columns = self._build_read_columns()
        missing_columns = [c for c in required_columns if c not in source_col_idx]
        if missing_columns:
            raise KeyError(
                "Parquet file is missing required columns: "
                + ", ".join(missing_columns[:20])
                + (" ..." if len(missing_columns) > 20 else "")
            )
        required_set = set(required_columns)
        self._read_columns = [name for name in schema_names if name in required_set]
        # _convert_batch sees RecordBatches containing only self._read_columns,
        # so all cached indices must be relative to that projected schema.
        self._col_idx = {name: i for i, name in enumerate(self._read_columns)}

        # ---- Pre-allocate numpy buffers ----
        B = batch_size
        self._buf_user_int = np.zeros((B, self.user_int_schema.total_dim), dtype=np.int64)
        self._buf_item_int = np.zeros((B, self.item_int_schema.total_dim), dtype=np.int64)
        self._buf_user_dense = np.zeros((B, self.user_dense_schema.total_dim), dtype=np.float32)
        self._buf_seq = {}
        self._buf_seq_tb = {}
        self._buf_seq_hist_hour = {}
        self._buf_seq_hist_weekday = {}
        self._buf_seq_exposure_hour = {}
        self._buf_seq_ts = {}
        self._buf_seq_td = {}
        self._buf_seq_lens = {}
        self._buf_recent_domains = np.zeros(
            (B, self.recent_behavior_k), dtype=np.int64)
        self._buf_recent_time_buckets = np.zeros(
            (B, self.recent_behavior_k), dtype=np.int64)
        self._buf_recent_items = np.zeros(
            (B, self.recent_behavior_k), dtype=np.int64)
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            n_feats = len(self.sideinfo_fids[domain])
            self._buf_seq[domain] = np.zeros((B, n_feats, max_len), dtype=np.int64)
            self._buf_seq_tb[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_hist_hour[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_hist_weekday[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_exposure_hour[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_ts[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_td[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_lens[domain] = np.zeros(B, dtype=np.int64)

        # ---- Pre-compute (col_idx, offset, vocab_size) plans for int columns ----
        self._user_int_plan = []  # [(col_idx, dim, offset, vocab_size), ...]
        offset = 0
        for fid, vs, dim in self._user_int_cols:
            ci = self._col_idx[f'user_int_feats_{fid}']
            self._user_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._item_int_plan = []
        offset = 0
        for fid, vs, dim in self._item_int_cols:
            ci = self._col_idx[f'item_int_feats_{fid}']
            self._item_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._user_dense_plan = []
        offset = 0
        for fid, dim in self._user_dense_cols:
            ci = self._col_idx[f'user_dense_feats_{fid}']
            self._user_dense_plan.append((ci, dim, offset))
            offset += dim

        # Sequence column plan: {domain: ([(col_idx, feat_slot, vocab_size), ...], ts_col_idx)}
        self._seq_plan = {}
        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            sideinfo_fids = self.sideinfo_fids[domain]
            ts_fid = self.ts_fids[domain]
            side_plan = []
            for slot, fid in enumerate(sideinfo_fids):
                ci = self._col_idx[f'{prefix}_{fid}']
                vs = self.seq_vocab_sizes[domain][fid]
                side_plan.append((ci, slot, vs))
            ts_ci = self._col_idx[f'{prefix}_{ts_fid}'] if ts_fid is not None else None
            self._seq_plan[domain] = (side_plan, ts_ci)

        logging.info(
            f"PCVRParquetDataset: {self.num_rows} rows from "
            f"{len(self._parquet_files)} file(s), batch_size={batch_size}, "
            f"buffer_batches={buffer_batches}, shuffle={shuffle}, "
            f"neg_keep_prob={neg_keep_prob}")

    def _load_schema(self, schema_path: str, seq_max_lens: Dict[str, int]) -> None:
        """Populate per-group schema information from ``schema_path``."""
        with open(schema_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # ---- user_int: [[fid, vocab_size, dim], ...] ----
        self._user_int_cols: List[List[int]] = raw['user_int']
        self.user_int_schema: FeatureSchema = FeatureSchema()
        self.user_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._user_int_cols:
            self.user_int_schema.add(fid, dim)
            self.user_int_vocab_sizes.extend([vs] * dim)

        # ---- item_int ----
        self._item_int_cols: List[List[int]] = raw['item_int']
        self.item_int_schema: FeatureSchema = FeatureSchema()
        self.item_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._item_int_cols:
            self.item_int_schema.add(fid, dim)
            self.item_int_vocab_sizes.extend([vs] * dim)

        # ---- user_dense: [[fid, dim], ...] ----
        self._user_dense_cols: List[List[int]] = raw['user_dense']
        self.user_dense_schema: FeatureSchema = FeatureSchema()
        for fid, dim in self._user_dense_cols:
            self.user_dense_schema.add(fid, dim)

        # ---- item_dense (empty) ----
        self.item_dense_schema: FeatureSchema = FeatureSchema()

        # ---- sequence domains ----
        self._seq_cfg: Dict[str, Dict[str, Any]] = raw['seq']
        self.seq_domains: List[str] = sorted(self._seq_cfg.keys())
        self.seq_feature_ids: Dict[str, List[int]] = {}
        self.seq_vocab_sizes: Dict[str, Dict[int, int]] = {}
        self.seq_domain_vocab_sizes: Dict[str, List[int]] = {}
        self.ts_fids: Dict[str, Optional[int]] = {}
        self.sideinfo_fids: Dict[str, List[int]] = {}
        self._seq_prefix: Dict[str, str] = {}
        self._seq_maxlen: Dict[str, int] = {}

        for domain in self.seq_domains:
            cfg = self._seq_cfg[domain]
            self._seq_prefix[domain] = cfg['prefix']
            ts_fid = cfg['ts_fid']
            self.ts_fids[domain] = ts_fid

            all_fids = [fid for fid, vs in cfg['features']]
            self.seq_feature_ids[domain] = all_fids
            self.seq_vocab_sizes[domain] = {fid: vs for fid, vs in cfg['features']}

            sideinfo = [fid for fid in all_fids if fid != ts_fid]
            self.sideinfo_fids[domain] = sideinfo
            self.seq_domain_vocab_sizes[domain] = [
                self.seq_vocab_sizes[domain][fid] for fid in sideinfo
            ]

            # max_len: from seq_max_lens arg; unspecified domains fall back to 256.
            self._seq_maxlen[domain] = seq_max_lens.get(domain, 256)

    def _validate_recent_behavior_item_fids(self) -> None:
        """Validate recent-behavior object fids and cache their vocab sizes."""
        self.recent_behavior_item_vocab_sizes: Dict[str, int] = {}
        self._recent_behavior_item_slots: Dict[str, int] = {}
        self._recent_behavior_domain_ids = {
            domain: idx + 1 for idx, domain in enumerate(self.seq_domains)
        }

        if self.recent_behavior_k <= 0:
            return

        unknown_domains = sorted(
            set(self.recent_behavior_item_fids) - set(self.seq_domains))
        if unknown_domains:
            raise ValueError(
                "recent_behavior_item_fids contains unknown sequence domains: "
                + ", ".join(unknown_domains)
            )

        for domain, item_fid in self.recent_behavior_item_fids.items():
            ts_fid = self.ts_fids[domain]
            if item_fid == ts_fid:
                raise ValueError(
                    f"recent behavior item fid for {domain} cannot be its "
                    f"timestamp fid {ts_fid}")
            if item_fid not in self.seq_vocab_sizes[domain]:
                raise ValueError(
                    f"recent behavior item fid {item_fid} is not present in "
                    f"{domain} sequence features")
            self.recent_behavior_item_vocab_sizes[domain] = (
                self.seq_vocab_sizes[domain][item_fid]
            )
            self._recent_behavior_item_slots[domain] = (
                self.sideinfo_fids[domain].index(item_fid)
            )

    def _build_read_columns(self) -> List[str]:
        """Return the minimal Parquet column projection needed for this dataset."""
        columns: List[str] = []
        seen = set()

        def add(name: str) -> None:
            if name not in seen:
                seen.add(name)
                columns.append(name)

        add('timestamp')
        if self.is_training:
            add('label_type')
        if self.include_metadata:
            add('user_id')

        for fid, _, _ in self._user_int_cols:
            add(f'user_int_feats_{fid}')
        for fid, _, _ in self._item_int_cols:
            add(f'item_int_feats_{fid}')
        for fid, _ in self._user_dense_cols:
            add(f'user_dense_feats_{fid}')

        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            for fid in self.sideinfo_fids[domain]:
                add(f'{prefix}_{fid}')
            ts_fid = self.ts_fids[domain]
            if ts_fid is not None:
                add(f'{prefix}_{ts_fid}')

        return columns

    def __len__(self) -> int:
        # Ceiling per Row Group; this is an upper bound on the true batch count.
        return sum((n + self.batch_size - 1) // self.batch_size
                   for _, _, n in self._rg_list)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        rg_list = self._rg_list
        if worker_info is not None and worker_info.num_workers > 1:
            rg_list = [rg for i, rg in enumerate(rg_list)
                       if i % worker_info.num_workers == worker_info.id]

        row_groups_by_file: Dict[str, List[int]] = {}
        for file_path, rg_idx, _ in rg_list:
            row_groups_by_file.setdefault(file_path, []).append(rg_idx)

        buffer: List[Dict[str, Any]] = []
        for file_path, row_groups in row_groups_by_file.items():
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(
                batch_size=self.batch_size,
                row_groups=row_groups,
                columns=self._read_columns,
                use_threads=True,
            ):
                batch_dict = self._convert_batch(batch)
                if self.shuffle and self.buffer_batches > 1:
                    buffer.append(batch_dict)
                    if len(buffer) >= self.buffer_batches:
                        yield from self._flush_buffer(buffer)
                        buffer = []
                else:
                    yield batch_dict

        if buffer:
            yield from self._flush_buffer(buffer)

        del buffer
        gc.collect()

    def _flush_buffer(
        self, buffer: List[Dict[str, Any]]
    ) -> Iterator[Dict[str, Any]]:
        """Concatenate the buffered batches, shuffle at the row level, then
        re-slice and yield batch-sized chunks.
        """
        merged: Dict[str, torch.Tensor] = {}
        merged_lists: Dict[str, List[Any]] = {}
        meta_keys: Dict[str, Any] = {}
        for k in buffer[0].keys():
            if isinstance(buffer[0][k], torch.Tensor):
                merged[k] = torch.cat([b[k] for b in buffer], dim=0)
            elif (
                isinstance(buffer[0][k], list)
                and not k.startswith('_')
                and len(buffer[0][k]) == buffer[0]['label'].shape[0]
            ):
                merged_lists[k] = []
                for b in buffer:
                    merged_lists[k].extend(b[k])
            else:
                meta_keys[k] = buffer[0][k]
        total_rows = merged['label'].shape[0]
        rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)
        for i in range(0, total_rows, self.batch_size):
            end = min(i + self.batch_size, total_rows)
            batch: Dict[str, Any] = {k: v[rand_idx[i:end]] for k, v in merged.items()}
            for k, v in merged_lists.items():
                batch[k] = [v[int(j)] for j in rand_idx[i:end]]
            batch.update(meta_keys)
            yield batch
        del merged
        buffer.clear()

    # ---- Helpers ----

    def _maybe_downsample_record_batch(
        self,
        batch: "pa.RecordBatch",
        labels: "npt.NDArray[np.int64]",
        timestamps: "npt.NDArray[np.int64]",
    ) -> Tuple["pa.RecordBatch", "npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Downsample negatives before expensive feature padding/conversion."""
        if self.neg_keep_prob >= 1.0:
            return batch, labels, timestamps

        total_rows = int(labels.shape[0])
        if total_rows == 0:
            return batch, labels, timestamps

        keep_mask = labels > 0
        neg_idx = np.flatnonzero(~keep_mask)
        if neg_idx.size > 0:
            keep_neg = np.random.random(neg_idx.size) < self.neg_keep_prob
            keep_mask[neg_idx[keep_neg]] = True

        if not keep_mask.any():
            if neg_idx.size == 0:
                return batch, labels, timestamps
            keep_mask[neg_idx[np.random.randint(neg_idx.size)]] = True

        row_idx = np.flatnonzero(keep_mask).astype(np.int64, copy=False)
        if row_idx.size == total_rows:
            return batch, labels, timestamps

        take_idx = pa.array(row_idx, type=pa.int64())
        return batch.take(take_idx), labels[row_idx], timestamps[row_idx]

    def _maybe_downsample_negatives(
        self,
        batch: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Keep all positives and sample raw negatives for training batches."""
        if self.neg_keep_prob >= 1.0:
            return batch

        labels = batch['label']
        total_rows = int(labels.shape[0])
        if total_rows == 0:
            return None

        keep_mask = labels > 0
        neg_mask = ~keep_mask
        neg_count = int(neg_mask.sum().item())
        if neg_count > 0:
            neg_keep = torch.rand(neg_count) < self.neg_keep_prob
            keep_mask[neg_mask] = neg_keep

        if not bool(keep_mask.any().item()):
            neg_indices = torch.nonzero(neg_mask, as_tuple=False).flatten()
            if neg_indices.numel() == 0:
                return None
            keep_mask[neg_indices[torch.randint(neg_indices.numel(), (1,))]] = True

        row_idx = torch.nonzero(keep_mask, as_tuple=False).flatten()
        if row_idx.numel() == total_rows:
            return batch
        return self._filter_batch_rows(batch, row_idx)

    def _filter_batch_rows(
        self,
        batch: Dict[str, Any],
        row_idx: torch.Tensor,
    ) -> Dict[str, Any]:
        """Apply one row selection to tensors and row-aligned Python lists."""
        total_rows = int(batch['label'].shape[0])
        filtered: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                if v.dim() > 0 and v.shape[0] == total_rows:
                    filtered[k] = v.index_select(0, row_idx.to(v.device))
                else:
                    filtered[k] = v
            elif isinstance(v, list) and not k.startswith('_') and len(v) == total_rows:
                filtered[k] = [v[int(i)] for i in row_idx]
            else:
                filtered[k] = v
        return filtered

    def _record_oob(
        self,
        group: str,
        col_idx: int,
        arr: "npt.NDArray[np.int64]",
        vocab_size: int,
    ) -> None:
        """Record out-of-bound indices and (optionally) clip them to 0,
        without printing to the console.
        """
        oob_mask = arr >= vocab_size
        if not oob_mask.any():
            return
        key = (group, col_idx)
        oob_vals = arr[oob_mask]
        n = int(oob_mask.sum())
        mx = int(oob_vals.max())
        mn = int(oob_vals.min())
        if key in self._oob_stats:
            s = self._oob_stats[key]
            s['count'] += n
            s['max'] = max(s['max'], mx)
            s['min_oob'] = min(s['min_oob'], mn)
        else:
            self._oob_stats[key] = {
                'count': n, 'max': mx, 'min_oob': mn, 'vocab': vocab_size,
            }
        if self.clip_vocab:
            arr[oob_mask] = 0
        else:
            raise ValueError(
                f"{group} col_idx={col_idx}: {n} values out of range "
                f"[0, {vocab_size}), actual=[{mn}, {mx}]. "
                f"Use clip_vocab=True to clip or fix schema.json")

    def dump_oob_stats(self, path: Optional[str] = None) -> None:
        """Dump out-of-bound statistics to a file if ``path`` is provided,
        otherwise to ``logging.info``.
        """
        if not self._oob_stats:
            logging.info("No out-of-bound values detected.")
            return
        lines = ["=== Out-of-Bound Stats ==="]
        for (group, ci), s in sorted(self._oob_stats.items()):
            direction = "TOO_HIGH" if s['min_oob'] >= s['vocab'] else "TOO_LOW"
            lines.append(
                f"  {group} col_idx={ci}: vocab={s['vocab']}, "
                f"oob_count={s['count']}, range=[{s['min_oob']}, {s['max']}], "
                f"{direction}")
        msg = "\n".join(lines)
        if path:
            with open(path, 'w') as f:
                f.write(msg + "\n")
            logging.info(f"OOB stats written to {path}")
        else:
            logging.info(msg)

    def _pad_varlen_int_column(
        self,
        arrow_col: "pa.ListArray",
        max_len: int,
        B: int,
    ) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Pad an Arrow ``ListArray`` of ints to shape ``[B, max_len]``.

        Values <= 0 are mapped to 0 (padding). Note: the raw data contains -1
        (missing); currently treated the same way as 0 (padding).

        Returns:
            A tuple ``(padded, lengths)`` where ``padded`` has shape
            ``[B, max_len]`` and ``lengths`` has shape ``[B]``.
        """
        padded = np.zeros((B, max_len), dtype=np.int64)
        lengths = np.zeros(B, dtype=np.int64)
        self._fill_varlen_int_column(arrow_col, padded, lengths)
        return padded, lengths

    def _fill_varlen_int_column(
        self,
        arrow_col: "pa.ListArray",
        out: "npt.NDArray[np.int64]",
        lengths: Optional["npt.NDArray[np.int64]"] = None,
    ) -> None:
        """Fill a pre-allocated ``[B, max_len]`` int buffer from a ListArray."""
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        B, max_len = out.shape
        out[:] = 0

        for i in range(B):
            start, end = int(offsets[i]), int(offsets[i + 1])
            raw_len = end - start
            if raw_len <= 0:
                continue
            use_len = min(raw_len, max_len)
            out[i, :use_len] = values[start:start + use_len]
            if lengths is not None and use_len > lengths[i]:
                lengths[i] = use_len

        out[out <= 0] = 0

    def _fill_recent_behavior_features(
        self,
        B: int,
        timestamps: "npt.NDArray[np.int64]",
        candidate_ts: List["npt.NDArray[np.int64]"],
        candidate_domain_ids: List["npt.NDArray[np.int64]"],
        candidate_item_ids: List["npt.NDArray[np.int64]"],
    ) -> Tuple[
        "npt.NDArray[np.int64]",
        "npt.NDArray[np.int64]",
        "npt.NDArray[np.int64]",
    ]:
        """Fill top-K cross-domain recent behavior ids.

        Output ids are embedding-ready: 0 is padding, valid domains are
        1..num_domains and valid time buckets are 1..len(BUCKET_BOUNDARIES).
        """
        recent_domains = self._buf_recent_domains[:B]
        recent_time_buckets = self._buf_recent_time_buckets[:B]
        recent_items = self._buf_recent_items[:B]
        recent_domains[:] = 0
        recent_time_buckets[:] = 0
        recent_items[:] = 0

        if self.recent_behavior_k <= 0 or not candidate_ts:
            return recent_domains, recent_time_buckets, recent_items

        all_ts = np.concatenate(candidate_ts, axis=1)
        all_domains = np.concatenate(candidate_domain_ids, axis=1)
        all_items = np.concatenate(candidate_item_ids, axis=1)
        valid = (all_ts > 0) & (all_items > 0)

        time_diff = timestamps.reshape(-1, 1) - all_ts
        np.maximum(time_diff, 0, out=time_diff)
        time_diff[~valid] = np.iinfo(np.int64).max

        take_count = min(self.recent_behavior_k, time_diff.shape[1])
        order = np.argsort(time_diff, axis=1, kind='stable')[:, :take_count]
        selected_valid = np.take_along_axis(valid, order, axis=1)
        selected_diff = np.take_along_axis(time_diff, order, axis=1)
        selected_domains = np.take_along_axis(all_domains, order, axis=1)
        selected_items = np.take_along_axis(all_items, order, axis=1)

        raw_buckets = np.searchsorted(
            BUCKET_BOUNDARIES, selected_diff.ravel())
        np.clip(
            raw_buckets, 0, len(BUCKET_BOUNDARIES) - 1,
            out=raw_buckets,
        )
        bucket_ids = raw_buckets.reshape(B, take_count) + 1

        recent_domains[:, :take_count] = selected_domains
        recent_time_buckets[:, :take_count] = bucket_ids
        recent_items[:, :take_count] = selected_items

        recent_domains[:, :take_count][~selected_valid] = 0
        recent_time_buckets[:, :take_count][~selected_valid] = 0
        recent_items[:, :take_count][~selected_valid] = 0

        return recent_domains, recent_time_buckets, recent_items

    # Backwards-compatible alias kept for bench_raw_dataset.py and other
    # external callers that pre-date the rename. New code should call
    # `_pad_varlen_int_column` directly.
    _pad_varlen_column = _pad_varlen_int_column

    def _pad_varlen_float_column(
        self,
        arrow_col: "pa.ListArray",
        max_dim: int,
        B: int,
    ) -> "npt.NDArray[np.float32]":
        """Pad an Arrow ``ListArray<float>`` to shape ``[B, max_dim]``."""
        padded = np.zeros((B, max_dim), dtype=np.float32)
        self._fill_varlen_float_column(arrow_col, padded)
        return padded

    def _fill_varlen_float_column(
        self,
        arrow_col: "pa.ListArray",
        out: "npt.NDArray[np.float32]",
    ) -> None:
        """Fill a pre-allocated ``[B, max_dim]`` float buffer from a ListArray."""
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        B, max_dim = out.shape
        out[:] = 0

        for i in range(B):
            start, end = int(offsets[i]), int(offsets[i + 1])
            raw_len = end - start
            if raw_len <= 0:
                continue
            use_len = min(raw_len, max_dim)
            out[i, :use_len] = values[start:start + use_len]

    def _convert_batch(self, batch: "pa.RecordBatch") -> Dict[str, Any]:
        """Convert an Arrow RecordBatch into a training-ready dict of tensors."""
        B = batch.num_rows

        # ---- meta ----
        timestamps = batch.column(self._col_idx['timestamp']).to_numpy().astype(np.int64)
        if self.is_training:
            labels = (batch.column(self._col_idx['label_type']).fill_null(0)
                      .to_numpy(zero_copy_only=False).astype(np.int64) == 2).astype(np.int64)
        else:
            labels = np.zeros(B, dtype=np.int64)

        batch, labels, timestamps = self._maybe_downsample_record_batch(
            batch, labels, timestamps)
        B = batch.num_rows

        exposure_hour_ids = np.remainder(timestamps, SECONDS_PER_DAY)
        np.floor_divide(exposure_hour_ids, SECONDS_PER_HOUR, out=exposure_hour_ids)
        exposure_hour_ids += 1
        exposure_hour_ids[timestamps <= 0] = 0

        user_ids = (
            batch.column(self._col_idx['user_id']).to_pylist()
            if self.include_metadata else None
        )

        # ---- user_int: write into pre-allocated buffer ----
        # Note: null -> 0 (via fill_null), -1 -> 0 (via arr<=0); missing values
        # are treated the same as padding. Features with vs==0 have no vocab
        # information and are forced to 0 on the dataset side so that the
        # model's 1-slot Embedding (created for vs=0) is never indexed out of
        # range.
        user_int = self._buf_user_int[:B]
        user_int[:] = 0
        for ci, dim, offset, vs in self._user_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('user_int', ci, arr, vs)
                else:
                    arr[:] = 0
                user_int[:, offset] = arr
            else:
                padded = user_int[:, offset:offset + dim]
                self._fill_varlen_int_column(col, padded)
                if vs > 0:
                    self._record_oob('user_int', ci, padded, vs)
                else:
                    padded[:] = 0

        # ---- item_int ----
        item_int = self._buf_item_int[:B]
        item_int[:] = 0
        for ci, dim, offset, vs in self._item_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('item_int', ci, arr, vs)
                else:
                    arr[:] = 0
                item_int[:, offset] = arr
            else:
                padded = item_int[:, offset:offset + dim]
                self._fill_varlen_int_column(col, padded)
                if vs > 0:
                    self._record_oob('item_int', ci, padded, vs)
                else:
                    padded[:] = 0

        # ---- user_dense ----
        user_dense = self._buf_user_dense[:B]
        user_dense[:] = 0
        for ci, dim, offset in self._user_dense_plan:
            col = batch.column(ci)
            self._fill_varlen_float_column(col, user_dense[:, offset:offset + dim])

        result = {
            'user_int_feats': torch.from_numpy(user_int.copy()),
            'user_dense_feats': torch.from_numpy(user_dense.copy()),
            'item_int_feats': torch.from_numpy(item_int.copy()),
            'item_dense_feats': torch.zeros(B, 0, dtype=torch.float32),
            'label': torch.from_numpy(labels),
            '_seq_domains': self.seq_domains,
        }
        if self.include_metadata:
            result['timestamp'] = torch.from_numpy(timestamps)
            result['user_id'] = user_ids

        # ---- Sequence features: fused padding directly into the 3D buffer ----
        recent_candidate_ts: List["npt.NDArray[np.int64]"] = []
        recent_candidate_domain_ids: List["npt.NDArray[np.int64]"] = []
        recent_candidate_item_ids: List["npt.NDArray[np.int64]"] = []
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            side_plan, ts_ci = self._seq_plan[domain]

            # Write directly into the pre-allocated 3D buffer.
            out = self._buf_seq[domain][:B]
            out[:] = 0
            lengths = self._buf_seq_lens[domain][:B]
            lengths[:] = 0

            # Fused path: first collect (offsets, values, vocab_size, col_idx)
            # for every side-info column, then fill the buffer in a single pass.
            col_data = []
            for ci, slot, vs in side_plan:
                col = batch.column(ci)
                col_data.append((col.offsets.to_numpy(), col.values.to_numpy(), vs, ci))

            for c, (offs, vals, vs, ci) in enumerate(col_data):
                for i in range(B):
                    s = int(offs[i])
                    e = int(offs[i + 1])
                    rl = e - s
                    if rl <= 0:
                        continue
                    ul = min(rl, max_len)
                    out[i, c, :ul] = vals[s:s + ul]
                    if ul > lengths[i]:
                        lengths[i] = ul

            # Values <= 0 -> 0.
            out[out <= 0] = 0

            # Check out-of-bound values per feature's vocab_size.
            # vs==0 means no vocab info; force the whole slice to 0 so that
            # the model's 1-slot Embedding is never indexed out of range.
            for c, (_, _, vs, ci) in enumerate(col_data):
                slice_c = out[:, c, :]
                if vs > 0:
                    self._record_oob(f'seq_{domain}', ci, slice_c, vs)
                else:
                    slice_c[:] = 0

            result[domain] = torch.from_numpy(out.copy())
            result[f'{domain}_len'] = torch.from_numpy(lengths.copy())

            # Time bucketing.
            time_bucket = self._buf_seq_tb[domain][:B]
            hist_hour = self._buf_seq_hist_hour[domain][:B]
            hist_weekday = self._buf_seq_hist_weekday[domain][:B]
            exposure_hour = self._buf_seq_exposure_hour[domain][:B]
            time_bucket[:] = 0
            hist_hour[:] = 0
            hist_weekday[:] = 0
            exposure_hour[:] = 0
            if B > 0:
                valid_tokens = np.arange(max_len).reshape(1, -1) < lengths.reshape(-1, 1)
                exposure_hour[:] = exposure_hour_ids.reshape(-1, 1)
                exposure_hour[~valid_tokens] = 0
            if ts_ci is not None:
                ts_col = batch.column(ts_ci)
                ts_padded = self._buf_seq_ts[domain][:B]
                self._fill_varlen_int_column(ts_col, ts_padded)
                valid_ts = ts_padded > 0

                time_diff = self._buf_seq_td[domain][:B]
                np.subtract(timestamps.reshape(-1, 1), ts_padded, out=time_diff)
                np.maximum(time_diff, 0, out=time_diff)
                # np.searchsorted can return len(boundaries) for very large
                # deltas; clip before +1 so ids stay inside the embedding.
                raw_buckets = np.searchsorted(
                    BUCKET_BOUNDARIES, time_diff.ravel())
                np.clip(
                    raw_buckets, 0, len(BUCKET_BOUNDARIES) - 1,
                    out=raw_buckets,
                )
                time_bucket[:] = raw_buckets.reshape(B, max_len)
                time_bucket += 1
                time_bucket[~valid_ts] = 0

                # Historical behavior occurrence time, computed only from
                # per-token sequence timestamps. These features deliberately
                # avoid using the current sample timestamp's hour/weekday.
                np.remainder(ts_padded, SECONDS_PER_DAY, out=hist_hour)
                np.floor_divide(hist_hour, SECONDS_PER_HOUR, out=hist_hour)
                hist_hour += 1
                hist_hour[~valid_ts] = 0

                np.floor_divide(ts_padded, SECONDS_PER_DAY, out=hist_weekday)
                hist_weekday += UNIX_EPOCH_WEEKDAY_OFFSET
                np.remainder(hist_weekday, 7, out=hist_weekday)
                hist_weekday += 1
                hist_weekday[~valid_ts] = 0

                item_slot = self._recent_behavior_item_slots.get(domain)
                if self.recent_behavior_k > 0 and item_slot is not None:
                    item_values = out[:, item_slot, :]
                    domain_ids = np.full(
                        ts_padded.shape,
                        self._recent_behavior_domain_ids[domain],
                        dtype=np.int64,
                    )
                    recent_candidate_ts.append(ts_padded)
                    recent_candidate_domain_ids.append(domain_ids)
                    recent_candidate_item_ids.append(item_values)

            result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())
            result[f'{domain}_hist_hour'] = torch.from_numpy(hist_hour.copy())
            result[f'{domain}_hist_weekday'] = torch.from_numpy(hist_weekday.copy())
            result[f'{domain}_exposure_hour'] = torch.from_numpy(exposure_hour.copy())

        if self.recent_behavior_k > 0:
            recent_domains, recent_time_buckets, recent_items = (
                self._fill_recent_behavior_features(
                    B,
                    timestamps,
                    recent_candidate_ts,
                    recent_candidate_domain_ids,
                    recent_candidate_item_ids,
                )
            )
            result['recent_behavior_domain_ids'] = torch.from_numpy(
                recent_domains.copy())
            result['recent_behavior_time_bucket_ids'] = torch.from_numpy(
                recent_time_buckets.copy())
            result['recent_behavior_item_ids'] = torch.from_numpy(
                recent_items.copy())

        return result


def get_pcvr_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    num_workers: int = 16,
    valid_num_workers: Optional[int] = None,
    buffer_batches: int = 20,
    prefetch_factor: int = 2,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    seq_max_lens: Optional[Dict[str, int]] = None,
    neg_keep_prob: Optional[float] = None,
    recent_behavior_k: int = 0,
    recent_behavior_item_fids: Optional[Dict[str, int]] = None,
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, PCVRParquetDataset]:
    """Create train / valid DataLoaders from raw multi-column Parquet files.

    The validation split is taken as the last ``valid_ratio`` fraction of Row
    Groups (in the file order returned by ``glob``).

    Returns:
        A tuple ``(train_loader, valid_loader, train_dataset)``. The third
        element is returned so the caller can access the feature schema
        (``user_int_schema``, ``item_int_schema``, ...) needed to construct
        the model.
    """
    random.seed(seed)

    if neg_keep_prob is None:
        neg_keep_prob = float(os.environ.get('NEG_KEEP_PROB', '0.5'))
    else:
        neg_keep_prob = float(neg_keep_prob)
    if not 0.0 < neg_keep_prob <= 1.0:
        raise ValueError(
            f"neg_keep_prob must be in (0, 1], got {neg_keep_prob}")
    if valid_num_workers is None:
        valid_num_workers = min(4, max(0, num_workers))
    valid_num_workers = max(0, int(valid_num_workers))
    prefetch_factor = max(1, int(prefetch_factor))

    import glob as _glob
    pq_files = sorted(_glob.glob(os.path.join(data_dir, '*.parquet')))

    rg_info = []
    for f in pq_files:
        pf = pq.ParquetFile(f)
        for i in range(pf.metadata.num_row_groups):
            rg_info.append((f, i, pf.metadata.row_group(i).num_rows))
    total_rgs = len(rg_info)

    n_valid_rgs = max(1, int(total_rgs * valid_ratio))
    n_train_rgs = total_rgs - n_valid_rgs

    # train_ratio: use only the first N% of the training Row Groups.
    if train_ratio < 1.0:
        n_train_rgs = max(1, int(n_train_rgs * train_ratio))
        logging.info(f"train_ratio={train_ratio}: using {n_train_rgs} train Row Groups")

    train_rows = sum(r[2] for r in rg_info[:n_train_rgs])
    valid_rows = sum(r[2] for r in rg_info[n_train_rgs:])

    logging.info(f"Row Group split: {n_train_rgs} train ({train_rows} rows), "
                 f"{n_valid_rgs} valid ({valid_rows} rows)")
    logging.info(
        f"Negative downsampling: train neg_keep_prob={neg_keep_prob}, "
        "valid neg_keep_prob=1.0")

    train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        row_group_range=(0, n_train_rgs),
        clip_vocab=clip_vocab,
        neg_keep_prob=neg_keep_prob,
        include_metadata=False,
        recent_behavior_k=recent_behavior_k,
        recent_behavior_item_fids=recent_behavior_item_fids,
    )

    use_cuda = torch.cuda.is_available()
    _train_kw = {}
    if num_workers > 0:
        _train_kw['persistent_workers'] = True
        _train_kw['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(
        train_dataset, batch_size=None,
        num_workers=num_workers, pin_memory=use_cuda, **_train_kw,
    )

    valid_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        row_group_range=(n_train_rgs, total_rgs),
        clip_vocab=clip_vocab,
        neg_keep_prob=1.0,
        include_metadata=False,
        recent_behavior_k=recent_behavior_k,
        recent_behavior_item_fids=recent_behavior_item_fids,
    )
    _valid_kw = {}
    if valid_num_workers > 0:
        _valid_kw['persistent_workers'] = True
        _valid_kw['prefetch_factor'] = prefetch_factor
    valid_loader = DataLoader(
        valid_dataset, batch_size=None,
        num_workers=valid_num_workers, pin_memory=use_cuda, **_valid_kw,
    )

    logging.info(f"Parquet train: {train_rows} rows, valid: {valid_rows} rows, "
                 f"batch_size={batch_size}, buffer_batches={buffer_batches}, "
                 f"num_workers={num_workers}, valid_num_workers={valid_num_workers}, "
                 f"prefetch_factor={prefetch_factor}")

    return train_loader, valid_loader, train_dataset
