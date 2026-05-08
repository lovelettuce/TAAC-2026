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
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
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

# Use filesystem-based tensor sharing (instead of /dev/shm) to avoid running
# out of shared memory when many DataLoader workers are active.
torch.multiprocessing.set_sharing_strategy('file_system')

_LOGGED_SCHEMA_TS_FID_PATHS: set[str] = set()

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

# Exposure-anchored sequence timestamp dense features. For each behavioral
# domain, the dataset appends:
#   1) history presence and log1p history length;
#   2) log1p counts in these lookback windows;
#   3) log1p exponential-decay activity for these tau values;
#   4) exposure-vs-history active-time matching features.
EXPOSURE_TIME_FEATURE_ID = -1000
EXPOSURE_TIME_DENSE_DIM = 6
SEQ_TIME_WINDOW_SECONDS = np.array([
    30 * 60,
    60 * 60,
    6 * 60 * 60,
    24 * 60 * 60,
    7 * 24 * 60 * 60,
    30 * 24 * 60 * 60,
    60 * 24 * 60 * 60,
], dtype=np.int64)
SEQ_TIME_DECAY_TAU_SECONDS = np.array([
    24 * 60 * 60,
    7 * 24 * 60 * 60,
    30 * 24 * 60 * 60,
], dtype=np.float32)
SEQ_TIME_PROFILE_TAU_SECONDS = np.float32(30 * 24 * 60 * 60)
SEQ_TIME_HISTORY_FEATURE_ID_BASE = -1100
SEQ_TIME_HISTORY_DIM_PER_DOMAIN = (
    2 + len(SEQ_TIME_WINDOW_SECONDS) + len(SEQ_TIME_DECAY_TAU_SECONDS) + 4
)


def _minute_of_day_from_seconds(seconds: np.ndarray) -> np.ndarray:
    """Return UTC minute-of-day values for Unix-second timestamps."""
    seconds_in_day = seconds % 86400
    return seconds_in_day // 60


def _day_of_week_from_seconds(seconds: np.ndarray) -> np.ndarray:
    """Return UTC day-of-week values for Unix-second timestamps.

    Monday is 0 and Sunday is 6.
    """
    # Unix epoch 1970-01-01 is Thursday. With Monday=0, Thursday=3.
    return ((seconds // 86400) + 3) % 7


def _is_work_hour_from_seconds(
    seconds: np.ndarray,
    day_of_week: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a UTC work-hour mask for Unix-second timestamps."""
    seconds_in_day = seconds % 86400
    hour = seconds_in_day // 3600
    if day_of_week is None:
        day_of_week = _day_of_week_from_seconds(seconds)
    return (hour >= 9) & (hour < 18) & (day_of_week < 5)


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {'0', 'false', 'no', 'off', ''}


def _dataset_info_columns() -> Tuple[str, ...]:
    """Columns whose min/max values should be logged for hidden datasets."""
    raw = os.environ.get('DATASET_INFO_COLUMNS', 'timestamp')
    return tuple(col.strip() for col in raw.split(',') if col.strip())


def _to_optional_int(value: Any) -> Optional[int]:
    """Convert Arrow/Python scalar values to ``int`` when possible."""
    if value is None:
        return None
    if hasattr(value, 'as_py'):
        value = value.as_py()
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _merge_min_max(
    cur_min: Optional[int],
    cur_max: Optional[int],
    new_min: Optional[int],
    new_max: Optional[int],
) -> Tuple[Optional[int], Optional[int]]:
    """Merge two optional integer min/max pairs."""
    if new_min is None or new_max is None:
        return cur_min, cur_max
    if cur_min is None or cur_max is None:
        return new_min, new_max
    return min(cur_min, new_min), max(cur_max, new_max)


def _format_unix_seconds(value: Optional[int]) -> str:
    """Format Unix seconds as both raw integer and UTC datetime."""
    if value is None:
        return 'N/A'
    try:
        dt = datetime.fromtimestamp(value, tz=timezone.utc)
        return f"{value} ({dt:%Y-%m-%d %H:%M:%S UTC})"
    except (OverflowError, OSError, ValueError):
        return str(value)


def _row_groups_by_file(
    rg_info: List[Tuple[str, int, int]],
) -> Dict[str, List[int]]:
    """Group row-group indices by parquet file path."""
    grouped: Dict[str, List[int]] = {}
    for file_path, rg_idx, _ in rg_info:
        grouped.setdefault(file_path, []).append(rg_idx)
    return grouped


def _metadata_min_max(
    rg_info: List[Tuple[str, int, int]],
    column_name: str,
) -> Tuple[Optional[int], Optional[int], str]:
    """Get column min/max from Parquet footer statistics when complete."""
    if not rg_info:
        return None, None, 'empty'

    min_value: Optional[int] = None
    max_value: Optional[int] = None
    for file_path, row_groups in _row_groups_by_file(rg_info).items():
        pf = pq.ParquetFile(file_path)
        schema_names = pf.schema_arrow.names
        if column_name not in schema_names:
            return None, None, 'missing'
        col_idx = schema_names.index(column_name)
        for rg_idx in row_groups:
            col_meta = pf.metadata.row_group(rg_idx).column(col_idx)
            stats = col_meta.statistics
            if stats is None or not stats.has_min_max:
                return min_value, max_value, 'incomplete_metadata'
            rg_min = _to_optional_int(stats.min)
            rg_max = _to_optional_int(stats.max)
            if rg_min is None or rg_max is None:
                return min_value, max_value, 'incomplete_metadata'
            min_value, max_value = _merge_min_max(
                min_value, max_value, rg_min, rg_max)

    return min_value, max_value, 'metadata'


def _scanned_min_max(
    rg_info: List[Tuple[str, int, int]],
    column_name: str,
) -> Tuple[Optional[int], Optional[int], str]:
    """Read only one scalar column and compute min/max as a fallback."""
    if not rg_info:
        return None, None, 'empty'

    min_value: Optional[int] = None
    max_value: Optional[int] = None
    for file_path, row_groups in _row_groups_by_file(rg_info).items():
        pf = pq.ParquetFile(file_path)
        if column_name not in pf.schema_arrow.names:
            return None, None, 'missing'
        for batch in pf.iter_batches(
            batch_size=1_000_000,
            row_groups=row_groups,
            columns=[column_name],
            use_threads=True,
        ):
            summary = pc.min_max(batch.column(0)).as_py()
            batch_min = _to_optional_int(summary.get('min'))
            batch_max = _to_optional_int(summary.get('max'))
            min_value, max_value = _merge_min_max(
                min_value, max_value, batch_min, batch_max)

    return min_value, max_value, 'scan'


def _column_min_max(
    rg_info: List[Tuple[str, int, int]],
    column_name: str,
) -> Tuple[Optional[int], Optional[int], str]:
    """Return ``(min, max, source)`` for one Parquet scalar column."""
    min_value, max_value, source = _metadata_min_max(rg_info, column_name)
    if source in {'metadata', 'missing', 'empty'}:
        return min_value, max_value, source

    if _env_flag('DATASET_INFO_SCAN_FALLBACK', default=False):
        return _scanned_min_max(rg_info, column_name)
    return min_value, max_value, source


def log_parquet_dataset_info(
    split_name: str,
    rg_info: List[Tuple[str, int, int]],
    columns: Optional[Tuple[str, ...]] = None,
) -> None:
    """Log aggregate information for hidden parquet datasets.

    The function is intentionally aggregate-only: it does not print raw rows,
    user ids, item ids, or feature values. By default it logs only the
    ``timestamp`` min/max. Add columns with ``DATASET_INFO_COLUMNS`` if needed,
    for example ``DATASET_INFO_COLUMNS=timestamp,label_time``.
    """
    if columns is None:
        columns = _dataset_info_columns()

    num_rows = sum(n for _, _, n in rg_info)
    num_files = len({f for f, _, _ in rg_info})
    logging.info(
        "Dataset info [%s]: files=%d, row_groups=%d, rows=%d",
        split_name, num_files, len(rg_info), num_rows)

    for column_name in columns:
        min_value, max_value, source = _column_min_max(rg_info, column_name)
        if source == 'missing':
            logging.info(
                "Dataset info [%s]: column=%s not found",
                split_name, column_name)
        elif min_value is None or max_value is None:
            logging.info(
                "Dataset info [%s]: column=%s min/max unavailable "
                "(source=%s; set DATASET_INFO_SCAN_FALLBACK=1 to scan the "
                "single column if Parquet metadata has no statistics)",
                split_name, column_name, source)
        else:
            logging.info(
                "Dataset info [%s]: column=%s min=%s, max=%s, source=%s",
                split_name,
                column_name,
                _format_unix_seconds(min_value),
                _format_unix_seconds(max_value),
                source,
            )


def _log_schema_ts_fids(
    schema_path: str,
    ts_fids: Dict[str, Optional[int]],
) -> None:
    """Log sequence timestamp fid settings parsed from schema.json once."""
    abs_schema_path = os.path.abspath(schema_path)
    if abs_schema_path in _LOGGED_SCHEMA_TS_FID_PATHS:
        return
    _LOGGED_SCHEMA_TS_FID_PATHS.add(abs_schema_path)

    expected_domains = ('seq_a', 'seq_b', 'seq_c', 'seq_d')
    parts = [
        f"{domain}.ts_fid={ts_fids.get(domain, 'MISSING')}"
        for domain in expected_domains
    ]
    logging.info(
        "Schema seq ts_fid from %s: %s",
        schema_path,
        ", ".join(parts),
    )


def _build_exposure_time_dense_features(
    timestamps: "npt.NDArray[np.int64]",
) -> "npt.NDArray[np.float32]":
    """Build UTC exposure-time dense features from sample-level timestamp.

    Output columns:
      minute_of_day sin/cos, day_of_week sin/cos, is_weekend, is_work_hour.
    ``label_time`` is intentionally not used.
    """
    seconds = timestamps.astype(np.int64, copy=False)
    minute_of_day = _minute_of_day_from_seconds(seconds)
    day_of_week = _day_of_week_from_seconds(seconds)

    minute_angle = 2.0 * np.pi * minute_of_day / 1440.0
    dow_angle = 2.0 * np.pi * day_of_week / 7.0
    is_weekend = (day_of_week >= 5).astype(np.float32)
    is_work_hour = _is_work_hour_from_seconds(
        seconds, day_of_week).astype(np.float32)

    return np.stack(
        [
            np.sin(minute_angle),
            np.cos(minute_angle),
            np.sin(dow_angle),
            np.cos(dow_angle),
            is_weekend,
            is_work_hour,
        ],
        axis=1,
    ).astype(np.float32)


def _fill_seq_time_history_dense_features(
    arrow_col: "pa.ListArray",
    timestamps: "npt.NDArray[np.int64]",
    out: "npt.NDArray[np.float32]",
) -> None:
    """Fill exposure-anchored activity features from one sequence ts column.

    The computation uses the full raw timestamp list for each row instead of
    the truncated sequence length used by the sequence encoder. Only events
    with ``0 <= exposure_ts - event_ts`` contribute.
    """
    offsets = arrow_col.offsets.to_numpy()
    raw_values = arrow_col.values
    if raw_values.null_count:
        raw_values = pc.fill_null(raw_values, 0)
    values = raw_values.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

    out[:] = 0.0
    has_idx = 0
    len_idx = 1
    count_offset = 2
    n_windows = len(SEQ_TIME_WINDOW_SECONDS)
    decay_offset = count_offset + n_windows
    match_offset = decay_offset + len(SEQ_TIME_DECAY_TAU_SECONDS)

    for i in range(timestamps.shape[0]):
        start = int(offsets[i])
        end = int(offsets[i + 1])
        if end <= start:
            continue

        seq_ts = values[start:end]
        valid = seq_ts > 0
        if not valid.any():
            continue

        valid_ts = seq_ts[valid]
        deltas = int(timestamps[i]) - valid_ts
        non_future = deltas >= 0
        deltas = deltas[non_future]
        if deltas.size == 0:
            continue
        valid_ts = valid_ts[non_future]

        out[i, has_idx] = 1.0
        out[i, len_idx] = np.float32(np.log1p(deltas.size))

        counts = (deltas[:, None] <= SEQ_TIME_WINDOW_SECONDS).sum(axis=0)
        out[i, count_offset:count_offset + n_windows] = (
            np.log1p(counts).astype(np.float32)
        )

        deltas_f = deltas.astype(np.float32, copy=False)
        for j, tau in enumerate(SEQ_TIME_DECAY_TAU_SECONDS):
            decay_sum = np.exp(-deltas_f / tau).sum(dtype=np.float32)
            out[i, decay_offset + j] = np.log1p(decay_sum)

        weights = np.exp(
            -deltas_f / SEQ_TIME_PROFILE_TAU_SECONDS
        ).astype(np.float32, copy=False)
        weight_sum = weights.sum(dtype=np.float32)
        if weight_sum <= 0:
            continue

        valid_ts = valid_ts.astype(np.int64, copy=False)
        hist_minute_of_day = _minute_of_day_from_seconds(valid_ts)
        hist_minute_angle = 2.0 * np.pi * hist_minute_of_day / 1440.0
        hist_day_sin = np.sin(hist_minute_angle).astype(np.float32)
        hist_day_cos = np.cos(hist_minute_angle).astype(np.float32)
        hist_day_sin_mean = (
            weights * hist_day_sin).sum(dtype=np.float32) / weight_sum
        hist_day_cos_mean = (
            weights * hist_day_cos).sum(dtype=np.float32) / weight_sum

        cur_minute_of_day = int((int(timestamps[i]) % 86400) // 60)
        cur_minute_angle = 2.0 * np.pi * cur_minute_of_day / 1440.0
        cur_day_sin = np.float32(np.sin(cur_minute_angle))
        cur_day_cos = np.float32(np.cos(cur_minute_angle))
        day_phase_match = (
            cur_day_sin * hist_day_sin_mean
            + cur_day_cos * hist_day_cos_mean
        )
        hist_day_concentration = np.float32(np.sqrt(
            hist_day_sin_mean * hist_day_sin_mean
            + hist_day_cos_mean * hist_day_cos_mean
        ))

        hist_dow = _day_of_week_from_seconds(valid_ts)
        hist_weekend = (hist_dow >= 5).astype(np.float32)
        hist_work_hour = _is_work_hour_from_seconds(
            valid_ts, hist_dow).astype(np.float32)
        hist_weekend_ratio = (
            weights * hist_weekend).sum(dtype=np.float32) / weight_sum
        hist_work_hour_ratio = (
            weights * hist_work_hour).sum(dtype=np.float32) / weight_sum

        out[i, match_offset:match_offset + 4] = np.array(
            [
                day_phase_match,
                hist_day_concentration,
                hist_weekend_ratio,
                hist_work_hour_ratio,
            ],
            dtype=np.float32,
        )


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
        dataset_info_name: str = 'dataset',
        log_dataset_info: Optional[bool] = None,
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
            dataset_info_name: split/name used in aggregate dataset-info logs
                when ``log_dataset_info`` is enabled.
            log_dataset_info: if True, log aggregate dataset metadata for this
                Dataset instance. ``None`` follows ``LOG_DATASET_INFO``.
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
        self.exposure_time_dense_dim = EXPOSURE_TIME_DENSE_DIM
        self.seq_time_history_dim_per_domain = SEQ_TIME_HISTORY_DIM_PER_DOMAIN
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
        if log_dataset_info is None:
            log_dataset_info = _env_flag('LOG_DATASET_INFO', default=True)
        if log_dataset_info:
            log_parquet_dataset_info(dataset_info_name, self._rg_list)

        # Load schema.json.
        self._load_schema(schema_path, seq_max_lens or {})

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
        self._buf_seq_ts = {}
        self._buf_seq_td = {}
        self._buf_seq_lens = {}
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            n_feats = len(self.sideinfo_fids[domain])
            self._buf_seq[domain] = np.zeros((B, n_feats, max_len), dtype=np.int64)
            self._buf_seq_tb[domain] = np.zeros((B, max_len), dtype=np.int64)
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
        self.exposure_time_feature_offset = self.user_dense_schema.total_dim
        self.user_dense_schema.add(
            EXPOSURE_TIME_FEATURE_ID, self.exposure_time_dense_dim)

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
        self._seq_time_history_offsets: Dict[str, int] = {}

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

            self._seq_time_history_offsets[domain] = self.user_dense_schema.total_dim
            seq_feature_id = SEQ_TIME_HISTORY_FEATURE_ID_BASE - len(
                self._seq_time_history_offsets) + 1
            self.user_dense_schema.add(
                seq_feature_id, self.seq_time_history_dim_per_domain)

        _log_schema_ts_fids(schema_path, self.ts_fids)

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
        exposure_end = self.exposure_time_feature_offset + self.exposure_time_dense_dim
        user_dense[:, self.exposure_time_feature_offset:exposure_end] = (
            _build_exposure_time_dense_features(timestamps)
        )

        result = {
            'user_int_feats': torch.from_numpy(user_int.copy()),
            'item_int_feats': torch.from_numpy(item_int.copy()),
            'item_dense_feats': torch.zeros(B, 0, dtype=torch.float32),
            'label': torch.from_numpy(labels),
            '_seq_domains': self.seq_domains,
        }
        if self.include_metadata:
            result['timestamp'] = torch.from_numpy(timestamps)
            result['user_id'] = user_ids

        # ---- Sequence features: fused padding directly into the 3D buffer ----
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
            time_bucket[:] = 0
            if ts_ci is not None:
                ts_col = batch.column(ts_ci)
                history_offset = self._seq_time_history_offsets[domain]
                history_end = history_offset + self.seq_time_history_dim_per_domain
                _fill_seq_time_history_dense_features(
                    ts_col,
                    timestamps,
                    user_dense[:, history_offset:history_end],
                )

                ts_padded = self._buf_seq_ts[domain][:B]
                self._fill_varlen_int_column(ts_col, ts_padded)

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
                time_bucket[ts_padded == 0] = 0

            result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())

        result['user_dense_feats'] = torch.from_numpy(user_dense.copy())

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

    if _env_flag('LOG_DATASET_INFO', default=True):
        info_columns = _dataset_info_columns()
        log_parquet_dataset_info('all', rg_info, info_columns)
        log_parquet_dataset_info('train', rg_info[:n_train_rgs], info_columns)
        log_parquet_dataset_info('valid', rg_info[n_train_rgs:], info_columns)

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
        log_dataset_info=False,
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
        log_dataset_info=False,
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
