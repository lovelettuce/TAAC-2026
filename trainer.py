"""PCVRHyFormer pointwise trainer (binary-classification, AUC-monitored).

Despite the historical "Ranking" suffix in the class name, the training loop
uses pointwise BCE / Focal loss and evaluates Binary AUC + binary logloss.
"""

import os
import glob
import shutil
import logging
from contextlib import nullcontext
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from utils import sigmoid_focal_loss, EarlyStopping
from model import ModelInput


class PCVRHyFormerRankingTrainer:
    """PCVRHyFormer trainer for pointwise binary classification.

    Uses PCVR data layout:
    - user_int_feats, user_dense_feats
    - item_int_feats, item_dense_feats
    - seq_a, seq_b, seq_c, seq_d (each with *_len companion)
    - label (binary)

    Loss: BCEWithLogitsLoss or Focal Loss.
    Metrics: BinaryAUROC + binary logloss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        loss_type: str = 'bce',
        neg_keep_prob: float = 1.0,
        focal_alpha: float = 0.1,
        focal_gamma: float = 2.0,
        sparse_lr: float = 0.05,
        sparse_weight_decay: float = 0.0,
        reinit_sparse_after_epoch: int = 1,
        reinit_cardinality_threshold: int = 0,
        ckpt_params: Optional[Dict[str, Any]] = None,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        eval_every_n_steps: int = 0,
        train_config: Optional[Dict[str, Any]] = None,
        log_every_n_steps: int = 20,
        grad_clip_norm: float = 1.0,
        grad_clip_every_n_steps: int = 1,
        empty_cache_after_eval: bool = False,
        use_amp: bool = False,
        amp_dtype: str = 'fp16',
    ) -> None:
        self.model: nn.Module = model
        self.train_loader: DataLoader = train_loader
        self.valid_loader: DataLoader = valid_loader
        self.writer = writer
        # schema_path is copied alongside every checkpoint so that infer.py can
        # rebuild the exact same feature schema the model was trained with.
        self.schema_path: Optional[str] = schema_path
        # ns_groups_path is optional; copied next to schema.json when provided
        # and points at an existing file. Keeping the JSON inside the ckpt dir
        # makes the checkpoint self-contained for evaluation environments that
        # do not ship ns_groups.json separately.
        self.ns_groups_path: Optional[str] = ns_groups_path

        # Dual optimizer: Adagrad for sparse Embeddings, AdamW for dense params.
        self.sparse_optimizer: Optional[torch.optim.Optimizer]
        if hasattr(model, 'get_sparse_params'):
            sparse_params = model.get_sparse_params()
            dense_params = model.get_dense_params()
            sparse_param_count = sum(p.numel() for p in sparse_params)
            dense_param_count = sum(p.numel() for p in dense_params)
            logging.info(f"Sparse params: {len(sparse_params)} tensors, {sparse_param_count:,} parameters (Adagrad lr={sparse_lr})")
            logging.info(f"Dense params: {len(dense_params)} tensors, {dense_param_count:,} parameters (AdamW lr={lr})")
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay
            )
            self.dense_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                dense_params, lr=lr, betas=(0.9, 0.98)
            )
        else:
            self.sparse_optimizer = None
            self.dense_optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, betas=(0.9, 0.98)
            )

        self.num_epochs: int = num_epochs
        self.device: str = device
        self.save_dir: str = save_dir
        self.early_stopping: EarlyStopping = early_stopping
        self.loss_type: str = loss_type
        self.neg_keep_prob: float = float(neg_keep_prob)
        if not 0.0 < self.neg_keep_prob <= 1.0:
            raise ValueError(
                f"neg_keep_prob must be in (0, 1], got {self.neg_keep_prob}")
        self.focal_alpha: float = focal_alpha
        self.focal_gamma: float = focal_gamma
        self.reinit_sparse_after_epoch: int = reinit_sparse_after_epoch
        self.reinit_cardinality_threshold: int = reinit_cardinality_threshold
        self.sparse_lr: float = sparse_lr
        self.sparse_weight_decay: float = sparse_weight_decay
        self.ckpt_params: Dict[str, Any] = ckpt_params or {}
        self.eval_every_n_steps: int = eval_every_n_steps
        self.train_config: Optional[Dict[str, Any]] = train_config
        self.log_every_n_steps: int = max(1, int(log_every_n_steps))
        self.grad_clip_norm: float = float(grad_clip_norm)
        self.grad_clip_every_n_steps: int = max(1, int(grad_clip_every_n_steps))
        self.empty_cache_after_eval: bool = empty_cache_after_eval
        self.use_amp: bool = (
            bool(use_amp)
            and torch.cuda.is_available()
            and str(device).startswith('cuda')
        )
        self.amp_dtype = torch.bfloat16 if amp_dtype == 'bf16' else torch.float16
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.use_amp and self.amp_dtype == torch.float16
        )
        self.grad_clip_params = [p for p in self.model.parameters() if p.requires_grad]

        logging.info(f"PCVRHyFormerRankingTrainer loss_type={loss_type}, "
                     f"neg_keep_prob={self.neg_keep_prob}, "
                     f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}, "
                     f"reinit_sparse_after_epoch={reinit_sparse_after_epoch}")
        logging.info(
            f"Trainer speed options: amp={self.use_amp}, amp_dtype={amp_dtype}, "
            f"log_every_n_steps={self.log_every_n_steps}, "
            f"grad_clip_norm={self.grad_clip_norm}, "
            f"grad_clip_every_n_steps={self.grad_clip_every_n_steps}, "
            f"empty_cache_after_eval={self.empty_cache_after_eval}")

    def _get_recent_gate_stats(self) -> Optional[Dict[str, float]]:
        """Return scalar diagnostics from the latest recent-count gate pass."""
        gate_tensors = getattr(self.model, 'recent_gate_stats', None)
        if not gate_tensors:
            return None

        gate = gate_tensors.get('gate')
        gate_delta = gate_tensors.get('gate_delta')
        recent_ctx = gate_tensors.get('recent_ctx')
        active_slots = gate_tensors.get('active_slots')
        bucket_ids = gate_tensors.get('bucket_ids')
        if gate is None or gate_delta is None or active_slots is None:
            return None

        gate_f = gate.float()
        delta_f = gate_delta.float()
        active_f = active_slots.float()
        stats = {
            'gate_mean': gate_f.mean().item(),
            'gate_std': gate_f.std(unbiased=False).item(),
            'gate_min': gate_f.min().item(),
            'gate_max': gate_f.max().item(),
            'delta_abs_mean': delta_f.abs().mean().item(),
            'active_slot_rate': active_f.mean().item(),
            'active_slot_count': active_f.sum(dim=1).mean().item(),
        }
        if recent_ctx is not None:
            stats['ctx_norm_mean'] = recent_ctx.float().norm(dim=-1).mean().item()
        if bucket_ids is not None:
            nonzero_bucket = bucket_ids[bucket_ids > 0].float()
            stats['bucket_nonzero_mean'] = (
                nonzero_bucket.mean().item()
                if nonzero_bucket.numel() > 0
                else 0.0
            )
        return stats

    def _build_step_dir_name(self, global_step: int, is_best: bool = False) -> str:
        """Build a checkpoint sub-directory name such as
        ``global_step2500.layer=2.head=4.hidden=64[.best_model]``.
        """
        parts = [f"global_step{global_step}"]
        for key in ("layer", "head", "hidden"):
            if key in self.ckpt_params:
                parts.append(f"{key}={self.ckpt_params[key]}")
        name = ".".join(parts)
        if is_best:
            name += ".best_model"
        return name

    def _write_sidecar_files(self, ckpt_dir: str) -> None:
        """Write sidecar files next to a ``model.pt``.

        Currently persists up to three files, all overwritten on every call:

        - ``schema.json`` (copied from ``self.schema_path``): feature layout
          metadata needed to rebuild the Parquet dataset.
        - ``ns_groups.json`` (copied from ``self.ns_groups_path`` when set
          and the file exists): NS-token grouping used to construct the
          tokenizer. Making a per-ckpt copy lets evaluation environments
          consume the checkpoint without having to ship the original
          project-level ``ns_groups.json``.
        - ``train_config.json`` (serialized from ``self.train_config``):
          full set of training-time hyperparameters. When ``ns_groups.json``
          is copied into ``ckpt_dir``, the ``ns_groups_json`` field is
          rewritten to the bare filename so that ``infer.py`` resolves it
          against ``ckpt_dir`` rather than the original absolute path on
          the training machine.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)

        ns_groups_copied = False
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
            ns_groups_copied = True

        if self.train_config:
            import json
            cfg_to_dump = self.train_config
            if ns_groups_copied:
                # Override the stored path to a filename relative to ckpt_dir;
                # infer.py already falls back to `<ckpt_dir>/<basename>` when
                # the recorded path is not absolute, which keeps the ckpt
                # portable across hosts.
                cfg_to_dump = dict(self.train_config)
                cfg_to_dump['ns_groups_json'] = os.path.basename(
                    self.ns_groups_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w') as f:
                json.dump(cfg_to_dump, f, indent=2)

    def _save_step_checkpoint(
        self,
        global_step: int,
        is_best: bool = False,
        skip_model_file: bool = False,
    ) -> str:
        """Save ``model.pt`` plus sidecar files under a ``global_step`` sub-dir.

        Args:
            global_step: current global step used to name the directory.
            is_best: whether this is a new-best checkpoint.
            skip_model_file: if True, skip writing ``model.pt`` (because the
                caller, e.g. EarlyStopping, has already persisted it to the
                same path). Sidecar files are still (re)written.

        Returns:
            The absolute path of the checkpoint directory.
        """
        dir_name = self._build_step_dir_name(global_step, is_best=is_best)
        ckpt_dir = os.path.join(self.save_dir, dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        if not skip_model_file:
            torch.save(self.model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        self._write_sidecar_files(ckpt_dir)
        logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        return ckpt_dir

    def _remove_old_best_dirs(self) -> None:
        """Delete stale ``*.best_model`` directories so that only the latest
        best checkpoint is kept on disk.
        """
        pattern = os.path.join(self.save_dir, "global_step*.best_model")
        for old_dir in glob.glob(pattern):
            shutil.rmtree(old_dir)
            logging.info(f"Removed old best_model dir: {old_dir}")

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in ``batch`` to ``self.device`` (``non_blocking=True``,
        to cooperate with ``pin_memory``). Non-tensor values pass through.
        """
        device_batch: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device, non_blocking=True)
            else:
                device_batch[k] = v
        return device_batch

    def _autocast_context(self):
        """Return the CUDA autocast context used for train/eval forward passes."""
        if self.use_amp:
            return torch.cuda.amp.autocast(dtype=self.amp_dtype)
        return nullcontext()

    def _handle_validation_result(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
    ) -> None:
        """Persist a new-best checkpoint atomically.

        Flow (ordered to avoid leaving empty sidecar-only directories on disk):

        1. Decide whether ``val_auc`` is *likely* to beat the current best
           using the same threshold as ``EarlyStopping._is_not_improved``,
           so our pre-cleanup and EarlyStopping's internal save decision
           stay in sync.
        2. If unlikely, short-circuit: do nothing on disk. We must NOT
           touch ``self.early_stopping.checkpoint_path`` or call
           ``_write_sidecar_files`` because the target directory may not
           exist yet (sidecar-only dirs would otherwise be created here,
           producing checkpoints with missing ``model.pt``).
        3. If likely, point ``EarlyStopping`` at the canonical
           ``global_stepN.best_model/model.pt`` path, remove any stale
           ``*.best_model`` dirs, then run ``EarlyStopping`` (which writes
           ``model.pt`` when it actually confirms a new best).
        4. Only after ``EarlyStopping`` has confirmed a new best
           (``best_score != old_best``) do we write the sidecar files into
           the freshly-created directory; this is guarded so that a
           razor-close score that tripped ``is_likely_new_best`` but not
           ``EarlyStopping``'s own gate does not create a stray dir.
        """
        old_best = self.early_stopping.best_score
        is_likely_new_best = (
            old_best is None
            or val_auc > old_best + self.early_stopping.delta
        )
        if not is_likely_new_best:
            # No new best anticipated: leave disk untouched. The previous
            # best_model dir (with its model.pt + sidecars) remains valid.
            self.early_stopping(val_auc, self.model, {
                "best_val_AUC": val_auc,
                "best_val_logloss": val_logloss,
            })
            return

        # Point EarlyStopping at the canonical best-model location for this
        # step. Only done on the likely-new-best branch so that a skipped
        # save never leaks the unused path into EarlyStopping state.
        best_dir = os.path.join(
            self.save_dir,
            self._build_step_dir_name(total_step, is_best=True),
        )
        self.early_stopping.checkpoint_path = os.path.join(best_dir, "model.pt")

        # Remove stale best dirs first so EarlyStopping's write is the only
        # I/O needed when a new best is confirmed.
        self._remove_old_best_dirs()

        self.early_stopping(val_auc, self.model, {
            "best_val_AUC": val_auc,
            "best_val_logloss": val_logloss,
        })

        # Write sidecar files only when EarlyStopping actually confirmed a
        # new best and wrote model.pt. If the score tripped our heuristic
        # but EarlyStopping internally declined to save, skip to avoid
        # creating an empty (sidecar-only) checkpoint directory.
        if self.early_stopping.best_score != old_best and os.path.exists(
            self.early_stopping.checkpoint_path
        ):
            self._save_step_checkpoint(
                total_step, is_best=True, skip_model_file=True)

    def train(self) -> None:
        """Main training loop: iterates over epochs, performs step-level and
        epoch-level validation, triggers EarlyStopping and the periodic sparse
        re-initialization strategy.
        """
        print("Start training (PCVRHyFormer)")
        self.model.train()
        total_step = 0

        for epoch in range(1, self.num_epochs + 1):
            train_pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                              dynamic_ncols=True)
            loss_sum: Optional[torch.Tensor] = None
            log_loss_sum: Optional[torch.Tensor] = None
            log_loss_count = 0
            step_count = 0

            for step, batch in train_pbar:
                next_step = total_step + 1
                loss_tensor = self._train_step(batch, next_step)
                total_step = next_step
                step_count += 1
                if loss_sum is None:
                    loss_sum = loss_tensor.new_zeros(())
                    log_loss_sum = loss_tensor.new_zeros(())
                loss_sum = loss_sum + loss_tensor
                log_loss_sum = log_loss_sum + loss_tensor
                log_loss_count += 1

                if total_step % self.log_every_n_steps == 0:
                    loss_value = (log_loss_sum / log_loss_count).item()
                    if self.writer:
                        self.writer.add_scalar('Loss/train', loss_value, total_step)
                    postfix = {"loss": f"{loss_value:.4f}"}
                    recent_stats = self._get_recent_gate_stats()
                    if recent_stats:
                        postfix["rgate"] = f"{recent_stats['gate_mean']:.4f}"
                        postfix["ractive"] = f"{recent_stats['active_slot_count']:.2f}"
                        logging.info(
                            "RecentCountGate "
                            f"step={total_step} "
                            f"gate_mean={recent_stats['gate_mean']:.6f} "
                            f"gate_std={recent_stats['gate_std']:.6f} "
                            f"gate_min={recent_stats['gate_min']:.6f} "
                            f"gate_max={recent_stats['gate_max']:.6f} "
                            f"delta_abs_mean={recent_stats['delta_abs_mean']:.6f} "
                            f"active_slot_rate={recent_stats['active_slot_rate']:.6f} "
                            f"active_slot_count={recent_stats['active_slot_count']:.6f} "
                            f"ctx_norm_mean={recent_stats.get('ctx_norm_mean', 0.0):.6f} "
                            f"bucket_nonzero_mean={recent_stats.get('bucket_nonzero_mean', 0.0):.6f}"
                        )
                        if self.writer:
                            for name, value in recent_stats.items():
                                self.writer.add_scalar(
                                    f"RecentCountGate/{name}",
                                    value,
                                    total_step,
                                )
                    train_pbar.set_postfix(postfix)
                    log_loss_sum = loss_tensor.new_zeros(())
                    log_loss_count = 0

                # Step-level validation (only when eval_every_n_steps > 0).
                if self.eval_every_n_steps > 0 and total_step % self.eval_every_n_steps == 0:
                    logging.info(f"Evaluating at step {total_step}")
                    val_auc, val_logloss = self.evaluate(epoch=epoch)
                    self.model.train()
                    if self.empty_cache_after_eval and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    logging.info(f"Step {total_step} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")

                    if self.writer:
                        self.writer.add_scalar('AUC/valid', val_auc, total_step)
                        self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

                    self._handle_validation_result(total_step, val_auc, val_logloss)

                    if self.early_stopping.early_stop:
                        logging.info(f"Early stopping at step {total_step}")
                        return

            avg_loss = (loss_sum / max(1, step_count)).item() if loss_sum is not None else float('nan')
            logging.info(f"Epoch {epoch}, Average Loss: {avg_loss}")

            val_auc, val_logloss = self.evaluate(epoch=epoch)
            self.model.train()
            if self.empty_cache_after_eval and torch.cuda.is_available():
                torch.cuda.empty_cache()

            logging.info(f"Epoch {epoch} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")

            if self.writer:
                self.writer.add_scalar('AUC/valid', val_auc, total_step)
                self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

            self._handle_validation_result(total_step, val_auc, val_logloss)

            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

            # After the configured epoch, reinitialize high-cardinality sparse
            # params (Embeddings) as a form of cold restart to reduce overfit.
            # Reference: KuaiShou Tech., "MultiEpoch: Reusing Training Data
            # for Click-Through Rate Prediction",
            # https://arxiv.org/pdf/2305.19531
            if epoch >= self.reinit_sparse_after_epoch and self.sparse_optimizer is not None:
                if self.reinit_cardinality_threshold <= 0:
                    logging.info("Skipping sparse optimizer rebuild because "
                                 "reinit_cardinality_threshold<=0")
                    continue

                # Snapshot Adagrad state per parameter via data_ptr, so state
                # of low-cardinality embeddings can be preserved across rebuild.
                old_state: Dict[int, Any] = {}
                for group in self.sparse_optimizer.param_groups:
                    for p in group['params']:
                        if p in self.sparse_optimizer.state:
                            old_state[p.data_ptr()] = self.sparse_optimizer.state[p]

                reinit_ptrs = self.model.reinit_high_cardinality_params(self.reinit_cardinality_threshold)
                if not reinit_ptrs:
                    logging.info("Skipping sparse optimizer rebuild because no "
                                 "Embedding parameters were re-initialized")
                    continue

                sparse_params = self.model.get_sparse_params()
                self.sparse_optimizer = torch.optim.Adagrad(
                    sparse_params, lr=self.sparse_lr, weight_decay=self.sparse_weight_decay
                )
                # Restore optimizer state for low-cardinality embeddings only.
                restored = 0
                for p in sparse_params:
                    if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                        self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
                        restored += 1
                logging.info(f"Rebuilt Adagrad optimizer after epoch {epoch}, "
                             f"restored optimizer state for {restored} low-cardinality params")

    def _make_model_input(self, device_batch: Dict[str, Any]) -> ModelInput:
        """Construct a ``ModelInput`` NamedTuple from a device_batch dict."""
        seq_domains = device_batch['_seq_domains']
        seq_data: Dict[str, torch.Tensor] = {}
        seq_lens: Dict[str, torch.Tensor] = {}
        seq_time_buckets: Dict[str, torch.Tensor] = {}
        seq_hist_hours: Dict[str, torch.Tensor] = {}
        seq_hist_weekdays: Dict[str, torch.Tensor] = {}
        B0 = device_batch['user_int_feats'].shape[0]
        recent_count_buckets = device_batch.get(
            'recent_count_buckets',
            torch.zeros(B0, 0, 0, dtype=torch.long, device=self.device),
        )
        for domain in seq_domains:
            seq_data[domain] = device_batch[domain]
            seq_lens[domain] = device_batch[f'{domain}_len']
            B = device_batch[domain].shape[0]
            L = device_batch[domain].shape[2]
            seq_time_buckets[domain] = device_batch.get(
                f'{domain}_time_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
            seq_hist_hours[domain] = device_batch.get(
                f'{domain}_hist_hour',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
            seq_hist_weekdays[domain] = device_batch.get(
                f'{domain}_hist_weekday',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
        return ModelInput(
            user_int_feats=device_batch['user_int_feats'],
            item_int_feats=device_batch['item_int_feats'],
            user_dense_feats=device_batch['user_dense_feats'],
            item_dense_feats=device_batch['item_dense_feats'],
            seq_data=seq_data,
            seq_lens=seq_lens,
            seq_time_buckets=seq_time_buckets,
            seq_hist_hours=seq_hist_hours,
            seq_hist_weekdays=seq_hist_weekdays,
            recent_count_buckets=recent_count_buckets,
        )

    def _train_step(self, batch: Dict[str, Any], total_step: int) -> torch.Tensor:
        """Run a single training step and return a detached scalar loss tensor."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label'].float()

        self.dense_optimizer.zero_grad(set_to_none=True)
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad(set_to_none=True)

        model_input = self._make_model_input(device_batch)
        with self._autocast_context():
            logits = self.model(model_input)  # (B, 1)
            logits = logits.squeeze(-1).float()  # (B,)

            if self.loss_type == 'focal':
                loss = sigmoid_focal_loss(
                    logits, label, alpha=self.focal_alpha, gamma=self.focal_gamma)
            elif self.neg_keep_prob < 1.0:
                bce = F.binary_cross_entropy_with_logits(
                    logits, label, reduction='none')
                weights = torch.ones_like(label)
                weights = torch.where(
                    label > 0.5, weights, weights / self.neg_keep_prob)
                loss = (bce * weights).sum() / weights.sum().clamp_min(1.0)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, label)

        do_clip = (
            self.grad_clip_norm > 0
            and total_step % self.grad_clip_every_n_steps == 0
        )

        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            if do_clip:
                self.scaler.unscale_(self.dense_optimizer)
                if self.sparse_optimizer is not None:
                    self.scaler.unscale_(self.sparse_optimizer)
                # foreach=False: avoids a PyTorch _foreach_norm CUDA kernel bug
                # observed with certain tensor shapes in this project.
                torch.nn.utils.clip_grad_norm_(
                    self.grad_clip_params, max_norm=self.grad_clip_norm, foreach=False)
            self.scaler.step(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.step(self.sparse_optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if do_clip:
                torch.nn.utils.clip_grad_norm_(
                    self.grad_clip_params, max_norm=self.grad_clip_norm, foreach=False)

            self.dense_optimizer.step()
            if self.sparse_optimizer is not None:
                self.sparse_optimizer.step()

        return loss.detach()

    def evaluate(self, epoch: Optional[int] = None) -> Tuple[float, float]:
        """Run validation over ``self.valid_loader`` and return ``(AUC, logloss)``.

        NaN predictions (which can arise from exploding gradients) are filtered
        out before computing both metrics.
        """
        print("Start Evaluation (PCVRHyFormer) - validation")
        self.model.eval()
        if not epoch:
            epoch = -1

        pbar = tqdm(enumerate(self.valid_loader), total=len(self.valid_loader))

        all_logits_list = []
        all_labels_list = []

        with torch.inference_mode():
            for step, batch in pbar:
                logits, labels = self._evaluate_step(batch)
                all_logits_list.append(logits.detach().cpu())
                all_labels_list.append(labels.detach().cpu())

        all_logits = torch.cat(all_logits_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0).long()

        # Binary AUC via sklearn.
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()

        # Filter NaN predictions (may appear if gradients explode).
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            n_nan = int(nan_mask.sum())
            logging.warning(f"[Evaluate] {n_nan}/{len(probs)} predictions are NaN, filtering them out")
            valid_mask = ~nan_mask
            probs = probs[valid_mask]
            labels_np = labels_np[valid_mask]

        if len(probs) == 0 or len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))

        # Binary logloss (same NaN filtering).
        valid_logits = all_logits[~torch.isnan(all_logits)]
        valid_labels = all_labels[~torch.isnan(all_logits)]
        if len(valid_logits) > 0:
            logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item()
        else:
            logloss = float('inf')

        return auc, logloss

    def _evaluate_step(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a single validation step and return ``(logits, labels)``."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label']

        model_input = self._make_model_input(device_batch)
        with self._autocast_context():
            logits, _ = self.model.predict(model_input)  # (B, 1), (B, D)
            logits = logits.squeeze(-1).float()  # (B,)

        return logits, label
