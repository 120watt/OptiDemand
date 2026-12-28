"""Bounded, reproducible PyTorch GRU multi-horizon forecasting experiment (CPU-safe, lazy sequences)."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from optidemand.utils.resources import ResourceMonitor

logger = logging.getLogger("optidemand.forecasting.dl_gru")


@dataclass(frozen=True)
class GruConfig:
    input_size: int = 6  # scaled_sales, dow_sin, dow_cos, month_sin, month_cos, snap
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.15
    lookback: int = 56
    horizon: int = 28
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 12
    patience: int = 3
    seed: int = 42


class RetailGRU(nn.Module):
    """Shared training & inference multi-horizon GRU (zero train/inference architecture drift!)."""

    def __init__(self, cfg: GruConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gru = nn.GRU(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.ReLU(),
            nn.Linear(cfg.hidden_size, cfg.horizon),
            nn.Softplus(),  # strictly non-negative retail demand output!
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class LazySequenceDataset(Dataset):
    """Generates `(lookback, input_size) -> (horizon,)` windows on-the-fly with tiny RAM footprint."""

    def __init__(
        self,
        scaled_sales: np.ndarray,
        cal_covs: np.ndarray,  # (T, 4) -> dow_sin, dow_cos, month_sin, month_cos
        snap_covs: np.ndarray,  # (N, T)
        series_indices: np.ndarray,
        origin_days: np.ndarray,  # 0-based index of last observed day T
        lookback: int,
        horizon: int,
        raw_sales_targets: np.ndarray | None = None,
        series_scales: np.ndarray | None = None,
    ) -> None:
        self.scaled_sales = scaled_sales
        self.cal_covs = cal_covs
        self.snap_covs = snap_covs
        self.series_indices = series_indices
        self.origin_days = origin_days
        self.lookback = lookback
        self.horizon = horizon
        self.raw_sales_targets = raw_sales_targets
        self.series_scales = series_scales
        # Flat Cartesian index pairs sampled sparsely to avoid memory bloat
        self.n_series = len(series_indices)
        self.n_origins = len(origin_days)

    def __len__(self) -> int:
        return self.n_series * self.n_origins

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_pos = idx // self.n_origins
        o_pos = idx % self.n_origins
        s_idx = int(self.series_indices[s_pos])
        origin = int(self.origin_days[o_pos])
        start = origin - self.lookback + 1
        end = origin + 1

        x = np.empty((self.lookback, 6), dtype=np.float32)
        x[:, 0] = self.scaled_sales[s_idx, start:end]
        x[:, 1:5] = self.cal_covs[start:end]
        x[:, 5] = self.snap_covs[s_idx, start:end]

        if self.raw_sales_targets is not None:
            y = self.raw_sales_targets[s_idx, end : end + self.horizon].astype(np.float32)
        else:
            y = np.zeros(self.horizon, dtype=np.float32)
        scale = float(self.series_scales[s_idx]) if self.series_scales is not None else 1.0
        return torch.from_numpy(x), torch.from_numpy(y), torch.tensor(scale, dtype=torch.float32)


def set_reproducible_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_train_only_series_scales(sales_train: np.ndarray, active_train: np.ndarray) -> np.ndarray:
    """Compute per-series positive scale factor strictly over active training observations."""
    n = sales_train.shape[0]
    scales = np.ones(n, dtype=np.float32)
    for i in range(n):
        act = sales_train[i, active_train[i]]
        if act.size > 0:
            m = float(np.mean(act))
            scales[i] = max(m, 1.0)
    return scales


def train_and_evaluate_gru_experiment(
    sales_full_sample: np.ndarray,  # (N_sub, T_up_to_origin_plus_h)
    active_mask_sample: np.ndarray,
    cal_covs: np.ndarray,  # (T, 4)
    snap_covs: np.ndarray,  # (N_sub, T)
    train_end_idx: int,  # exclusive index of training end (= origin_d for validation!)
    val_origin_idx: int,  # 0-based index of last observed day T for validation (predicts [T+1..T+28])
    cfg: GruConfig,
    artifact_dir: Path,
    stride: int = 14,
    eval_origins_before_val: int = 4,
) -> dict[str, Any]:
    """Train CPU-safe GRU with train-only scaling, chronological early stopping, and exact reload verification."""
    set_reproducible_seed(cfg.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # STRICT train-only scaling fit ONLY on [0, train_end_idx)
    sales_for_scale = sales_full_sample[:, :train_end_idx]
    active_for_scale = active_mask_sample[:, :train_end_idx]
    scales = fit_train_only_series_scales(sales_for_scale, active_for_scale)
    scaled_all = (sales_full_sample.astype(np.float32) / scales[:, None]).astype(np.float32)

    n_series = sales_full_sample.shape[0]
    series_idx = np.arange(n_series, dtype=np.int32)

    # Internal chronological early-stopping split strictly BEFORE val_origin_idx!
    es_val_origins = np.array(
        [val_origin_idx - cfg.horizon * (k + 1) for k in range(eval_origins_before_val)][::-1],
        dtype=np.int32,
    )
    es_val_origins = es_val_origins[es_val_origins >= cfg.lookback - 1]
    min_train_origin = cfg.lookback - 1
    max_train_origin = int(es_val_origins[0]) - cfg.horizon
    train_origins = np.arange(min_train_origin, max_train_origin + 1, stride, dtype=np.int32)

    train_ds = LazySequenceDataset(
        scaled_all, cal_covs, snap_covs, series_idx, train_origins,
        cfg.lookback, cfg.horizon, raw_sales_targets=sales_full_sample, series_scales=scales,
    )
    es_val_ds = LazySequenceDataset(
        scaled_all, cal_covs, snap_covs, series_idx, es_val_origins,
        cfg.lookback, cfg.horizon, raw_sales_targets=sales_full_sample, series_scales=scales,
    )
    # Final validation origin: exact matched Fold 4 / holdout origin
    test_val_ds = LazySequenceDataset(
        scaled_all, cal_covs, snap_covs, series_idx, np.array([val_origin_idx], dtype=np.int32),
        cfg.lookback, cfg.horizon, raw_sales_targets=sales_full_sample, series_scales=scales,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    es_loader = DataLoader(es_val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = RetailGRU(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    criterion = nn.L1Loss()  # predict directly in unit space after multiplying output by train-only scale!

    best_val_mae = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, float]] = []
    ckpt_path = artifact_dir / "gru_checkpoint.pt"
    tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")

    with ResourceMonitor("train_pytorch_gru_cpu", sample_interval_sec=0.3) as mon:
        for epoch in range(1, cfg.max_epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            tr_loss = 0.0
            n_tr = 0
            for bx, by, bscale in train_loader:
                optimizer.zero_grad()
                pred_scaled = model(bx)
                pred_units = pred_scaled * bscale[:, None]
                loss = criterion(pred_units, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                tr_loss += float(loss.item()) * bx.size(0)
                n_tr += bx.size(0)
            tr_mae = tr_loss / max(n_tr, 1)

            model.eval()
            va_loss = 0.0
            n_va = 0
            with torch.no_grad():
                for bx, by, bscale in es_loader:
                    pred_units = model(bx) * bscale[:, None]
                    va_loss += float(criterion(pred_units, by).item()) * bx.size(0)
                    n_va += bx.size(0)
            va_mae = va_loss / max(n_va, 1)
            ep_sec = round(time.perf_counter() - t_ep, 2)
            history.append({"epoch": epoch, "train_mae": round(tr_mae, 5), "es_val_mae": round(va_mae, 5), "sec": ep_sec})
            logger.info("GRU Epoch %d/%d | train_mae=%.4f | es_val_mae=%.4f | %.2fs", epoch, cfg.max_epochs, tr_mae, va_mae, ep_sec)

            if va_mae < best_val_mae - 1e-4:
                best_val_mae = va_mae
                best_epoch = epoch
                bad_epochs = 0
                torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, tmp_ckpt)
                os.replace(tmp_ckpt, ckpt_path)
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    logger.info("GRU early stopping at epoch %d (best epoch %d).", epoch, best_epoch)
                    break

        # Exact reload verification (proves zero train/inference architecture drift!)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        reloaded = RetailGRU(GruConfig(**payload["config"]))
        reloaded.load_state_dict(payload["state_dict"])
        reloaded.eval()
        model.load_state_dict(payload["state_dict"])
        model.eval()

        preds_list = []
        preds_reload_list = []
        t_inf = time.perf_counter()
        with torch.no_grad():
            for bx, _, bscale in test_loader:
                preds_list.append((model(bx) * bscale[:, None]).numpy())
                preds_reload_list.append((reloaded(bx) * bscale[:, None]).numpy())
        inf_sec = round(time.perf_counter() - t_inf, 4)
        preds = np.vstack(preds_list)
        preds_reloaded = np.vstack(preds_reload_list)
        max_reload_diff = float(np.max(np.abs(preds - preds_reloaded)))
        assert max_reload_diff == 0.0, f"Checkpoint reload mismatch: {max_reload_diff}"

        mon.set_work_counts(
            processed_rows=len(train_ds) * len(history),
            output_bytes=ckpt_path.stat().st_size,
        )

    cfg_path = artifact_dir / "gru_config.json"
    summary = {
        "config": asdict(cfg),
        "sample_series_count": int(n_series),
        "train_sequence_windows": int(len(train_ds)),
        "es_val_windows": int(len(es_val_ds)),
        "best_epoch": best_epoch,
        "best_es_val_mae": round(best_val_mae, 5),
        "history": history,
        "inference_sec_on_sample": inf_sec,
        "reload_max_abs_diff": max_reload_diff,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_mb": round(ckpt_path.stat().st_size / (1024**2), 3),
        "resource_metrics": mon.metrics.to_dict(),
    }
    cfg_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"summary": summary, "preds": preds, "scales": scales}
