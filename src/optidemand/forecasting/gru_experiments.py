"""Phase 5B PyTorch GRU loss, bias, active-window, and future-covariate experiments (CPU-safe)."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from optidemand.evaluation.metrics import compute_point_metrics
from optidemand.forecasting.dl_gru import fit_train_only_series_scales, set_reproducible_seed
from optidemand.utils.resources import ResourceMonitor

logger = logging.getLogger("optidemand.forecasting.gru_exp")


class GruFutureCovDataset(Dataset):
    """Lazy `(lookback, 6) + (horizon, 5) -> (horizon,)` dataset with optional active-window masking."""

    def __init__(
        self,
        scaled_sales: np.ndarray,
        cal_covs: np.ndarray,  # (T, 4)
        snap_covs: np.ndarray,  # (N, T)
        active_mask: np.ndarray,  # (N, T)
        series_indices: np.ndarray,
        origin_days: np.ndarray,
        lookback: int,
        horizon: int,
        raw_sales: np.ndarray,
        series_scales: np.ndarray,
        require_active_window: bool = False,
    ) -> None:
        self.scaled_sales = scaled_sales
        self.cal_covs = cal_covs
        self.snap_covs = snap_covs
        self.raw_sales = raw_sales
        self.series_scales = series_scales
        self.lookback = lookback
        self.horizon = horizon

        pairs: list[tuple[int, int]] = []
        for s_idx in series_indices:
            si = int(s_idx)
            for origin in origin_days:
                o = int(origin)
                if require_active_window and not bool(active_mask[si, o]):
                    continue
                pairs.append((si, o))
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_idx, origin = self.pairs[idx]
        start = origin - self.lookback + 1
        end = origin + 1
        fut_end = end + self.horizon

        x_hist = np.empty((self.lookback, 6), dtype=np.float32)
        x_hist[:, 0] = self.scaled_sales[s_idx, start:end]
        x_hist[:, 1:5] = self.cal_covs[start:end]
        x_hist[:, 5] = self.snap_covs[s_idx, start:end]

        x_fut = np.empty((self.horizon, 5), dtype=np.float32)
        x_fut[:, 0:4] = self.cal_covs[end:fut_end]
        x_fut[:, 4] = self.snap_covs[s_idx, end:fut_end]

        y = self.raw_sales[s_idx, end:fut_end].astype(np.float32)
        scale = float(self.series_scales[s_idx])
        return (
            torch.from_numpy(x_hist),
            torch.from_numpy(x_fut),
            torch.from_numpy(y),
            torch.tensor(scale, dtype=torch.float32),
        )


class RetailGRUFlex(nn.Module):
    """Flexible GRU supporting history-only or known-future calendar/SNAP covariate conditioning."""

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        horizon: int = 28,
        use_future_covs: bool = False,
        future_dim: int = 5,
    ) -> None:
        super().__init__()
        self.use_future_covs = use_future_covs
        self.horizon = horizon
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        if use_future_covs:
            self.proj = nn.Sequential(
                nn.Linear(hidden_size + future_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
                nn.Softplus(),
            )
        else:
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, horizon),
                nn.Softplus(),
            )

    def forward(self, x_hist: torch.Tensor, x_fut: torch.Tensor | None = None) -> torch.Tensor:
        out, _ = self.gru(x_hist)
        h_last = out[:, -1, :]
        if self.use_future_covs:
            assert x_fut is not None
            h_rep = h_last.unsqueeze(1).expand(-1, self.horizon, -1)
            combined = torch.cat([h_rep, x_fut], dim=-1)
            return self.proj(combined).squeeze(-1)
        return self.proj(h_last)


def run_gru_variant(
    variant_name: str,
    loss_type: str,  # l1 | mse | huber | poisson_nll
    sales_sub: np.ndarray,
    active_sub: np.ndarray,
    cal_covs: np.ndarray,
    snap_covs: np.ndarray,
    origin_d: int = 1885,  # 1-based; val = d_1886..d_1913
    lookback: int = 56,
    horizon: int = 28,
    stride: int = 21,
    max_epochs: int = 10,
    patience: int = 3,
    use_future_covs: bool = False,
    require_active_window: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train one bounded GRU variant strictly pre-Fold-4 and evaluate on Fold 4 (d_1886..d_1913)."""
    set_reproducible_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    scales = fit_train_only_series_scales(sales_sub[:, :origin_d], active_sub[:, :origin_d])
    scaled_all = (sales_sub.astype(np.float32) / scales[:, None]).astype(np.float32)

    val_origin_idx = origin_d - 1  # 0-based index of d_1885
    es_origins = np.array([val_origin_idx - horizon * (k + 1) for k in range(3)][::-1], dtype=np.int32)
    train_origins = np.arange(lookback - 1, int(es_origins[0]) - horizon + 1, stride, dtype=np.int32)
    s_idx = np.arange(sales_sub.shape[0], dtype=np.int32)

    tr_ds = GruFutureCovDataset(
        scaled_all, cal_covs, snap_covs, active_sub, s_idx, train_origins,
        lookback, horizon, sales_sub, scales, require_active_window=require_active_window,
    )
    es_ds = GruFutureCovDataset(
        scaled_all, cal_covs, snap_covs, active_sub, s_idx, es_origins,
        lookback, horizon, sales_sub, scales, require_active_window=False,
    )
    va_ds = GruFutureCovDataset(
        scaled_all, cal_covs, snap_covs, active_sub, s_idx, np.array([val_origin_idx], dtype=np.int32),
        lookback, horizon, sales_sub, scales, require_active_window=False,
    )

    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True, num_workers=0)
    es_loader = DataLoader(es_ds, batch_size=256, shuffle=False, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=0)

    model = RetailGRUFlex(use_future_covs=use_future_covs, horizon=horizon)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    def _loss_fn(pred_units: torch.Tensor, target_units: torch.Tensor) -> torch.Tensor:
        if loss_type == "l1":
            return nn.functional.l1_loss(pred_units, target_units)
        if loss_type == "mse":
            return nn.functional.mse_loss(pred_units, target_units)
        if loss_type == "huber":
            return nn.functional.smooth_l1_loss(pred_units, target_units, beta=1.0)
        if loss_type == "poisson_nll":
            return nn.functional.poisson_nll_loss(pred_units.clamp(min=1e-5), target_units, log_input=False, full=False)
        raise ValueError(f"Unknown loss_type: {loss_type}")

    best_es = float("inf")
    best_ep = 0
    best_state = None
    bad = 0
    hist = []
    with ResourceMonitor(f"gru_exp_{variant_name}", sample_interval_sec=0.3) as mon:
        for ep in range(1, max_epochs + 1):
            t0 = time.perf_counter()
            model.train()
            tr_sum, tr_n = 0.0, 0
            for bxh, bxf, by, bs in tr_loader:
                opt.zero_grad()
                p_u = model(bxh, bxf if use_future_covs else None) * bs[:, None]
                loss = _loss_fn(p_u, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tr_sum += float(loss.item()) * bxh.size(0)
                tr_n += bxh.size(0)

            model.eval()
            va_sum, va_n = 0.0, 0
            with torch.no_grad():
                for bxh, bxf, by, bs in es_loader:
                    p_u = model(bxh, bxf if use_future_covs else None) * bs[:, None]
                    va_sum += float(_loss_fn(p_u, by).item()) * bxh.size(0)
                    va_n += bxh.size(0)
            va_l = va_sum / max(va_n, 1)
            hist.append({"epoch": ep, "train_loss": round(tr_sum / max(tr_n, 1), 5), "es_val_loss": round(va_l, 5), "sec": round(time.perf_counter() - t0, 2)})
            if va_l < best_es - 1e-4:
                best_es = va_l
                best_ep = ep
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        preds_l = []
        with torch.no_grad():
            for bxh, bxf, _, bs in va_loader:
                preds_l.append((model(bxh, bxf if use_future_covs else None) * bs[:, None]).numpy())
        preds = np.maximum(np.vstack(preds_l), 0.0).astype(np.float32)
        mon.set_work_counts(processed_rows=len(tr_ds) * len(hist))

    y_true = sales_sub[:, origin_d : origin_d + horizon].astype(np.float64)
    pt = compute_point_metrics(y_true.ravel(), preds.ravel())
    # Horizon-dependent bias & near-zero fraction diagnostics
    h_bias = {
        "h1_7_pct_bias": compute_point_metrics(y_true[:, :7].ravel(), preds[:, :7].ravel())["pct_bias"],
        "h8_14_pct_bias": compute_point_metrics(y_true[:, 7:14].ravel(), preds[:, 7:14].ravel())["pct_bias"],
        "h15_28_pct_bias": compute_point_metrics(y_true[:, 14:28].ravel(), preds[:, 14:28].ravel())["pct_bias"],
    }
    res = {
        "variant": variant_name,
        "loss_type": loss_type,
        "use_future_covs": use_future_covs,
        "require_active_window": require_active_window,
        "train_windows": len(tr_ds),
        "best_epoch": best_ep,
        "epochs_run": len(hist),
        "fold4_metrics": pt,
        "horizon_pct_bias": h_bias,
        "pct_pred_lt_0_1": round(float(np.mean(preds < 0.1) * 100), 2),
        "pct_pred_lt_0_5": round(float(np.mean(preds < 0.5) * 100), 2),
        "pred_quantiles_p10_p50_p90": [round(float(x), 4) for x in np.quantile(preds, [0.1, 0.5, 0.9])],
        "duration_sec": mon.metrics.duration_sec,
        "peak_rss_mb": mon.metrics.process_rss_peak_mb,
        "history": hist,
    }
    logger.info(
        "GRU %-26s | WMAPE=%.4f RMSE=%.4f MAE=%.4f bias=%.4f (%.2f%%) | ep=%d/%d | %.1fs",
        variant_name, pt["wmape"], pt["rmse"], pt["mae"], pt["bias"],
        (pt["pct_bias"] or 0.0) * 100, best_ep, len(hist), mon.metrics.duration_sec,
    )
    return {"summary": res, "preds": preds}
