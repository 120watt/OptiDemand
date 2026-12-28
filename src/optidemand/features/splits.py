"""Chronological splits, rolling-origin validation folds, horizon buckets, and holdout guards."""

from __future__ import annotations

from dataclasses import dataclass

TRAIN_END_D: int = 1913
HOLDOUT_START_D: int = 1914
HOLDOUT_END_D: int = 1941
HORIZON_DAYS: int = 28


@dataclass(frozen=True)
class ValidationFold:
    name: str
    origin_d: int
    val_start_d: int
    val_end_d: int

    @property
    def train_end_d(self) -> int:
        return self.origin_d


ROLLING_FOLDS: tuple[ValidationFold, ...] = (
    ValidationFold("fold_1", origin_d=1801, val_start_d=1802, val_end_d=1829),
    ValidationFold("fold_2", origin_d=1829, val_start_d=1830, val_end_d=1857),
    ValidationFold("fold_3", origin_d=1857, val_start_d=1858, val_end_d=1885),
    ValidationFold("fold_4", origin_d=1885, val_start_d=1886, val_end_d=1913),
)

FINAL_HOLDOUT_FOLD = ValidationFold(
    "holdout",
    origin_d=TRAIN_END_D,
    val_start_d=HOLDOUT_START_D,
    val_end_d=HOLDOUT_END_D,
)


@dataclass(frozen=True)
class HorizonBucket:
    name: str
    shift_days: int
    h_min: int
    h_max: int


# Origin-aligned direct multi-horizon strategy:
# For any forecast origin T predicting targets d in [T+1, T+28]:
#   - H7  covers h in [1, 7]   using data <= d - 7  <= T
#   - H14 covers h in [8, 14]  using data <= d - 14 <= T
#   - H28 covers h in [15, 28] using data <= d - 28 <= T
# Zero recursion, zero target leakage, zero future price leakage.
HORIZON_BUCKETS: tuple[HorizonBucket, ...] = (
    HorizonBucket("H7", shift_days=7, h_min=1, h_max=7),
    HorizonBucket("H14", shift_days=14, h_min=8, h_max=14),
    HorizonBucket("H28", shift_days=28, h_min=15, h_max=28),
)


def bucket_for_horizon_step(h: int) -> HorizonBucket:
    if not (1 <= h <= HORIZON_DAYS):
        raise ValueError(f"Forecast step h must be in [1, {HORIZON_DAYS}], got {h}")
    for b in HORIZON_BUCKETS:
        if b.h_min <= h <= b.h_max:
            return b
    raise ValueError(f"No bucket configured for step h={h}")


def assert_valid_horizon_routing(origin_d: int, target_d: int, bucket: HorizonBucket) -> None:
    """Enforce Codex Gate 1 H2: strict bucket routing and causal effective cutoff <= origin_d."""
    step = target_d - origin_d
    if not (bucket.h_min <= step <= bucket.h_max):
        raise ValueError(
            f"Invalid horizon routing: origin={origin_d}, target={target_d} (step={step}) "
            f"outside bucket {bucket.name} [{bucket.h_min}, {bucket.h_max}]."
        )
    effective_cutoff = target_d - bucket.shift_days
    if effective_cutoff > origin_d:
        raise PermissionError(
            f"Horizon leakage detected: effective_cutoff={effective_cutoff} > origin_d={origin_d} "
            f"for bucket {bucket.name}."
        )


def assert_no_holdout_access(max_d_num: int, allow_holdout: bool = False) -> None:
    """Prevent accidental training/tuning access to final holdout (d_1914..d_1941)."""
    if max_d_num > TRAIN_END_D and not allow_holdout:
        raise PermissionError(
            f"Holdout protection triggered: requested max_d_num={max_d_num} exceeds "
            f"TRAIN_END_D={TRAIN_END_D}. Final holdout d_{HOLDOUT_START_D}..d_{HOLDOUT_END_D} "
            "is locked until post-Gate-2 final evaluation."
        )
