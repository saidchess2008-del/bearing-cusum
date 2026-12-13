from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import mannwhitneyu


def standardize(
    values: np.ndarray,
    n_base: int,
    use_log: bool = False,
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    y = np.log(np.clip(arr, 1e-12, None)) if use_log else arr.copy()
    base = y[:n_base]
    mu = float(np.mean(base))
    sd = float(np.std(base, ddof=1))
    if sd <= 0.0 or not np.isfinite(sd):
        sd = 1.0
    return (y - mu) / sd


def cusum(z: np.ndarray, k: float = 0.5) -> np.ndarray:
    arr = np.asarray(z, dtype=float)
    out = np.zeros(len(arr), dtype=float)
    acc = 0.0
    for i, val in enumerate(arr):
        acc = max(0.0, acc + float(val) - float(k))
        out[i] = acc
    return out


def first_alarm(s: np.ndarray, h: float) -> Optional[int]:
    arr = np.asarray(s, dtype=float)
    hits = np.flatnonzero(arr > float(h))
    return int(hits[0]) if hits.size > 0 else None


def sample_block_indices(
    n_base: int,
    n_future: int,
    block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if block_len <= 1 or n_base <= block_len:
        return rng.integers(0, n_base, size=n_future)
    n_blocks = int(np.ceil(n_future / block_len))
    starts = rng.integers(0, n_base - block_len + 1, size=n_blocks)
    idx = np.concatenate([np.arange(start, start + block_len) for start in starts])
    return idx[:n_future]


def calibrate_h(
    z_base: np.ndarray,
    n_future: int,
    k: float = 0.5,
    alpha: float = 0.05,
    n_sim: Optional[int] = None,
    n_boot: int = 1000,
    block_len: int = 1,
    seed: int = 42,
) -> float:
    mat = np.asarray(z_base, dtype=float)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("z_base must be non-empty")
    if n_future <= 0:
        raise ValueError("n_future must be positive")

    sims = int(n_sim if n_sim is not None else n_boot)
    rng = np.random.default_rng(seed)
    n_base, n_features = mat.shape
    boot_maxima = np.empty(sims, dtype=float)

    for b in range(sims):
        idx = sample_block_indices(n_base, n_future, block_len, rng)
        sample_2d = mat[idx, :]
        max_val = 0.0
        for col in range(n_features):
            traj = cusum(sample_2d[:, col], k=k)
            if traj.size > 0:
                max_val = max(max_val, float(np.max(traj)))
        boot_maxima[b] = max_val

    return float(np.quantile(boot_maxima, 1.0 - float(alpha)))


def calibrate_joint_cusum_threshold(
    z_base_matrix: np.ndarray,
    n_future: int,
    k: float = 0.5,
    alpha: float = 0.05,
    n_boot: int = 2000,
    block_len: int = 1,
    seed: int = 42,
) -> float:
    return calibrate_h(
        z_base=z_base_matrix,
        n_future=n_future,
        k=k,
        alpha=alpha,
        n_boot=n_boot,
        block_len=block_len,
        seed=seed,
    )


def run_post_baseline_cusum(
    z: np.ndarray,
    n_base: int,
    k: float,
    h: float,
) -> Tuple[np.ndarray, Optional[int]]:
    arr = np.asarray(z, dtype=float)
    s_full = np.zeros(len(arr), dtype=float)
    if n_base < len(arr):
        s_full[n_base:] = cusum(arr[n_base:], k=k)
        rel_alarm = first_alarm(s_full[n_base:], h=h)
        if rel_alarm is not None:
            return s_full, int(n_base + rel_alarm)
    return s_full, None


def mann_whitney_post_alarm_pvalue(
    y: np.ndarray,
    n_base: int,
    alarm_idx: Optional[int],
    window_size: int = 50,
) -> Optional[float]:
    if alarm_idx is None:
        return None
    arr = np.asarray(y, dtype=float)
    base_seg = arr[:n_base]
    post_seg = arr[alarm_idx : min(len(arr), alarm_idx + window_size)]
    if base_seg.size == 0 or post_seg.size == 0:
        return None
    stat = mannwhitneyu(post_seg, base_seg, alternative="greater")
    return float(stat.pvalue)


def exp_model(t_rel: np.ndarray, a: float, b: float, tau: float) -> np.ndarray:
    return a + b * np.exp(t_rel / tau)


def fit_degradation(
    times_h: np.ndarray,
    values: np.ndarray,
    t0_h: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
    t_arr = np.asarray(times_h, dtype=float)
    y_arr = np.asarray(values, dtype=float)
    if t_arr.size < 4 or y_arr.size != t_arr.size:
        return None, None, None

    t0 = float(t_arr[0]) if t0_h is None else float(t0_h)
    mask = t_arr >= t0
    if int(np.sum(mask)) < 4:
        return None, None, None

    t_rel = t_arr[mask] - t0
    y_sub = y_arr[mask]
    span = max(1.0, float(t_rel[-1] - t_rel[0]))
    p0 = [
        float(np.min(y_sub)),
        max(1e-6, float(y_sub[0] - np.min(y_sub))),
        span / 3.0,
    ]

    try:
        popt, pcov = curve_fit(exp_model, t_rel, y_sub, p0=p0, maxfev=20000)
        pred = exp_model(t_rel, *popt)
        ss_res = float(np.sum((y_sub - pred) ** 2))
        ss_tot = float(np.sum((y_sub - np.mean(y_sub)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        return popt, pcov, r2
    except Exception:
        return None, None, None