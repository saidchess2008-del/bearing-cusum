import numpy as np
from src.features import snapshot_features, FS, BPFI
from src.detect import standardize, cusum, first_alarm, calibrate_h, fit_degradation, exp_model


def _sig(modulated, n=20480, seed=0):
    """Generate synthetic Gaussian noise optionally modulated at BPFI."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    x = rng.normal(0, 1, n)
    if modulated:
        x += 3 * (1 + np.cos(2 * np.pi * BPFI * t)) * np.sin(2 * np.pi * 5000 * t)
    return x


def test_gaussian_stats():
    f = snapshot_features(_sig(False))
    assert abs(f["rms"] - 1) < 0.05
    assert abs(f["kurtosis"]) < 0.15


def test_envelope_detects_bpfi():
    assert snapshot_features(_sig(True))["env_bpfi"] > 3 * snapshot_features(_sig(False))["env_bpfi"]


def test_cusum_finds_shift():
    rng = np.random.default_rng(1)
    y = np.r_[rng.normal(0, 1, 300), rng.normal(3, 1, 100)]
    s = cusum(standardize(y, 300), 0.5)
    i = first_alarm(s[300:], 5.0)
    assert i is not None and i < 10


def test_calibrated_h_is_positive():
    z = np.random.default_rng(2).normal(size=300)
    assert calibrate_h(z, 500, n_sim=200) > 0


def test_exp_fit_recovers_tau():
    t = np.linspace(0, 100, 300)
    y = exp_model(t, 1, 0.05, 25) + np.random.default_rng(3).normal(0, 0.01, t.size)
    popt, _, r2 = fit_degradation(t, y)
    assert abs(popt[2] - 25) / 25 < 0.1 and r2 > 0.99