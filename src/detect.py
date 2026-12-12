import argparse
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import mannwhitneyu

# True indicates log-transformation prior to baseline standardization
FEATURES = {"rms": True, "kurtosis": False, "env_bpfi": True}


def standardize(y, n_base):
    """Z-score standardize a series using the first n_base healthy baseline samples."""
    return (y - y[:n_base].mean()) / y[:n_base].std(ddof=1)


def cusum(z, k=0.5):
    """Compute one-sided upper tabular CUSUM statistic with allowance k."""
    s = np.zeros_like(z)
    s[0] = max(0.0, z[0] - k)
    for i in range(1, len(z)):
        s[i] = max(0.0, s[i - 1] + z[i] - k)
    return s


def first_alarm(s, h):
    """Return the first index where CUSUM exceeds threshold h, or None if never triggered."""
    idx = np.flatnonzero(s > h)
    return int(idx[0]) if idx.size else None


def calibrate_h(z_base, n_future, k=0.5, alpha=0.05, n_sim=1000, seed=0):
    """Calibrate threshold h via iid baseline bootstrap so P(false alarm in n_future steps) = alpha."""
    rng = np.random.default_rng(seed)
    sims = rng.choice(z_base, size=(n_sim, n_future))
    s = np.zeros(n_sim)
    smax = np.zeros(n_sim)
    for i in range(n_future):
        s = np.maximum(0.0, s + sims[:, i] - k)
        smax = np.maximum(smax, s)
    return float(np.quantile(smax, 1 - alpha))


def exp_model(t, a, b, tau):
    """Exponential degradation model: a + b * exp(t / tau)."""
    return a + b * np.exp(t / tau)


def fit_degradation(t, y):
    """Fit the exponential degradation curve to post-alarm feature values."""
    p0 = [y.min(), max(y.max() - y.min(), 1e-6), max((t[-1] - t[0]) / 3, 1.0)]
    popt, pcov = curve_fit(exp_model, t, y, p0=p0, maxfev=20000)
    r2 = 1 - np.sum((y - exp_model(t, *popt)) ** 2) / np.sum((y - y.mean()) ** 2)
    return popt, np.sqrt(np.diag(pcov)), float(r2)


def main():
    ap = argparse.ArgumentParser(description="Calibrate CUSUM thresholds and detect bearing fault onset.")
    ap.add_argument("--features", required=True, help="Input CSV produced by src.features")
    ap.add_argument("--n-base", type=int, default=300, help="Number of healthy baseline snapshots")
    ap.add_argument("--k", type=float, default=0.5, help="CUSUM allowance parameter")
    ap.add_argument("--alpha", type=float, default=0.05, help="Target overall false-alarm probability")
    ap.add_argument("--table", required=True, help="Output summary detection table CSV")
    ap.add_argument("--series", required=True, help="Output normalized CUSUM time-series CSV")
    ap.add_argument("--fits", required=True, help="Output exponential fit parameters CSV")
    a = ap.parse_args()

    df = pd.read_csv(a.features)
    t = df["hours"].to_numpy()
    n_base = a.n_base
    series = pd.DataFrame({"hours": t})
    rows, fits = [], []

    for f, use_log in FEATURES.items():
        raw = df[f].to_numpy()
        y = np.log(raw) if use_log else raw
        z = standardize(y, n_base)
        h = calibrate_h(z[:n_base], len(z) - n_base, a.k, a.alpha)
        s = cusum(z, a.k)
        series[f + "_cusum"] = s / h
        al = first_alarm(s[n_base:], h)
        row = {
            "feature": f,
            "h": h,
            "alarm_idx": np.nan,
            "alarm_hours": np.nan,
            "lead_hours": np.nan,
            "mw_p": np.nan,
        }
        if al is not None:
            i = n_base + al
            row.update(
                alarm_idx=i,
                alarm_hours=t[i],
                lead_hours=t[-1] - t[i],
                mw_p=mannwhitneyu(y[:n_base], y[i:i + 50], alternative="less").pvalue,
            )
            try:
                popt, perr, r2 = fit_degradation(t[i:] - t[i], raw[i:])
                fits.append({
                    "feature": f,
                    "t0": t[i],
                    "a": popt[0],
                    "b": popt[1],
                    "tau": popt[2],
                    "tau_err": perr[2],
                    "r2": r2,
                })
            except RuntimeError:
                pass
        rows.append(row)

    pd.DataFrame(rows).to_csv(a.table, index=False)
    series.to_csv(a.series, index=False)
    pd.DataFrame(fits, columns=["feature", "t0", "a", "b", "tau", "tau_err", "r2"]).to_csv(a.fits, index=False)


if __name__ == "__main__":
    main()