"""Single entry point: features.csv -> every table/series used in the paper.

Calibration (family-wise): each indicator gets its own bootstrap threshold at
alpha/m (Bonferroni, m = 3), so P(any false alarm in n_future steps) <= alpha.
Robustness variants (per-indicator alpha, joint-max threshold, moving-block
bootstrap) and baseline-size sensitivity are written to separate CSV files.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.detect import (standardize, calibrate_h, run_post_baseline_cusum,
                        mann_whitney_post_alarm_pvalue, fit_degradation)

FEATS = {"rms": True, "kurtosis": False, "env_bpfi": True}  # name -> use_log


def zscores(df, n_base):
    return {f: standardize(df[f].values, n_base, use_log=l) for f, l in FEATS.items()}


def thresholds(z, n_base, n_future, k, alpha, mode, block_len, n_boot, seed):
    m = len(FEATS)
    if mode == "joint":
        mat = np.column_stack([z[f][:n_base] for f in FEATS])
        h = calibrate_h(mat, n_future, k, alpha, n_boot=n_boot, block_len=block_len, seed=seed)
        return {f: h for f in FEATS}
    a = alpha / m if mode == "bonferroni" else alpha
    return {f: calibrate_h(z[f][:n_base], n_future, k, a, n_boot=n_boot,
                           block_len=block_len, seed=seed) for f in FEATS}


def detect(df, n_base, k, alpha, mode="bonferroni", block_len=1, n_boot=2000, seed=42):
    z = zscores(df, n_base)
    hs = thresholds(z, n_base, len(df) - n_base, k, alpha, mode, block_len, n_boot, seed)
    t = df.hours.values
    out = {}
    for f in FEATS:
        s, i = run_post_baseline_cusum(z[f], n_base, k, hs[f])
        out[f] = dict(h=hs[f], idx=i, hours=None if i is None else float(t[i]), s=s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="results/features.csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--n-base", type=int, default=300)
    ap.add_argument("--k", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--block-len", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(a.features)
    t, T = df.hours.values, float(df.hours.max())

    # descriptive statistics
    desc = df[list(FEATS)].agg(["mean", "std", "min", "median", "max"]).T
    desc.index.name = "feature"; desc.to_csv(out / "descriptive_stats.csv")

    # baseline autocorrelation of standardized series
    z = zscores(df, a.n_base)
    rows = []
    for f in FEATS:
        b = z[f][:a.n_base]
        rows.append(dict(feature=f, **{f"lag{L}": float(np.corrcoef(b[:-L], b[L:])[0, 1]) for L in (1, 5, 10, 20)}))
    pd.DataFrame(rows).to_csv(out / "baseline_acf.csv", index=False)

    # primary result
    res = detect(df, a.n_base, a.k, a.alpha, "bonferroni", 1, a.n_boot)
    tab, fits, ser = [], [], {"hours": t}
    for f, r in res.items():
        i = r["idx"]
        p = mann_whitney_post_alarm_pvalue(df[f].values, a.n_base, i)
        tab.append(dict(feature=f, h=r["h"], alarm_idx=i, alarm_hours=r["hours"],
                        lead_hours=T - r["hours"], mw_p=p))
        ser[f + "_cusum"] = r["s"] / r["h"]
        popt, pcov, r2 = fit_degradation(t, df[f].values, t0_h=r["hours"])
        fits.append(dict(feature=f, t0=r["hours"], a=popt[0], b=popt[1], tau=popt[2],
                         tau_err=float(np.sqrt(pcov[2, 2])), r2=r2))
    pd.DataFrame(tab).to_csv(out / "detection_table.csv", index=False)
    pd.DataFrame(ser).to_csv(out / "cusum_series.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "fit_params.csv", index=False)

    # calibration variants (n_base fixed)
    variants = [("Per-indicator, alpha=0.05, iid", "single", 1),
                ("Bonferroni (alpha/3), iid [primary]", "bonferroni", 1),
                ("Bonferroni (alpha/3), block b=%d" % a.block_len, "bonferroni", a.block_len),
                ("Joint max-statistic, iid", "joint", 1)]
    rows = []
    for name, mode, bl in variants:
        r = detect(df, a.n_base, a.k, a.alpha, mode, bl, a.n_boot)
        rows.append(dict(variant=name, **{f"{f}_h": r[f]["h"] for f in FEATS},
                         **{f"{f}_alarm": r[f]["hours"] for f in FEATS}))
    pd.DataFrame(rows).to_csv(out / "calibration_variants.csv", index=False)

    # baseline-size sensitivity (primary calibration)
    rows = []
    for nb in (200, 250, 300, 400):
        r = detect(df, nb, a.k, a.alpha, "bonferroni", 1, a.n_boot)
        rows.append(dict(n_base=nb, n_future=len(df) - nb,
                         **{f"{f}_alarm": r[f]["hours"] for f in FEATS},
                         **{f"{f}_h": r[f]["h"] for f in FEATS}))
    pd.DataFrame(rows).to_csv(out / "baseline_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
