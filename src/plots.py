import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.detect import exp_model


def main():
    ap = argparse.ArgumentParser(description="Generate diagnostic figures for the paper.")
    for n in ["features", "table", "series", "fits", "out-dir"]:
        ap.add_argument("--" + n, required=True)
    a = ap.parse_args()

    feats, tab = pd.read_csv(a.features), pd.read_csv(a.table)
    ser, fits = pd.read_csv(a.series), pd.read_csv(a.fits)
    out = Path(a.out_dir)

    # 1. Raw indicator trajectories with vertical alarm markers
    names = list(tab.feature)
    fig, ax = plt.subplots(len(names), 1, sharex=True, figsize=(6, 6))
    for ax_i, f in zip(ax, names):
        ax_i.plot(feats.hours, feats[f], lw=0.6)
        ax_i.set_ylabel(f)
        al = tab.loc[tab.feature == f, "alarm_hours"].iloc[0]
        if np.isfinite(al):
            ax_i.axvline(al, color="r", ls="--")
    ax[-1].set_xlabel("time since start, h")
    fig.tight_layout()
    fig.savefig(out / "fig_features.pdf")
    plt.close(fig)

    # 2. Threshold-normalized CUSUM trajectories
    fig, ax_i = plt.subplots(figsize=(6, 3.5))
    for f in names:
        ax_i.plot(ser.hours, ser[f + "_cusum"], lw=0.8, label=f)
    ax_i.axhline(1, color="k", ls=":")
    ax_i.set_ylim(0, 3)
    ax_i.set_xlabel("time since start, h")
    ax_i.set_ylabel("CUSUM / h")
    ax_i.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_cusum.pdf")
    plt.close(fig)

    # 3. Post-alarm exponential degradation fits
    n = max(len(fits), 1)
    fig, ax = plt.subplots(1, n, figsize=(3 * n + 1, 3), squeeze=False)
    for ax_i, (_, r) in zip(ax[0], fits.iterrows()):
        m = feats.hours >= r.t0
        ax_i.plot(feats.hours[m], feats[r.feature][m], ".", ms=2)
        ax_i.plot(feats.hours[m], exp_model(feats.hours[m] - r.t0, r.a, r.b, r.tau), "r")
        ax_i.set_title(f"{r.feature}: tau={r.tau:.0f} h, R2={r.r2:.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_fit.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()