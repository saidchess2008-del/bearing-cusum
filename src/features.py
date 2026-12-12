import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis

FS = 20_000.0
BPFI = 296.9  # Hz, inner-race fault frequency at 2000 rpm (Rexnord ZA-2115)
NAME_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")


def envelope_spectrum(x, fs=FS, band=(2000.0, 8000.0)):
    """Compute the single-sided amplitude spectrum of the bandpass-filtered signal envelope."""
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x)))
    env = env - env.mean()
    amp = np.abs(np.fft.rfft(env * np.hanning(len(env)))) / len(env)
    return np.fft.rfftfreq(len(env), 1 / fs), amp


def band_ratio(freqs, amp, f0, half=2.0, ref=(50.0, 1000.0)):
    """Compute the ratio of local spectral peak around f0 to median baseline amplitude."""
    peak = amp[(freqs >= f0 - half) & (freqs <= f0 + half)].max()
    base = np.median(amp[(freqs >= ref[0]) & (freqs <= ref[1])])
    return peak / base


def snapshot_features(x):
    """Extract RMS, excess kurtosis, and mean BPFI envelope harmonic ratio from one snapshot."""
    f, a = envelope_spectrum(x)
    return {
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "kurtosis": float(kurtosis(x)),  # Fisher definition: Gaussian noise = 0
        "env_bpfi": float(np.mean([band_ratio(f, a, BPFI), band_ratio(f, a, 2 * BPFI)])),
    }


def process_file(args):
    """Load a single snapshot file, extract vibration features, and parse its timestamp."""
    path, ch = args
    x = pd.read_csv(path, sep=r"\s+", header=None, usecols=[ch]).iloc[:, 0].to_numpy()
    row = snapshot_features(x)
    row["time"] = pd.to_datetime(path.name, format="%Y.%m.%d.%H.%M.%S")
    return row


def main():
    ap = argparse.ArgumentParser(description="Extract vibration health indicators from IMS snapshots.")
    ap.add_argument("--raw", required=True, help="Directory containing raw IMS dataset folders")
    ap.add_argument("--out", required=True, help="Output CSV path for extracted features")
    ap.add_argument("--channel", type=int, default=4, help="0-based sensor column index")
    ap.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes")
    a = ap.parse_args()

    files = sorted(
        p for p in Path(a.raw).rglob("*")
        if p.is_file() and "1st_test" in p.parts and NAME_RE.match(p.name)
    )
    if not files:
        raise SystemExit(f"No 1st_test snapshot files found in {a.raw}")

    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(process_file, [(p, a.channel) for p in files], chunksize=8))

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    df["hours"] = (df["time"] - df["time"].iloc[0]).dt.total_seconds() / 3600
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()