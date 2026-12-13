import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

FS: float = 20000.0
BPFI: float = 296.9


def compute_rms(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr ** 2)))


def compute_excess_kurtosis(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return 0.0
    centered = arr - np.mean(arr)
    var = float(np.mean(centered ** 2))
    if var <= 0.0:
        return 0.0
    fourth = float(np.mean(centered ** 4))
    return float(fourth / (var ** 2) - 3.0)


def compute_env_bpfi(
    x: np.ndarray,
    fs: float = FS,
    bpfi: float = BPFI,
    bp_low: float = 2000.0,
    bp_high: float = 8000.0,
    bg_low: float = 50.0,
    bg_high: float = 1000.0,
    tol_hz: float = 2.0,
) -> float:
    arr = np.asarray(x, dtype=float)
    n = arr.size
    if n < 8:
        return 0.0

    nyq = 0.5 * fs
    sos = butter(4, [bp_low / nyq, bp_high / nyq], btype="bandpass", output="sos")
    x_bp = sosfiltfilt(sos, arr)

    env = np.abs(hilbert(x_bp))
    env_centered = env - np.mean(env)
    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(env_centered * window))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    bg_mask = (freqs >= bg_low) & (freqs <= bg_high)
    if not np.any(bg_mask):
        return 0.0
    bg_median = float(np.median(spectrum[bg_mask]))
    if bg_median <= 0.0:
        return 0.0

    ratios = []
    for f0 in (bpfi, 2.0 * bpfi):
        band_mask = (freqs >= f0 - tol_hz) & (freqs <= f0 + tol_hz)
        peak = float(np.max(spectrum[band_mask])) if np.any(band_mask) else 0.0
        ratios.append(peak / bg_median)

    return float(np.mean(ratios))


def snapshot_features(
    x: np.ndarray,
    fs: float = FS,
    bpfi: float = BPFI,
) -> dict[str, float]:
    return {
        "rms": compute_rms(x),
        "kurtosis": compute_excess_kurtosis(x),
        "env_bpfi": compute_env_bpfi(x, fs=fs, bpfi=bpfi),
    }


extract_snapshot_features = snapshot_features