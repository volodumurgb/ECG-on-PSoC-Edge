"""Build the R-peak present/absent window dataset (X_data.npy, y_data.npy) from local MIT-BIH.

Same windows as the original dataset for the positive class. The original drew the
negative windows without a seed, so those differ; here they are seeded and repeatable.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import wfdb

DATA = Path(__file__).resolve().parents[3] / "data"
OUTPUT = DATA / "r-peak-windows"
HALF_WINDOW = 128   # 256 samples, 1.28 s at 200 Hz
MIN_DISTANCE = 40   # a negative window is centred more than 200 ms from any annotation


def record_windows(path, rng):
    """Return (positive, negative) Z-scored windows of one WFDB record."""
    signal = resample_poly(wfdb.rdrecord(str(path)).p_signal[:, 0], 200, 360)
    peaks = (wfdb.rdann(str(path), "atr").sample * 200 / 360).astype(int)
    positive = peaks[(peaks >= HALF_WINDOW) & (peaks + HALF_WINDOW < len(signal))]
    candidates = rng.integers(HALF_WINDOW, len(signal) - HALF_WINDOW, 3 * len(peaks))
    far = np.array([np.abs(peaks - index).min() > MIN_DISTANCE for index in candidates])
    def cut(centres):
        windows = np.stack([signal[c - HALF_WINDOW:c + HALF_WINDOW] for c in centres])
        z = (windows - windows.mean(axis=1, keepdims=True)) / (windows.std(axis=1, keepdims=True) + 1e-8)
        return z.astype(np.float32)
    return cut(positive), cut(candidates[far][:len(peaks)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA / "mit-bih-arrhythmia")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    records = sorted(args.data_dir.glob("*.dat"))
    if not records:
        parser.error(f"No MIT-BIH records in {args.data_dir}; download them as described in data/README.md")
    rng = np.random.default_rng(args.seed)
    x, y = [], []
    for record in records:
        for label, windows in zip((1, 0), record_windows(record.with_suffix(""), rng)):
            x.append(windows)
            y.append(np.full(len(windows), label, dtype=np.float32))
    x, y = np.concatenate(x)[:, None, :], np.concatenate(y)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "X_data.npy", x)
    np.save(args.output / "y_data.npy", y)
    print(f"DATASET_OK: {len(records)} records, {int(y.sum())} positive, {int((y == 0).sum())} negative -> {args.output}")


if __name__ == "__main__":
    main()
