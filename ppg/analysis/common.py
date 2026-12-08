"""Data loading, detectors and beat matching shared by evaluation, tests and board replay."""
import pathlib
import subprocess

import numpy as np
import wfdb
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "ptt"
FS = 100                # detector input rate, Hz
REF_FS = 500            # dataset rate, Hz
TOLERANCE = 0.150       # s, beat match tolerance (Charlton et al. 2022)
CHANNELS = [f"pleth_{i}" for i in range(1, 7)]
ACTIVITIES = ["sit", "walk", "run"]
DEV = range(1, 12)      # subjects used to choose settings
TEST = range(12, 23)    # held-out subjects


def load(subject, activity):
    """Return {channel: int16 @100 Hz}, R-peak times (s), accelerometer magnitude @500 Hz (g)."""
    base = str(DATA / f"s{subject}_{activity}")
    raw = wfdb.rdrecord(base, physical=False)
    names = raw.sig_name
    signals = {}
    for channel in CHANNELS:
        x = raw.d_signal[:, names.index(channel)].astype(float)
        # remove the offset first so the resampler sees no edge step; x4 keeps resampling fractions
        y = signal.resample_poly(x - x[0], 1, REF_FS // FS, padtype="line") * 4.0
        signals[channel] = np.clip(np.rint(y), -32768, 32767).astype("<i2")
    beats = wfdb.rdann(base, "atr").sample / REF_FS
    acc = wfdb.rdrecord(base, channel_names=["a_x", "a_y", "a_z"]).p_signal
    return signals, beats, np.linalg.norm(acc, axis=1)


def build_host(name="default", defines=()):
    exe = ROOT / "build" / f"ppg_host_{name}.exe"
    exe.parent.mkdir(exist_ok=True)
    subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    f"-I{ROOT / 'src'}", *[f"-D{d}" for d in defines],
                    str(ROOT / "src" / "ppg_beat.c"), str(ROOT / "host" / "host.c"),
                    "-o", str(exe), "-lm"], check=True)
    return exe


def run_c(exe, x, flush=True):
    """Peak times (s) from the C detector, exactly the firmware code path."""
    return run_c_table(exe, x, flush)[:, 0] / FS


def run_c_table(exe, x, flush=True):
    """Rows of (peak index, reported heart rate, reported regularity)."""
    command = [str(exe)] + ([] if flush else ["--no-flush"])
    out = subprocess.run(command, input=np.asarray(x, "<i2").tobytes(),
                         capture_output=True, check=True).stdout
    return np.array(out.split(), dtype=float).reshape(-1, 3)


def run_offline(x, method):
    """Offline comparators (neurokit2): zero-phase filtering over the whole record."""
    from neurokit2.ppg import ppg_findpeaks
    low = {"msptdfast": 0.67, "elgendi": 0.5}[method]
    sos = signal.butter(2, [low, 8.0], "bandpass", fs=FS, output="sos")
    y = signal.sosfiltfilt(sos, -np.asarray(x, float))
    return np.asarray(ppg_findpeaks(y, sampling_rate=FS, method=method)["PPG_Peaks"]) / FS


def match(ref, det, tolerance=TOLERANCE):
    """One-to-one in-order matching. Returns index pairs (ref_i, det_i)."""
    pairs, i, j = [], 0, 0
    while i < len(ref) and j < len(det):
        d = det[j] - ref[i]
        if d < -tolerance:
            j += 1
        elif d > tolerance:
            i += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return pairs


def align(ref, det):
    """Constant ECG-to-PPG delay maximising matches (20 ms steps, -0.2..1.0 s).

    Narrower than the +/-10 s of Charlton et al. so the lag cannot slip by whole beats.
    Ties resolve to the lag with the smallest median residual.
    """
    best = None
    for lag in np.arange(-0.2, 1.0001, 0.02):
        pairs = match(ref, det - lag)
        residual = np.median([abs(det[j] - lag - ref[i]) for i, j in pairs]) if pairs else 9.0
        key = (len(pairs), -residual)
        if best is None or key > best[0]:
            best = (key, lag)
    return best[1]


def scores(tp, n_ref, n_det):
    se = tp / n_ref if n_ref else 0.0
    ppv = tp / n_det if n_det else 0.0
    return se, ppv, 2 * tp / (n_ref + n_det) if n_ref + n_det else 0.0
