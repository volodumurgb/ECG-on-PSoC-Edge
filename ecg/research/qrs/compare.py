"""One-to-one QRS scoring and shared host bindings for the embedded detectors."""

import ctypes as ct
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
from wfdb import rdrecord
from wfdb.processing import xqrs_detect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DETECTORS = ("pan-tompkins", "hamilton", "xqrs")


def native_detectors(output):
    library = output / "qrs_host.dll"
    fw = ROOT / "firmware/proj_cm33_ns"
    subprocess.run(["gcc", "-O3", "-shared", str(HERE / "host.c"), str(fw / "PanTompkins.c"),
                    str(fw / "qrs/hamilton.c"), "-o", str(library), "-lm"], check=True)
    run = ct.CDLL(str(library)).ecg_detect
    run.argtypes = [np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS"), ct.c_size_t,
                    np.ctypeslib.ndpointer(np.uintp, flags="C_CONTIGUOUS"), ct.c_int]
    run.restype = ct.c_size_t
    return run


def detect(signal, algorithm, run):
    start = perf_counter()
    if algorithm == "xqrs":
        peaks = xqrs_detect(signal.astype(np.float64) / 1024, fs=200, verbose=False)
    else:
        results = np.empty(len(signal), dtype=np.uintp)
        count = run(signal, len(signal), results, int(algorithm == "hamilton"))
        peaks = results[:count]
    elapsed = perf_counter() - start
    return np.unique(peaks.astype(np.int64)), elapsed


def match(reference, detected, tolerance):
    """Chronological one-to-one matching within tolerance, in samples."""
    i = j = 0
    pairs = []
    while i < len(reference) and j < len(detected):
        delta = detected[j] - reference[i]
        if delta < -tolerance:
            j += 1
        elif delta > tolerance:
            i += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def detection_score(truth_count, pred_count, errors):
    tp = len(errors)
    return {"reference": truth_count, "detected": pred_count, "matched": tp,
            "sensitivity": tp / max(truth_count, 1), "precision": tp / max(pred_count, 1),
            "f1": 2 * tp / max(truth_count + pred_count, 1),
            "median_abs_error_ms": float(np.median(np.abs(errors)) * 5) if tp else None}


def add_noise(signal, folder, record, snr_db):
    data = rdrecord(str(folder / record), channels=[0])
    noise = resample_poly(data.p_signal[:, 0], 5, 9)[:len(signal)]
    if len(noise) != len(signal):
        raise ValueError(f"Noise track {record} is shorter than the ECG")
    noise -= noise.mean()
    scale = np.std(signal) / (np.std(noise) * 10 ** (snr_db / 20))
    return np.ascontiguousarray(np.clip(np.rint(signal + noise * scale), -32768, 32767), dtype=np.int16)
