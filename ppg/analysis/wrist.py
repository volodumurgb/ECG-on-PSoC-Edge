"""Frozen-configuration test on PhysioNet "Wrist PPG During Exercise" v1.0.0.

    python analysis/wrist.py --out results/wrist
Nothing is tuned here: detector, comparators, matching and regularity threshold are those
chosen on the finger data. Heart rate is the primary measure. Beat F1 is printed next to a
chance control (same detections against the time-reversed ECG beats) because the ECG and
wrist PPG delay is not constant enough here for beat matching to be trusted.
"""
import argparse
import pathlib
import subprocess

import numpy as np
import pandas as pd
import wfdb
from scipy import signal

import common as c
import download
from evaluate import hr

DATA = c.ROOT.parent / "data" / "wrist"
GATE = 0.875
STEP = 20.0  # s between heart-rate samples, as in the finger evaluation
GUESS = 100.0  # bpm; "always answer 100" baseline that any useful detector must beat


def fetch():
    download.BASE = "https://physionet.org/files/wrist/1.0.0/"
    download.OUT = DATA
    DATA.mkdir(parents=True, exist_ok=True)
    listing = download.fetch("SHA256SUMS.txt").read_text()
    sums = dict(line.split()[::-1] for line in listing.splitlines() if line.strip())
    for name, digest in sums.items():
        if name.endswith((".hea", ".dat", ".atr")):
            download.fetch(name, digest)
    return sorted(n[:-4] for n in sums if n.endswith(".hea"))


def load(record):
    r = wfdb.rdrecord(str(DATA / record))
    fs = int(r.fs)
    x = r.p_signal[:, r.sig_name.index("wrist_ppg")]
    # every record ends with up to 1.2 s of missing PPG; trim it, reject gaps anywhere else
    x = x[:np.flatnonzero(np.isfinite(x))[-1] + 1]
    if not np.isfinite(x).all():
        raise ValueError(f"{record}: PPG gap inside the record")
    y = signal.resample_poly(x - x[0], c.FS, fs, padtype="line")
    # one constant gain per record to fill int16 (the detector uses no amplitude thresholds)
    y = np.rint(y * (30000 / np.abs(y).max())).astype("<i2")
    beats = wfdb.rdann(str(DATA / record), "atr").sample / fs
    return y, beats[beats < len(y) / c.FS], fs


def device_status(exe, x):
    """(window end in s, shown HR, regularity) for every analysed window, as the board sends them."""
    out = subprocess.run([str(exe), "--windows"], input=x.tobytes(), capture_output=True,
                         check=True).stdout
    return np.array(out.split(), dtype=float).reshape(-1, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    out = pathlib.Path(parser.parse_args().out)
    exe = c.build_host()
    records, heart = [], []
    for name in fetch():
        subject, activity = name.split("_", 1)
        x, ref, source_fs = load(name)
        # Polarity of this sensor is not documented, so the inverted input is reported too.
        detectors = {
            "device": c.run_c(exe, x),
            "device_flipped_input": c.run_c(exe, -x),
            "msptdfast": c.run_offline(x, "msptdfast"),
            "elgendi": c.run_offline(x, "elgendi"),
        }
        for detector, det in detectors.items():
            lag = c.align(ref, det)
            pairs = c.match(ref, det - lag)
            se, ppv, f1 = c.scores(len(pairs), len(ref), len(det))
            reversed_ref = len(x) / c.FS - ref[::-1]
            control = c.match(reversed_ref, det - c.align(reversed_ref, det))
            chance_f1 = c.scores(len(control), len(ref), len(det))[2]
            errors, guesses = [], []
            for start in np.arange(0, len(x) / c.FS - STEP + 1e-9, STEP):
                truth = hr(ref[(ref >= start) & (ref < start + STEP)])
                errors.append(abs(hr(det[(det >= start) & (det < start + STEP)]) - truth))
                guesses.append(abs(GUESS - truth))
            records.append(dict(chance_f1=chance_f1, window_hr_mae=np.nanmean(errors),
                                constant_guess_mae=np.nanmean(guesses),
                                windows_over_5=np.mean(np.array(errors)[np.isfinite(errors)] > 5),
                                record=name, subject=subject, activity=activity, detector=detector,
                                source_fs=source_fs, seconds=len(x) / c.FS, n_ref=len(ref),
                                n_det=len(det), se=se, ppv=ppv, f1=f1, lag_s=lag))
        # heart rate exactly as the device would show it: latest status sent, against latest ECG beats
        for detector, sent in (("device", x), ("device_flipped_input", -x)):
            status = device_status(exe, sent)
            for t in np.arange(STEP, len(x) / c.FS + 1e-9, STEP):
                seen = status[status[:, 0] <= t]
                shown, share = seen[-1, 1:] if len(seen) else (0.0, 0.0)
                heart.append(dict(record=name, activity=activity, detector=detector, t=t,
                                  shown_hr=shown, regularity=share, ref_hr=hr(ref[ref < t][-9:])))
    out.mkdir(parents=True, exist_ok=True)
    records, heart = pd.DataFrame(records), pd.DataFrame(heart)
    records.to_csv(out / "records.csv", index=False)
    heart.to_csv(out / "heart_rate.csv", index=False)

    print(f"{records.record.nunique()} records, {records.subject.nunique()} subjects, "
          f"{records[records.detector == 'device'].seconds.sum() / 60:.0f} min, "
          f"{records[records.detector == 'device'].n_ref.sum()} ECG beats")
    for column in ("window_hr_mae", "constant_guess_mae"):
        t = records.groupby(["detector", "activity"])[column].mean().unstack()
        t["all"] = records.groupby("detector")[column].mean()
        print(f"\nmean over records, {column} (bpm, 20 s windows)\n{t.round(1)}")
    for column in ("f1", "chance_f1"):
        t = records.groupby(["detector", "activity"])[column].median().unstack() * 100
        t["all"] = records.groupby("detector")[column].median() * 100
        print(f"\nmedian {column} %\n{t.round(1)}")
    worst = records.groupby(["detector"]).f1.agg(["min", "max", "mean"]) * 100
    print(f"\nF1 spread %\n{worst.round(1)}")
    for detector, group in heart.dropna(subset=["ref_hr"]).groupby("detector"):
        for activity, a in [("all", group), *group.groupby("activity")]:
            for label, k in (("shown", a[a.shown_hr > 0]),
                             ("gated", a[(a.shown_hr > 0) & (a.regularity >= GATE)])):
                e = (k.shown_hr - k.ref_hr).abs()
                print(f"HR {detector:20s} {activity:20s} {label:5s} coverage {100 * len(k) / len(a):3.0f}% "
                      f"MAE {e.mean():5.1f} bpm  >5 bpm {100 * (e > 5).mean():4.0f}%")


if __name__ == "__main__":
    main()
