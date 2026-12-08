"""Score detectors against verified ECG R peaks.

    python analysis/evaluate.py --set dev  --out results/dev  --detectors device base_noinv ...
    python analysis/evaluate.py --set all  --out results/main --detectors device msptdfast elgendi
"""
import argparse
import csv
import pathlib
from multiprocessing import Pool

import numpy as np

import common as c

# Firmware-code variants (compile-time defines). "device" is the shipped configuration.
VARIANTS = {
    "device": (),
    "not_inverted": ("PPG_INVERT=0",),
    "hop_reference": ("PPG_HOP=(24u*PPG_FS/5u)",),
        "win8": ("PPG_WIN_SECONDS=8",),
    "band_0.5_5": ("PPG_LOW_HZ=0.5f", "PPG_HIGH_HZ=5.0f"),
    "band_0.67_4": ("PPG_HIGH_HZ=4.0f",),
    "band_0.9_4": ("PPG_LOW_HZ=0.9f", "PPG_HIGH_HZ=4.0f"),
}
WINDOW = 20.0  # s, analysis window


def hr(times):
    ibi = np.diff(times)
    ibi = ibi[(ibi >= 0.3) & (ibi <= 2.0)]
    return 60.0 / np.median(ibi) if len(ibi) >= 3 else np.nan


def regularity(times):
    """Share of detected intervals within 20 % of the window median; needs no reference."""
    ibi = np.diff(times)
    if len(ibi) < 3:
        return 0.0
    return float(np.mean(np.abs(ibi / np.median(ibi) - 1) <= 0.2))


def one_record(job):
    subject, activity, detectors, channels = job
    signals, ref, acc = c.load(subject, activity)
    records, windows = [], []
    for channel in channels:
        for name in detectors:
            table = None
            if name in VARIANTS:
                table = c.run_c_table(c.ROOT / "build" / f"ppg_host_{name}.exe", signals[channel])
                det = table[:, 0] / c.FS
            else:
                det = c.run_offline(signals[channel], name)
            lag = c.align(ref, det)
            shifted = det - lag
            pairs = c.match(ref, shifted)
            error = np.array([shifted[j] - ref[i] for i, j in pairs])
            se, ppv, f1 = c.scores(len(pairs), len(ref), len(det))
            key = dict(subject=subject, activity=activity, channel=channel, detector=name)
            records.append(dict(
                key, n_ref=len(ref), n_det=len(det), tp=len(pairs), se=se, ppv=ppv, f1=f1, lag_s=lag,
                jitter_ms=1000 * np.median(np.abs(error - np.median(error))) if pairs else np.nan))
            hit_ref = {i for i, _ in pairs}
            hit_det = {j for _, j in pairs}
            for start in np.arange(0, len(signals[channel]) / c.FS - WINDOW + 1e-9, WINDOW):
                r = np.flatnonzero((ref >= start) & (ref < start + WINDOW))
                d = np.flatnonzero((shifted >= start) & (shifted < start + WINDOW))
                chunk = acc[int(start * c.REF_FS):int((start + WINDOW) * c.REF_FS)]
                tp = (sum(i in hit_ref for i in r) + sum(j in hit_det for j in d)) / 2
                # what the device would be showing at the window's end vs the last 8 ECG intervals
                shown_hr = shown_regularity = recent_ref = np.nan
                if table is not None:
                    end = start + WINDOW
                    seen = np.flatnonzero(det < end)
                    shown_hr, shown_regularity = table[seen[-1], 1:] if len(seen) else (0.0, 0.0)
                    recent_ref = hr(ref[ref < det[seen[-1]] - lag + c.TOLERANCE][-9:]) if len(seen) else np.nan
                windows.append(dict(
                    key, shown_hr=shown_hr, shown_regularity=shown_regularity, recent_ref_hr=recent_ref, start_s=start, n_ref=len(r), n_det=len(d),
                    f1=c.scores(tp, len(r), len(d))[2], hr_ref=hr(ref[r]), hr_det=hr(shifted[d]),
                    regularity=regularity(shifted[d]), acc_std_g=float(np.std(chunk))))
    return records, windows


def write(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--detectors", nargs="+", default=["device", "msptdfast", "elgendi"])
    parser.add_argument("--channels", nargs="+", default=c.CHANNELS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    for name in args.detectors:
        if name in VARIANTS:
            c.build_host(name, VARIANTS[name])
    subjects = {"dev": c.DEV, "test": c.TEST, "all": [*c.DEV, *c.TEST]}[args.set]
    jobs = [(s, a, args.detectors, args.channels) for s in subjects for a in c.ACTIVITIES]
    with Pool(args.jobs) as pool:
        results = pool.map(one_record, jobs)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = [row for r, _ in results for row in r]
    write(out / "records.csv", records)
    write(out / "windows.csv", [row for _, w in results for row in w])
    for name in args.detectors:
        for activity in c.ACTIVITIES:
            rows = [r for r in records if r["detector"] == name and r["activity"] == activity]
            print(f"{name:14s} {activity:5s} median F1 over {len(rows)} record-channels: "
                  f"{100 * np.median([r['f1'] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
