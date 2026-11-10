"""Prepare subject-disjoint MIT-BIH data. Keep downloaded records outside Git."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import wfdb

from model import BEATS, CLASSES, SYMBOLS, WINDOW, rr_context

HERE = Path(__file__).resolve().parent
SPLIT_MANIFEST = HERE.parents[1] / "arrhythmia_demo/data/manifest.json"


def read_record(data_dir, record_id):
    base = str(data_dir / record_id)
    record = wfdb.rdrecord(base)
    if record.fs != 360 or "MLII" not in record.sig_name:
        raise ValueError(f"Expected 360 Hz MLII in {record_id}")
    lead = record.sig_name.index("MLII")
    if record.units[lead] != "mV":
        raise ValueError(f"Expected mV in {record_id}")
    signal = resample_poly(record.p_signal[:, lead], 5, 9)
    counts = np.rint(signal * 1024)
    if not np.isfinite(counts).all() or counts.min() < -32768 or counts.max() > 32767:
        raise ValueError(f"Invalid int16 signal in {record_id}")
    ann = wfdb.rdann(base, "atr")
    is_beat = np.isin(ann.symbol, sorted(BEATS))
    return counts.astype(np.int16), ann.sample[is_beat] * 5 // 9, np.asarray(ann.symbol)[is_beat]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", default=HERE / "data", type=Path)
    args = parser.parse_args()
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    splits = manifest["split_records"]
    # Reserve a record with bundle branch block annotations for validation.
    # Keep the prior test set and all patient boundaries unchanged.
    splits["train"] = sorted((set(splits["train"]) - {"118"}) | {"208"})
    splits["validation"] = sorted((set(splits["validation"]) - {"208"}) | {"118"})
    records = sorted(set().union(*splits.values()))
    subjects = [{("201" if r == "202" else r) for r in records} for records in splits.values()]
    if sum(map(len, subjects)) != len(set().union(*subjects)):
        raise ValueError("Patient leakage across splits")
    if args.download:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        wfdb.dl_database("mitdb", str(args.data_dir), records=records, annotators=["atr"])
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"source": manifest["source"], "license": manifest["license"],
               "split_records": splits, "symbol_to_class": SYMBOLS, "counts": {}}
    for name, ids in splits.items():
        raw, rr, y, record, peak, symbol = [], [], [], [], [], []
        for rid in ids:
            signal, peaks, symbols = read_record(args.data_dir, rid)
            for p, s, context in zip(peaks, symbols, rr_context(peaks)):
                first = p - WINDOW // 2
                if s not in SYMBOLS or first < 0 or first + WINDOW > len(signal):
                    continue
                raw.append(signal[first:first + WINDOW])
                rr.append(context)
                y.append(SYMBOLS[s])
                record.append(rid)
                peak.append(p)
                symbol.append(s)
        np.savez_compressed(args.output / f"{name}.npz", raw=np.stack(raw), rr=np.stack(rr),
                            y=y, record=record, peak=peak, symbol=symbol)
        summary["counts"][name] = dict(Counter(CLASSES[i] for i in y))
        print(name, summary["counts"][name], flush=True)
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
