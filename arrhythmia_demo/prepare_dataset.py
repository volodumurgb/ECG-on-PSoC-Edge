"""Build a reproducible, subject-disjoint MIT-BIH demo dataset from WFDB files."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import wfdb
from model import CLASSES, SAMPLE_RATE, WINDOW, SYMBOL_TO_CLASS

HERE = Path(__file__).resolve().parent
DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
VALIDATION = {"108", "114", "208", "220"}
# PhysioNet identifies records 201 and 202 as the SAME person. Keep both in train.
SPLITS = {"train": sorted((set(DS1) | {"202"}) - VALIDATION),
          "validation": sorted(VALIDATION), "test": sorted(set(DS2) - {"202"})}


def subject(record):
    return "201_202" if record in ("201", "202") else record


def validate_splits():
    groups = {k: {subject(r) for r in v} for k, v in SPLITS.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if groups[a] & groups[b]:
            raise ValueError(f"Subject leakage: {a}/{b}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent / "benchmark-qrs-detectors/data/mit-bih-arrhythmia")
    args = parser.parse_args()
    validate_splits()
    output = HERE / "data"
    output.mkdir(exist_ok=True)
    manifest = {"source": "https://physionet.org/content/mitdb/1.0.0/", "license": "ODC-By-1.0",
                "classes": list(CLASSES), "symbol_to_class": SYMBOL_TO_CLASS,
                "split_records": SPLITS, "subject_201_202_grouped": True,
                "paced_records_excluded": ["102", "104", "107", "217"],
                "sample_rate": SAMPLE_RATE, "window": WINDOW, "adc_counts_per_mV": 1024,
                "centering": "reference annotation at index 128; no PT detection in this evaluation",
                "preprocessing": "resample_poly 5/9, round(mV*1024), float64 population z-score +1e-8 -> float32",
                "full_aami_mapping": False, "records": {}, "splits": {}}
    for split, records in SPLITS.items():
        windows, labels, ids, peaks, symbols = [], [], [], [], []
        excluded = Counter()
        for record_id in records:
            base = args.data_dir / record_id
            for extension in (".hea", ".dat", ".atr"):
                if not base.with_suffix(extension).is_file():
                    raise FileNotFoundError(base.with_suffix(extension))
            record = wfdb.rdrecord(str(base))
            if record.fs != 360:
                raise ValueError(f"Unexpected MIT-BIH sample rate {record.fs}")
            # Select MLII explicitly; record 114 has the channels reversed.
            if "MLII" not in record.sig_name:
                raise ValueError(f"No MLII lead in record {record_id}: {record.sig_name}")
            channel = record.sig_name.index("MLII")
            if record.units[channel] != "mV":
                raise ValueError(f"Unexpected units {record.units}")
            signal = resample_poly(record.p_signal[:, channel], 5, 9)
            raw = np.rint(signal * 1024)
            if not np.isfinite(raw).all() or raw.min() < -32768 or raw.max() > 32767:
                raise ValueError(f"Input cannot be represented as int16: {record_id}")
            raw = raw.astype(np.int16)
            ann = wfdb.rdann(str(base), "atr")
            for sample, symbol in zip(ann.sample, ann.symbol):
                if symbol not in SYMBOL_TO_CLASS:
                    excluded[symbol] += 1
                    continue
                peak = int(sample) * 5 // 9
                first = peak - WINDOW // 2
                if first < 0 or first + WINDOW > len(raw):
                    excluded["boundary"] += 1
                    continue
                windows.append(raw[first:first + WINDOW].copy())
                labels.append(SYMBOL_TO_CLASS[symbol])
                ids.append(record_id)
                peaks.append(peak)
                symbols.append(symbol)
            manifest["records"][record_id] = {
                "lead": record.sig_name[channel], "channel_index": channel,
                "sha256": {ext: hashlib.sha256(base.with_suffix(ext).read_bytes()).hexdigest()
                           for ext in (".hea", ".dat", ".atr")}}
        path = output / f"{split}.npz"
        np.savez_compressed(path, raw=np.stack(windows), y=np.array(labels, dtype=np.int64),
                            record=np.array(ids), peak=np.array(peaks, dtype=np.int64), symbol=np.array(symbols))
        counts = {c: labels.count(i) for i, c in enumerate(CLASSES)}
        if min(counts.values()) == 0:
            raise ValueError(f"Missing a class in {split}: {counts}")
        manifest["splits"][split] = {"counts": counts, "excluded_annotations": dict(excluded),
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f"{split}: {counts}", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("DATASET_OK: disjoint subjects, including the 201/202 exception")


if __name__ == "__main__":
    main()
