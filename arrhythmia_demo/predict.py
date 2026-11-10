"""Classify reference-centered beats from a local WFDB recording on the PC."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch
import wfdb
from model import CLASSES, SYMBOL_TO_CLASS, load_model, normalize_windows

HERE = Path(__file__).resolve().parent


def predict_window(raw_int16, model=None):
    """Reusable PC entry point: raw signed int16, 200 Hz, R at index 128."""
    raw = np.asarray(raw_int16)
    if raw.shape != (256,) or raw.dtype != np.int16:
        raise ValueError("Expected shape (256,) and dtype int16")
    if raw.min() == raw.max():
        raise ValueError("Constant signal: no usable beat; the model has no noise class")
    model = model if model is not None else load_model(HERE / "artifacts/beat_cnn_best.pth")
    with torch.inference_mode():
        scores = torch.softmax(model(torch.from_numpy(normalize_windows(raw)[None, None, :])), dim=1)[0].numpy()
    label = int(scores.argmax())
    return {"class_id": label, "class": CLASSES[label], "score": float(scores[label]),
            "scores": {name: float(scores[i]) for i, name in enumerate(CLASSES)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", default="200", help="WFDB record ID; reference annotations are required")
    p.add_argument("--data-dir", type=Path, default=HERE.parent / "benchmark-qrs-detectors/data/mit-bih-arrhythmia")
    p.add_argument("--output", type=Path, default=HERE / "artifacts/demo_predictions.csv")
    p.add_argument("--limit", type=int, default=100)
    args = p.parse_args()
    if args.limit < 1:
        p.error("--limit must be positive")
    torch.set_num_threads(4)
    base = args.data_dir / args.record
    record = wfdb.rdrecord(str(base))
    if record.fs != 360 or "MLII" not in record.sig_name:
        raise ValueError("Expected MIT-BIH 360 Hz with an MLII channel")
    signal = resample_poly(record.p_signal[:, record.sig_name.index("MLII")], 5, 9)
    raw = np.rint(signal * 1024)
    if not np.isfinite(raw).all() or raw.min() < -32768 or raw.max() > 32767:
        raise ValueError("Signal exceeds signed int16 range")
    raw = raw.astype(np.int16)
    ann = wfdb.rdann(str(base), "atr")
    model = load_model(HERE / "artifacts/beat_cnn_best.pth")
    rows = []
    for sample, symbol in zip(ann.sample, ann.symbol):
        if symbol not in SYMBOL_TO_CLASS:
            continue
        peak = int(sample) * 5 // 9
        if peak < 128 or peak + 128 > len(raw):
            continue
        result = predict_window(raw[peak - 128:peak + 128], model)
        row = {"record": args.record, "time_s": peak / 200, "reference_symbol": symbol,
               "reference_class": CLASSES[SYMBOL_TO_CLASS[symbol]], "predicted_class": result["class"],
               **{f"score_{name}": result["scores"][name] for name in CLASSES}}
        rows.append(row)
        print(f"{row['time_s']:8.3f}s  reference={row['reference_class']}  predicted={row['predicted_class']}  score={result['score']:.3f}")
        if len(rows) >= args.limit:
            break
    if not rows:
        raise ValueError("No eligible beats")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"SAVED: {args.output.resolve()}")
    print("Scores are uncalibrated model outputs; reference-centered offline demonstration.")


if __name__ == "__main__":
    main()
