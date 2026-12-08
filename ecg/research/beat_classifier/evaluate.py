"""Measure the compact classifier with annotations and detector-triggered windows."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import CLASSES, SYMBOLS, WINDOW, load_model, model_input, normalize, rr_context
from prepare import read_record
from train import predictions, report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "qrs"))
from compare import DETECTORS, add_noise, detect, detection_score, match, native_detectors


def classifier_score(y, pred, eligible):
    matched = report(y, pred)
    # Missed peaks and omitted windows count against class sensitivity.
    matched["all_reference_recall"] = {
        name: float(((y == i) & (pred == i)).sum() / max(eligible[i], 1))
        for i, name in enumerate(CLASSES)
    }
    matched["eligible_reference_counts"] = dict(zip(CLASSES, map(int, eligible)))
    return matched


def evaluate_records(args, model, algorithms, ids, run, noise=None):
    accumulator = {
        name: {"truth": 0, "detected": 0, "errors": {10: [], 30: []}, "pred": [], "labels": [],
               "eligible": np.zeros(len(CLASSES), dtype=int), "time": 0.0, "samples": 0}
        for name in algorithms
    }
    for rid in ids:
        signal, peaks, symbols = read_record(args.data_dir, rid)
        if noise is not None:
            signal = add_noise(signal, args.noise_dir, noise, 12.0)
        ref_labels = np.asarray([SYMBOLS.get(s, -1) for s in symbols])
        eligible = (ref_labels >= 0) & (peaks >= WINDOW // 2) & (peaks + WINDOW // 2 <= len(signal))
        ref_counts = np.bincount(ref_labels[eligible], minlength=len(CLASSES))
        for name, stats in accumulator.items():
            detections, elapsed = detect(signal, name, run)
            stats["samples"] += len(signal)
            stats["time"] += elapsed
            stats["truth"] += len(peaks)
            stats["detected"] += len(detections)
            stats["eligible"] += ref_counts
            for tolerance in stats["errors"]:
                pairs = match(peaks, detections, tolerance)
                left, right = pairs.T
                stats["errors"][tolerance].extend((detections[right] - peaks[left]).tolist())
            pairs = match(peaks, detections, 30)
            left, right = pairs.T
            starts = detections[right] - WINDOW // 2
            valid = eligible[left] & (starts >= 0) & (starts + WINDOW <= len(signal))
            if valid.any():
                raw = signal[starts[valid, None] + np.arange(WINDOW)]
                rr = rr_context(detections)[right[valid]]
                logits = predictions(model, torch.from_numpy(model_input(raw, rr)))
                stats["pred"].extend(logits.argmax(1).tolist())
                stats["labels"].extend(ref_labels[left[valid]].tolist())
    return {
        name: {
            "qrs_50ms": detection_score(s["truth"], s["detected"], s["errors"][10]),
            "qrs_150ms": detection_score(s["truth"], s["detected"], s["errors"][30]),
            "matched_beat_classification": classifier_score(np.array(s["labels"]), np.array(s["pred"]), s["eligible"]),
            "host_detector_us_per_sample": s["time"] * 1e6 / s["samples"],
        } for name, s in accumulator.items()
    }


def compare_legacy(model, dataset):
    demo = ROOT / "arrhythmia_demo"
    spec = importlib.util.spec_from_file_location("legacy_beat_model", demo / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    legacy = module.load_model(demo / "artifacts/beat_cnn_best.pth")
    with np.load(dataset) as data:
        keep = np.isin(data["symbol"], list(module.SYMBOL_TO_CLASS))
        y, raw, rr = data["y"][keep], data["raw"][keep], data["rr"][keep]
    old = predictions(legacy, torch.from_numpy(normalize(raw)[:, None, :])).argmax(1)
    new_logits = predictions(model, torch.from_numpy(model_input(raw, rr)))
    old_scores = report(y, old, CLASSES[:3])
    # The four-way model may still output F. Keep F predictions as errors
    # against the shared N/S/V labels rather than renormalizing the model.
    new_scores = report(y, new_logits.argmax(1))
    new_scores["macro_f1_nsv"] = float(np.mean([new_scores["classes"][c]["f1-score"] for c in CLASSES[:3]]))
    return {"legacy": old_scores, "compact": new_scores}


def plot(result, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    matrix = np.asarray(result["reference_peaks"]["confusion"])
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    ax = axes[0]
    ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    for r, c in np.ndindex(matrix.shape):
        ax.text(c, r, f"{normalized[r,c]:.1%}\n{matrix[r,c]:,}", ha="center", va="center",
                color="white" if normalized[r,c] > 0.60 else "#16324a", fontsize=8)
    ax.set(xticks=range(4), xticklabels=CLASSES, yticks=range(4), yticklabels=CLASSES,
           title="Four-class model on held-out records", xlabel="Predicted", ylabel="Reference")
    ax = axes[1]
    for i, (name, key, color) in enumerate((("Previous CNN", "legacy", "#92aabd"), ("Compact CNN", "compact", "#147b77"))):
        scores = result["same_strict_nsv"][key]["classes"]
        ax.bar(np.arange(3) + (i - 0.5) * 0.34, [scores[c]["recall"] * 100 for c in CLASSES[:3]],
               0.34, color=color, label=name)
    ax.set(xticks=range(3), xticklabels=CLASSES[:3], ylim=(0, 108), ylabel="Recall (%)",
           title="Same 39,340 annotated N/S/V beats")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right")
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_model(args.output / "compact.pth")
    with np.load(HERE / "data/test.npz") as data:
        test_ids = np.unique(data["record"]).tolist()
        logits = predictions(model, torch.from_numpy(model_input(data["raw"], data["rr"])))
        reference = report(data["y"], logits.argmax(1))
    run = native_detectors(args.output)
    result = {"reference_peaks": reference,
              "same_strict_nsv": compare_legacy(model, HERE / "data/test.npz"),
              "detector_pipeline": evaluate_records(args, model, DETECTORS, test_ids, run),
              "test_record_ids": test_ids}
    if args.noise_dir:
        ids = ["100", "200", "232", "233"]
        result["stress"] = {"record_ids": ids, "snr_db": 12, "results": {
            noise: evaluate_records(args, model, DETECTORS, ids, run, noise)
            for noise in (None, "bw", "em", "ma")
        }}
    (args.output / "pipeline_evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot(result, ROOT / "docs/beat-classifier.png")
    for name, row in result["detector_pipeline"].items():
        print(name, row["qrs_150ms"], row["matched_beat_classification"]["all_reference_recall"])


if __name__ == "__main__":
    main()
