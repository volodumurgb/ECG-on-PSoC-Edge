"""Train the separate N/S/V demo. Select checkpoint using validation only."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from model import BeatCNN, CLASSES, SAMPLE_RATE, normalize_windows

HERE = Path(__file__).resolve().parent


def evaluate(model, x, y, batch=512):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            outputs.append(model(x[start:start + batch]).numpy())
    logits = np.concatenate(outputs)
    pred = logits.argmax(1)
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "confusion_matrix_true_rows_predicted_columns": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
            "per_class": classification_report(y, pred, labels=[0, 1, 2], target_names=CLASSES,
                                                output_dict=True, zero_division=0)}, logits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--samples-per-epoch", type=int, default=18000)
    args = p.parse_args()
    if min(args.epochs, args.patience, args.threads, args.samples_per_epoch) < 1:
        p.error("Counts must be positive")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    output = HERE / "artifacts"
    output.mkdir(exist_ok=True)
    datasets = {}
    for split in ("train", "validation"):
        with np.load(HERE / f"data/{split}.npz") as data:
            datasets[split] = (torch.from_numpy(normalize_windows(data["raw"])[:, None, :]), data["y"].copy())
    x, y = datasets["train"]
    counts = np.bincount(y, minlength=3)
    sampler = WeightedRandomSampler(torch.from_numpy(1.0 / counts[y]), args.samples_per_epoch,
                                    replacement=True, generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(TensorDataset(x, torch.from_numpy(y)), batch_size=256, sampler=sampler, num_workers=0)
    model = BeatCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = torch.nn.CrossEntropyLoss()
    history, best, stale = [], -1.0, 0
    start_time = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for xb, yb in loader:
            # New-model augmentation only: small whole-window centering jitter.
            # Replicate boundaries rather than introducing a circular ECG seam.
            offset = int(torch.randint(-6, 7, ()).item())
            if offset:
                xb = torch.nn.functional.pad(xb, (6, 6), mode="replicate")[:, :, 6 + offset:262 + offset]
                xb = (xb - xb.mean(-1, keepdim=True)) / (xb.std(-1, correction=0, keepdim=True) + 1e-8)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(xb)
        scheduler.step()
        metrics, _ = evaluate(model, *datasets["validation"])
        entry = {"epoch": epoch, "loss": loss_sum / args.samples_per_epoch,
                 "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"]}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if metrics["macro_f1"] > best:
            best, stale = metrics["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "classes": list(CLASSES), "sample_rate": SAMPLE_RATE,
                        "window_samples": 256, "output": "logits", "epoch": epoch, "seed": args.seed},
                       output / "beat_cnn_best.pth")
            (output / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
        else:
            stale += 1
        (output / "training_history.json").write_text(json.dumps(history, indent=2))
        if stale >= args.patience:
            break
    # Load the chosen checkpoint BEFORE opening test data; no test-driven selection.
    from model import load_model
    model = load_model(output / "beat_cnn_best.pth")
    with np.load(HERE / "data/test.npz") as data:
        tx = torch.from_numpy(normalize_windows(data["raw"])[:, None, :])
        ty = data["y"].copy()
        test_metrics, logits = evaluate(model, tx, ty)
        np.savez_compressed(output / "test_predictions.npz", logits=logits, y=ty, record=data["record"], peak=data["peak"])
    checkpoint_sha = hashlib.sha256((output / "beat_cnn_best.pth").read_bytes()).hexdigest()
    report = {"task": "closed-set beat classification: strict N, S, V; not rhythm diagnosis",
              "test": test_metrics, "validation_best_macro_f1": best, "epochs_run": len(history),
              "parameters": sum(p.numel() for p in model.parameters()), "wall_seconds": time.monotonic() - start_time,
              "seed": args.seed, "threads": args.threads, "checkpoint_sha256": checkpoint_sha,
              "dataset_manifest_sha256": hashlib.sha256((HERE / "data/manifest.json").read_bytes()).hexdigest(),
              "torch_version": torch.__version__, "test_used_for_checkpoint_selection": False,
              "evaluation_peaks": "reference annotations; PT jitter/errors not covered",
              "clinical_validation": False, "hardware_deployed": False}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAINING_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
