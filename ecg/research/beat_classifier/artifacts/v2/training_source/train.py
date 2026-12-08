"""Train the compact beat classifier; select checkpoints using validation only."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from model import BeatCNN, CLASSES, FS, load_model, model_input

HERE = Path(__file__).resolve().parent


def predictions(model, x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in x.split(512)]).numpy()


def report(y, pred, classes=CLASSES):
    ids = np.arange(len(classes))
    return {"count": len(y), "accuracy": float(np.mean(y == pred)),
            "macro_f1": f1_score(y, pred, labels=ids, average="macro", zero_division=0),
            "confusion": confusion_matrix(y, pred, labels=ids).tolist(),
            "classes": classification_report(y, pred, labels=ids, target_names=classes, output_dict=True, zero_division=0)}


def read(path):
    with np.load(path) as data:
        return torch.from_numpy(model_input(data["raw"], data["rr"])), torch.from_numpy(data["y"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--output", type=Path, default=HERE / "artifacts")
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--samples-per-epoch", type=int, default=16384)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261111)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    x, y = read(args.data / "train.npz")
    valid_x, valid_y = read(args.data / "validation.npz")
    counts = torch.bincount(y, minlength=len(CLASSES))
    sampler = WeightedRandomSampler(counts[y].float().pow(-0.70), args.samples_per_epoch, replacement=True)
    batches = DataLoader(TensorDataset(x, y), batch_size=256, sampler=sampler)
    model = BeatCNN()
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs)
    start = time.perf_counter()
    best = -1.0
    history = []
    checkpoint = args.output / "compact.pth"
    for epoch in range(args.epochs):
        model.train()
        for batch, labels in batches:
            offset = int(torch.randint(-8, 9, (1,)))
            wave = F.pad(batch[:, :1], (8, 8), mode="replicate")[:, :, 8 + offset:264 + offset]
            wave = wave + 0.025 * torch.randn_like(wave)
            rr = batch[:, 1:].clone()
            rr += 0.035 * torch.randn((len(batch), 2, 1))
            rr[torch.rand(len(batch)) < 0.05] = 0
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(torch.cat((wave, rr), dim=1)), labels)
            loss.backward()
            optim.step()
        scheduler.step()
        logits = predictions(model, valid_x)
        score = f1_score(valid_y, logits.argmax(axis=1), labels=range(len(CLASSES)), average="macro", zero_division=0)
        history.append({"epoch": epoch + 1, "validation_macro_f1": score})
        print(history[-1], flush=True)
        if score > best:
            best = score
            torch.save({"state": model.state_dict(), "classes": list(CLASSES), "fs": FS,
                        "seed": args.seed, "epoch": epoch + 1}, checkpoint)
    model = load_model(checkpoint)
    test_x, test_y = read(args.data / "test.npz")
    logits = predictions(model, test_x)
    result = {"test_reference_peaks": report(test_y.numpy(), logits.argmax(axis=1)),
              "validation": report(valid_y.numpy(), predictions(model, valid_x).argmax(axis=1)),
              "history": history, "parameters": sum(p.numel() for p in model.parameters()),
              "seed": args.seed, "threads": args.threads, "samples_per_epoch": args.samples_per_epoch,
              "torch": str(torch.__version__), "seconds": time.perf_counter() - start}
    (args.output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
