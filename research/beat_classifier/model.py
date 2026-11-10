"""Small single-lead classifier with causal RR context."""

import numpy as np
import torch
from torch import nn

FS = 200
WINDOW = 256
CLASSES = ("N", "S", "V", "B")
SYMBOLS = {symbol: i for i, group in enumerate(("Nej", "AaJS", "VE", "LR")) for symbol in group}
BEATS = set("NLRBAaJSVErFejn/fQ?")
CHANNELS = (8, 12, 16)
KERNELS = (7, 5, 5)
POOLS = (2, 2, 4)


class BeatCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(*[
            nn.Sequential(nn.Conv1d(cin, cout, kernel, padding=kernel // 2),
                          nn.BatchNorm1d(cout), nn.ReLU(), nn.MaxPool1d(pool))
            for cin, cout, kernel, pool in zip((3,) + CHANNELS, CHANNELS, KERNELS, POOLS)
        ])
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * 16, 24), nn.ReLU(), nn.Linear(24, len(CLASSES)))

    def forward(self, x):
        return self.head(self.blocks(x))


def normalize(raw):
    raw = np.asarray(raw, dtype=np.float64)
    return ((raw - raw.mean(axis=-1, keepdims=True)) /
            (raw.std(axis=-1, keepdims=True) + 1e-8)).astype(np.float32)


def rr_context(peaks):
    """Preceding interval and causal EMA, in samples, before the current update."""
    mean = np.float32(0)
    context = np.zeros((len(peaks), 2), dtype=np.float32)
    for i, rr in enumerate(np.diff(peaks), start=1):
        if rr <= 0:
            continue
        context[i] = (rr, int((mean or rr) + 0.5))
        if 50 <= rr <= 500:
            mean = np.float32(mean + (np.float32(rr) - mean) / 8) if mean else np.float32(rr)
    return context


def rr_channels(rr):
    rr = np.asarray(rr, dtype=np.float32)
    features = np.zeros_like(rr)
    known = (rr[:, 0] > 0) & (rr[:, 1] > 0)
    features[known, 0] = np.clip(rr[known, 0] / rr[known, 1], 0.25, 2.5) - 1
    features[known, 1] = np.clip(rr[known, 0] / FS, 0.25, 2.5) - 1
    return features


def model_input(raw, rr):
    morphology = normalize(raw)
    timing = np.broadcast_to(rr_channels(rr)[:, :, None], (len(rr), 2, WINDOW))
    return np.concatenate((morphology[:, None, :], timing), axis=1)


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["classes"] != list(CLASSES) or saved["fs"] != FS:
        raise ValueError("Unsupported model contract")
    model = BeatCNN()
    model.load_state_dict(saved["state"])
    return model.eval()
