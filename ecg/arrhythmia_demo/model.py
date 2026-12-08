"""Separate experimental beat classifier; does not load the R-presence model."""
import numpy as np
import torch
from torch import nn

SAMPLE_RATE = 200
WINDOW = 256
CLASSES = ("N", "S", "V")
# Intentionally NOT the full AAMI reduction: N contains only annotation N.
SYMBOL_TO_CLASS = {"N": 0, "A": 1, "a": 1, "J": 1, "S": 1, "V": 2, "E": 2}


def normalize_windows(raw):
    """Same double-precision population Z-score as the existing MCU wrapper."""
    x = np.asarray(raw, dtype=np.float64)
    if x.shape[-1] != WINDOW or not np.isfinite(x).all():
        raise ValueError("Expected finite windows of 256 samples")
    x = (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-8)
    return x.astype(np.float32)


class BeatCNN(nn.Module):
    """Existing project's layer topology, newly trained three-logit output head.

    Input NCL [batch,1,256]. Output [batch,3] logits, not probabilities.
    This is a NEW model/checkpoint, separate from ECGNet's one-sigmoid output.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, 5, padding=2)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 32, 5, padding=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.conv3 = nn.Conv1d(32, 64, 5, padding=2)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 32, 32)
        self.fc2 = nn.Linear(32, 3)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = x.reshape(x.shape[0], -1)
        return self.fc2(self.relu(self.fc1(x)))


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != list(CLASSES) or checkpoint["sample_rate"] != SAMPLE_RATE:
        raise ValueError("Incompatible checkpoint contract")
    model = BeatCNN()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()
