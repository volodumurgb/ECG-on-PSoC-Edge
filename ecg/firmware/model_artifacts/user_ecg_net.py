# Exact existing ECGNet class copied from pipeline.py; no training or code edits (comments translated).
import torch
import torch.nn as nn

class ECGNet(nn.Module):
    def __init__(self):
        super(ECGNet, self).__init__()
        # Layer 1
        self.conv1 = nn.Conv1d(1, 16, 5, padding=2)
        self.bn1 = nn.BatchNorm1d(16) # Batch Normalization added
        self.pool1 = nn.MaxPool1d(2)
        
        # Layer 2
        self.conv2 = nn.Conv1d(16, 32, 5, padding=2)
        self.bn2 = nn.BatchNorm1d(32) # Batch Normalization added
        self.pool2 = nn.MaxPool1d(2)
        
        # Layer 3
        self.conv3 = nn.Conv1d(32, 64, 5, padding=2)
        self.bn3 = nn.BatchNorm1d(64) # Batch Normalization added
        self.pool3 = nn.MaxPool1d(2)
        
        # Linear layers
        self.fc1 = nn.Linear(64 * 32, 32)
        self.fc2 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Pass through convolution -> batch normalization -> activation -> pooling
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x
