import torch
import torch.nn as nn


class ActionMLP(nn.Module):
    """Course baseline MLP. Input (B, 30, F) is flattened, so the frame axis is gone after layer 1."""

    def __init__(self, input_size=30 * 99, num_classes=5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN(nn.Module):
    """1D-CNN over time. Conv1d wants (B, channels, length), so (B, 30, F) -> (B, F, 30)."""

    def __init__(self, n_features=99, num_classes=5, hidden=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),   # frame axis is pooled away here
        )
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        h = self.conv(x.permute(0, 2, 1))
        return self.fc(h.squeeze(-1))


def build_model(kind, seq_len, n_features, num_classes):
    if kind == "cnn":
        return ActionCNN(n_features, num_classes)
    return ActionMLP(seq_len * n_features, num_classes)
