import torch.nn as nn


class ProjectionHead(nn.Module):


    def __init__(self, input_dim, hidden_dim=1024):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),

            # nn.Linear(hidden_dim, hidden_dim),        # (optional extra layer)
            nn.Linear(hidden_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            # nn.Dropout(0.5),                          # optional dropout

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 256),
        )

    def forward(self, x):
        """Forward pass"""
        return self.proj(x)


class RegressionHead(nn.Module):

    def __init__(self, input_dim=256):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, 128),
            # nn.BatchNorm1d(128),     # optional
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            # nn.Dropout(0.5),         # optional
            nn.Linear(64, 1),
            # nn.Sigmoid()             # optional activation
        )

    def forward(self, x):
        """Forward pass"""
        return self.head(x)
