import torch
import torch.nn as nn
import torch.nn.functional as F

class SupConLossPerAnchor(nn.Module):
    def __init__(self, temperature=0.7):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels, return_per_sample=False):
        features = F.normalize(features, dim=1)
        sim_matrix = torch.matmul(features, features.T) / self.temperature
        sim_matrix = sim_matrix - sim_matrix.max(dim=1, keepdim=True)[0]  # numerical stability

        labels = labels.view(-1, 1)
        # sim_labels = (torch.abs(labels - labels.T) < 0.1).float()
        beta = 40
        sim_labels = torch.exp(-beta * (labels - labels.T).pow(2))  # shape (N, N)
        mask = 1 - torch.eye(len(features), device=features.device)

        pos_mask = sim_labels * mask
        neg_mask = (1 - sim_labels) * mask

        exp_sim = torch.exp(sim_matrix)
        pos_sum = (exp_sim * pos_mask).sum(dim=1)
        neg_sum = (exp_sim * neg_mask).sum(dim=1)

        denom = (pos_sum + neg_sum).clamp_min(1e-6)
        per_sample_loss = -torch.log((pos_sum / denom).clamp_min(1e-6))  # shape (batch_size,)

        if return_per_sample:
            return per_sample_loss  # one loss for each sample
        else:
            return per_sample_loss.mean()  # original, return mean
