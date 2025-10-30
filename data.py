import torch
from torch.utils.data import Dataset
import numpy as np


def load_features_data(file_path):

    data = []
    targets = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            parts = line.strip().split('\t')
            features = [float(x) for x in parts[1].split('<=>')]
            target = float(parts[0].split("\\")[-1].split("_")[0])
            data.append(features)
            targets.append(target)

    return torch.tensor(data, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


class PairedFeatureDataset(Dataset):

    def __init__(self, original_file, quality_threshold=0.3):
        # Load original data
        self.original_features, self.original_qualities = load_features_data(original_file)

        # Using only original data (can extend to include augmented data)
        self.all_features = self.original_features
        self.all_qualities = self.original_qualities

        self.original_size = len(self.original_features)
        self.quality_threshold = quality_threshold

    def __len__(self):
        return len(self.all_features)

    def __getitem__(self, idx):
        anchor_feature = self.all_features[idx]
        anchor_quality = self.all_qualities[idx]

        # ----- Positive sample selection (closest quality) -----
        quality_diff = torch.abs(self.all_qualities - anchor_quality)

        # Candidates whose quality difference < threshold and not itself
        pos_candidates = torch.where(
            (quality_diff < self.quality_threshold)
            & (torch.arange(len(self.all_features)) != idx)
        )[0]

        # In case no valid positive sample exists, fall back to self
        if len(pos_candidates) == 0:
            pos_idx = idx   # fallback (not meaningful, but avoids crash)
        else:
            pos_idx = np.random.choice(pos_candidates.numpy())

        pos_feature = self.all_features[pos_idx]
        pos_quality = self.all_qualities[pos_idx]

        # ----- Negative sample selection -----
        neg_candidates = torch.where(
            torch.abs(self.all_qualities - anchor_quality) >= self.quality_threshold
        )[0]

        # Randomly select negative sample
        neg_idx = np.random.choice(neg_candidates.numpy())
        neg_feature = self.all_features[neg_idx]
        neg_quality = self.all_qualities[neg_idx]

        return (
            anchor_feature, anchor_quality,
            pos_feature, pos_quality,
            neg_feature, neg_quality
        )
