import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18


def evaluate(
    projection_head, regressor, data_loader,
    contrastive_criterion, regression_criterion, device,
    contrastive_weight=None, regression_weight=None
):
    """
    Evaluate model performance, supporting weighted losses.
    """
    projection_head.eval()
    regressor.eval()
    total_contrastive_loss = 0
    total_regression_loss = 0
    true_qualities = []
    pred_qualities = []
    features_list = []
    total_batches = 0
    
    with torch.no_grad():
        for anchor_features, anchor_qualities, pos_features, pos_qualities, \
            neg_features, neg_qualities in data_loader:

            anchor_features, anchor_qualities = anchor_features.to(device), anchor_qualities.to(device)
            pos_features, pos_qualities = pos_features.to(device), pos_qualities.to(device)
            neg_features, neg_qualities = neg_features.to(device), neg_qualities.to(device)

            # Concatenate all features
            all_features = torch.cat((anchor_features, pos_features, neg_features), dim=0)
            all_qualities = torch.cat((anchor_qualities, pos_qualities, neg_qualities), dim=0)

            # Get projected features
            z = projection_head(all_features)

            # Compute contrastive loss
            contrastive_loss = contrastive_criterion(z, all_qualities)

            # Compute regression prediction on anchors only
            preds = regressor(z[:len(anchor_features)]).squeeze()
            regression_loss = regression_criterion(preds, anchor_qualities)

            # Compute sample weighting
            sample_weights = compute_sample_weights(anchor_qualities).to(device)

            # Apply weighting for optional weighted contrastive loss
            if contrastive_weight is not None:
                contrastive_loss = contrastive_loss * contrastive_weight
            if regression_weight is not None:
                regression_loss = regression_loss * regression_weight
            
            weighted_regression_loss = regression_loss * sample_weights

            # Accumulate losses
            total_contrastive_loss += contrastive_loss.item()
            total_regression_loss += weighted_regression_loss.mean().item()

            # Store true and predicted values
            true_qualities.extend(anchor_qualities.cpu().numpy())
            pred_qualities.extend(preds.cpu().numpy())
            features_list.extend(z[:len(anchor_features)].cpu().numpy())
            total_batches += 1
    
    # Compute averaged losses
    avg_contrastive_loss = total_contrastive_loss / total_batches
    avg_regression_loss = total_regression_loss / total_batches
    
    # Compute regression metrics
    mse = mean_squared_error(true_qualities, pred_qualities)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(true_qualities, pred_qualities)
    r2 = r2_score(true_qualities, pred_qualities)
    
    return (
        avg_contrastive_loss,
        avg_regression_loss,
        mse,
        rmse,
        mae,
        r2,
        np.array(true_qualities),
        np.array(pred_qualities),
        np.array(features_list)
    )


def compute_sample_weights(anchor_qualities):
    """
    Example: Assign sample weight based on quality values.
    """
    weights = [1 if label < 0.1 or label > 0.9 else 0.6 for label in anchor_qualities]
    return torch.tensor(weights, dtype=torch.float32)


def evaluate2(projection_head, regressor, data_loader, regression_criterion, device):
    """
    Evaluate model performance focusing only on regression task.
    (Ignores positive/negative feature pairs)
    """
    projection_head.eval()
    regressor.eval()
    total_regression_loss = 0
    true_qualities = []
    pred_qualities = []
    features_list = []
    total_batches = 0
    
    with torch.no_grad():
        # Ignore positive/negative features
        for anchor_features, anchor_qualities, _, _ in data_loader:
            anchor_features, anchor_qualities = anchor_features.to(device), anchor_qualities.to(device)
            
            z = projection_head(anchor_features)
            preds = regressor(z).squeeze()
            regression_loss = regression_criterion(preds, anchor_qualities)
            
            total_regression_loss += regression_loss.item()
            true_qualities.extend(anchor_qualities.cpu().numpy())
            pred_qualities.extend(preds.cpu().numpy())
            features_list.extend(z.cpu().numpy())
            total_batches += 1
    
    avg_regression_loss = total_regression_loss / total_batches
    mse = mean_squared_error(true_qualities, pred_qualities)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(true_qualities, pred_qualities)
    r2 = r2_score(true_qualities, pred_qualities)
    
    return (
        avg_regression_loss,
        mse,
        rmse,
        mae,
        r2,
        np.array(true_qualities),
        np.array(pred_qualities),
        np.array(features_list)
    )


def plot_tsne(features, qualities, title="t-SNE Visualization of Features"):
    """
    Plot t-SNE visualization of feature embeddings.
    """
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)
    
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1],
                          c=qualities, cmap='viridis')
    plt.colorbar(scatter, label='Quality')
    plt.title(title)
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.savefig(f"{title.replace(' ', '_')}.png")
    plt.close()


def plot_pred_vs_true(true_qualities, pred_qualities, rmse, r2,
                      title="Predictions vs Actual"):
    """
    Plot Predicted vs Actual regression scatter.
    """

    plt.figure(figsize=(8, 6))
    plt.scatter(
        true_qualities, pred_qualities,
        edgecolor='k', s=50, alpha=0.7,
        label=f'$R^2$={r2:.4f}\nRMSE={rmse:.4f}'
    )
    plt.plot(
        [min(true_qualities), max(true_qualities)],
        [min(true_qualities), max(true_qualities)],
        'r--', lw=3
    )
    
    # Labels / Title
    plt.xlabel('Actual Values', fontsize=18)
    plt.ylabel('Predicted Values', fontsize=18)
    plt.title(title, fontsize=18)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    
    # Legend
    plt.legend(fontsize=18)
    
    plt.savefig("vs.png")
    plt.show()
    plt.close()
