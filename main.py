import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
from data import PairedFeatureDataset
from models import ProjectionHead, RegressionHead
from per_sample_loss import SupConLossPerAnchor
from train import train
from evaluate import evaluate, plot_tsne, plot_pred_vs_true

def load_dataloaders_from_folder(folder_path, batch_size=64):
    """从文件夹读取所有txt文件，生成 DataLoader 列表"""
    dataloaders = {}
    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            file_path = os.path.join(folder_path, file)
            dataset = PairedFeatureDataset(file_path)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            dataloaders[file] = loader
    return dataloaders

def main(val_folder=None, test_folder=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] device = {device}")

    # 加载训练集（主训练集）
    # dataset = PairedFeatureDataset(
        # r'E:\2_Prediction_of _Survival_Rate\1_method_1\pro_method\encoding_dataset\new_data-513-1.txt'
    # )
    dataset = PairedFeatureDataset(
        r'E:\2_Prediction_of _Survival_Rate\1_method_1\pro_method\encoding_dataset\new_data-611.txt'
    )

    # 随机划分训练集、验证集
    indices = np.arange(len(dataset))
    np.random.shuffle(indices)
    train_size = int(0.95 * len(dataset))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    # 加载自定义测试集/验证集（从文件夹）
    custom_val_loaders = load_dataloaders_from_folder(val_folder) if val_folder else {}
    custom_test_loaders = load_dataloaders_from_folder(test_folder) if test_folder else {}

    # 模型
    projection_head = ProjectionHead(input_dim=dataset.all_features.shape[1]).to(device)
    regressor = RegressionHead().to(device)

    optimizer = optim.Adam(list(projection_head.parameters()) + list(regressor.parameters()), 
                           lr=0.0001, weight_decay=1e-4)
    contrastive_criterion = SupConLossPerAnchor()
    regression_criterion = nn.MSELoss()

    # 训练
    train(projection_head, regressor, train_loader, val_loader, 
          contrastive_criterion, regression_criterion, optimizer, device, epochs=800)

    # 评估自定义验证集
    for name, loader in custom_val_loaders.items():
        print(f"\nEvaluating on Validation Set: {name}")
        results = evaluate(projection_head, regressor, loader, contrastive_criterion, regression_criterion, device)
        _, _, mse, rmse, mae, r2, true, pred, features = results
        print(f"Val Set {name} — MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        plot_tsne(features, true, f"t-SNE Visualization - Val {name}")
        plot_pred_vs_true(true, pred, rmse, r2, f"Predictions vs Actual - Val {name}")

    # 评估自定义测试集
    for name, loader in custom_test_loaders.items():
        print(f"\nEvaluating on Test Set: {name}")
        results = evaluate(projection_head, regressor, loader, contrastive_criterion, regression_criterion, device)
        _, _, mse, rmse, mae, r2, true, pred, features = results
        print(f"Test Set {name} — MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        plot_tsne(features, true, f"t-SNE Visualization - Test {name}")
        plot_pred_vs_true(true, pred, rmse, r2, f"Predictions vs Actual - Test {name}")

if __name__ == "__main__":
    # 示例用法（从两个文件夹加载验证集和测试集）
    main(
        val_folder=r"encoding_dataset\val", 
        test_folder=r"encoding_dataset\test"
    )
