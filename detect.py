import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, r2_score
from collections import defaultdict
from PIL import Image
import timm
import matplotlib.pyplot as plt
import pandas as pd
from torchvision import transforms
from models import ProjectionHead, RegressionHead
import PIL.Image as I
import random

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 16

# -------------------- Image Encoding Function -------------------- #
def encode_images(model, img_transform, data_path):
    """
    Encode images into feature vectors + extract labels + filenames.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    features, labels, filenames = [], [], []
    with torch.no_grad():
        for img_name in sorted(os.listdir(data_path)):

            if not img_name.lower().endswith(('.jpg', '.JPG', '.png', '.bmp', '.gif')):
                continue

            label = img_name.split('_')[0]

            img = Image.open(os.path.join(data_path, img_name)).convert('RGB')
            img_tensor = img_transform(img).unsqueeze(0).to(device)
            feature = model(img_tensor).cpu().numpy().astype('float32')

            features.append(feature[0])
            labels.append(label)
            filenames.append(img_name)

    return np.array(features), np.array(labels), filenames


# -------------------- Grouping + Statistics + Visualization -------------------- #
def group_by_filename(filenames, group_indices=[1], delimiter='_'):
    """
    Group samples according to filename components.
    group_indices: list of indices in filename split
    """
    groups = defaultdict(list)
    for i, fname in enumerate(filenames):
        parts = os.path.basename(fname).split(delimiter)
        if len(parts) > max(group_indices):
            key = '_'.join([parts[i] for i in group_indices])
            groups[key].append(i)
    return groups


def group_avg_stats(groups, true_vals, pred_vals):
    """
    Compute group-wise mean actual / predicted values.
    """
    avg_actuals, avg_preds, group_names = [], [], []
    for group, indices in groups.items():
        group_names.append(group)
        avg_actuals.append(np.mean([true_vals[i] for i in indices]))
        avg_preds.append(np.mean([pred_vals[i] for i in indices]))
    return np.array(avg_actuals), np.array(avg_preds), group_names


def plot_group_averages_with_metrics(avg_actuals, avg_predicteds, group_keys, overall_r2, overall_rmse):
    """
    Barplot: group-level actual vs predicted + metrics
    """
    x = np.arange(len(group_keys))
    width = 0.35
    plt.figure(figsize=(14, 8))
    plt.bar(x - width / 2, avg_actuals, width, label='Avg_actuals', color='green')
    plt.bar(x + width / 2, avg_predicteds, width, label='Avg_predicteds', color='orange')
    plt.xlabel('Group', fontsize=18)
    plt.ylabel('Avg', fontsize=18)
    plt.title('Avg_actuals VS Avg_predicteds', fontsize=22)
    plt.xticks(x, group_keys, fontsize=16, rotation=45)
    plt.yticks(fontsize=16)
    plt.legend(fontsize=16)

    plt.text(
        0.95, 0.95,
        f'R²: {overall_r2:.4f}\nRMSE: {overall_rmse:.4f}',
        transform=plt.gca().transAxes,
        fontsize=16,
        va='top',
        ha='right',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.5)
    )
    plt.tight_layout()
    plt.show()


def plot_group_scatter_with_metrics(avg_actuals, avg_predicteds, group_keys, overall_r2, overall_rmse):
    """
    Scatter: group-level actual vs predicted + identity line + labels
    """
    plt.figure(figsize=(10, 8))
    plt.scatter(avg_actuals, avg_predicteds, edgecolor='k', s=100, alpha=0.7, color='skyblue')

    for i, group in enumerate(group_keys):
        plt.text(avg_actuals[i], avg_predicteds[i], group, fontsize=12, ha='right', va='bottom')

    min_val = min(avg_actuals.min(), avg_predicteds.min())
    max_val = max(avg_actuals.max(), avg_predicteds.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=3)

    plt.text(
        0.05, 0.95,
        f'R²: {overall_r2:.4f}\nRMSE: {overall_rmse:.4f}',
        transform=plt.gca().transAxes,
        fontsize=22,
        va='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.5)
    )
    plt.title('Group Average Predictions vs Actual', fontsize=24)
    plt.xlabel('Average Actual Values', fontsize=24)
    plt.ylabel('Average Predicted Values', fontsize=24)
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)

    plt.tight_layout()
    plt.show()


def plot_avg_bin_rmse(avg_actuals, avg_predicteds, num_bins=5):
    """
    Compute RMSE per value range bin and visualize.
    """
    min_val = np.min(avg_actuals)
    max_val = np.max(avg_actuals)
    bins = np.linspace(min_val, max_val, num_bins + 1)
    bin_rmse = []

    for i in range(num_bins):
        bin_mask = (avg_actuals >= bins[i]) & (avg_actuals < bins[i + 1])
        avg_act_bin = avg_actuals[bin_mask]
        avg_pred_bin = avg_predicteds[bin_mask]
        if len(avg_act_bin) > 0:
            mse_bin = mean_squared_error(avg_act_bin, avg_pred_bin)
            rmse_bin = np.sqrt(mse_bin)
            bin_rmse.append((bins[i], bins[i + 1], rmse_bin))
        else:
            bin_rmse.append((bins[i], bins[i + 1], np.nan))

    for start, end, rmse_val in bin_rmse:
        print(f'Avg value range [{start:.2f}, {end:.2f}) RMSE: {rmse_val:.4f}')

    bin_starts = [b[0] for b in bin_rmse]
    bin_ends = [b[1] for b in bin_rmse]
    bin_rmse_values = [b[2] for b in bin_rmse]

    plt.figure(figsize=(14, 8))
    plt.bar(
        range(num_bins),
        bin_rmse_values,
        tick_label=[f'[{start:.2f}, {end:.2f})' for start, end in zip(bin_starts, bin_ends)],
        color='salmon'
    )
    plt.xlabel('Average Value Ranges', fontsize=24)
    plt.ylabel('RMSE', fontsize=24)
    plt.title('RMSE in Different Average Value Ranges', fontsize=24)
    plt.xticks(rotation=30, fontsize=28)
    plt.yticks(fontsize=28)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['bottom'].set_linewidth(1.5)

    plt.tight_layout()
    plt.show()


def generate_unique_filename(base_path, base_name="result_detail_s", extension=".xlsx"):
    """
    Generate unique filename by iterating index.
    """
    n = 1
    while True:
        file_name = f"{base_name}{n}{extension}"
        full_path = os.path.join(base_path, file_name)
        if not os.path.exists(full_path):
            return full_path
        n += 1


def generate_unique_filename1(base_path, base_name="result_s", extension=".xlsx"):
    """
    Generate unique filename by iterating index.
    """
    n = 1
    while True:
        file_name = f"{base_name}{n}{extension}"
        full_path = os.path.join(base_path, file_name)
        if not os.path.exists(full_path):
            return full_path
        n += 1


def save_group_excel(group_names, avg_pred, path='group_averages.xlsx'):
    """
    Save group average prediction results into Excel.
    """
    df = pd.DataFrame({'Group': group_names, 'Avg_Predicted': avg_pred})
    df.to_excel(path, index=False)
    print(f"\n📄 Group results saved to {path}")


def compute_group_stats(group_data, n_samples=15, n_repeats=100):
    """
    Monte-Carlo sampling multiple times per group to compute mean + variance.

    Args:
        group_data (dict): grouped data
        n_samples (int): number of items per sampling
        n_repeats (int): sampling repetitions
    Returns:
        dicts of group avg + std of area and prediction
    """
    avg_areas = {}
    avg_preds = {}
    std_areas = {}
    std_preds = {}

    for group_name, items in group_data.items():

        area_samples = []
        pred_samples = []

        # Resample n_repeats times
        for _ in range(n_repeats):
            sampled_items = random.sample(items, min(n_samples, len(items)))
            area_samples.append(np.mean([item['area'] for item in sampled_items]))
            pred_samples.append(np.mean([item['predicted'] for item in sampled_items]))

        # Mean + variance
        avg_areas[group_name] = np.mean(area_samples)
        avg_preds[group_name] = np.mean(pred_samples)
        std_areas[group_name] = np.std(area_samples, ddof=1)
        std_preds[group_name] = np.std(pred_samples, ddof=1)

    return avg_areas, avg_preds, std_areas, std_preds


# -------------------- Main Execution -------------------- #
if __name__ == "__main__":
    
    image_folder1 = r'F:\git\basedata\test\example'

    for i in [image_folder1]:
        image_folder = i
        weight_path = 'weights/checkpoint.pth'
        n_samples = 30   # number of samples per resampling
        n_repeats = 3    # repeat sampling count

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        img_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

        # Load ConvNeXt encoder
        convnext_model = timm.create_model(
            'convnext_xlarge_in22k', pretrained=True,
            pretrained_cfg_overlay=dict(file='E:/model/checkpoints/hub/checkpoints/convnext_xlarge_22k_224.pth'),
            num_classes=0
        )

        features, labels, names = encode_images(convnext_model, img_transform, image_folder)

        # Load projection + regressor
        input_dim = features.shape[1]
        projection_head = ProjectionHead(input_dim).to(device)
        regressor = RegressionHead().to(device)

        checkpoint = torch.load(weight_path, map_location=device)
        projection_head.load_state_dict(checkpoint['projection_head_state_dict'])
        regressor.load_state_dict(checkpoint['regressor_state_dict'])
        projection_head.eval()
        regressor.eval()

        # Predict
        with torch.no_grad():
            features_tensor = torch.tensor(features, dtype=torch.float32).to(device)
            z = projection_head(features_tensor)
            y_pred = regressor(z).squeeze().cpu().numpy()

        areas = []
        widths = []
        for img_name in names:
            img_path = os.path.join(image_folder, img_name)
            img = I.open(img_path)
            width, height = img.size
            widths.append(width)
            radius = width / 2
            area = np.pi * (radius ** 2)
            areas.append(area)

        # Group samples
        group_data = {}
        for name, pred, area in zip(names, y_pred.flatten(), areas):
            group_name = name.split('_')[0]
            if group_name not in group_data:
                group_data[group_name] = []
            group_data[group_name].append({
                "name": name,
                "predicted": pred,
                "area": area
            })

        # Monte-Carlo repeated sampling statistics
        avg_areas, avg_preds, var_areas, var_preds = compute_group_stats(
            group_data, n_samples, n_repeats
        )

        # Create result directory
        result_dir = os.path.join(os.getcwd(), "detect_result")
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)

        # Save detailed per-image result
        detail_path = generate_unique_filename(
            base_path=result_dir, base_name="detailed_results", extension=".xlsx"
        )

        detailed_df = pd.DataFrame({
            'Image Name': names,
            'Predicted Value': y_pred.flatten(),
            'Width(px)': widths,
            'Radius(px)': [w / 2 for w in widths],
            'Area(px²)': areas,
            'Group Avg Area(px²)': [avg_areas[name.split('_')[0]] for name in names],
            'Group Avg Predicted': [avg_preds[name.split('_')[0]] for name in names]
        })
        detailed_df.to_excel(detail_path, index=False)
        print(f"Detailed results saved to {detail_path}")

        # Save average group result w/ variance
        avg_path = generate_unique_filename1(
            base_path=result_dir, base_name="average_results", extension=".xlsx"
        )

        avg_df = pd.DataFrame({
            'Group Name': list(avg_areas.keys()),
            'Average Area': list(avg_areas.values()),
            'Variance Area': list(var_areas.values()),
            'Average Predicted Value': list(avg_preds.values()),
            'Variance Predicted Value': list(var_preds.values())
        })
        avg_df.to_excel(avg_path, index=False)
        print(f"Average results saved to {avg_path}")
