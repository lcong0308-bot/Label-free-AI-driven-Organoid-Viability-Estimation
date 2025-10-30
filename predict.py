import os
import torch
import numpy as np
from PIL import Image as I
from torchvision import transforms
import timm
from tqdm import tqdm
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import random
from collections import defaultdict
import pandas as pd
import logging
from models import ProjectionHead, RegressionHead

# Set matplotlib font family and size
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# -------------------- Original function (unchanged) -------------------- #
def select_model(model_select):
    """Return model instance according to selection."""
    model = None
    if model_select == 'convnext_t':
        model = timm.create_model(
            'convnext_tiny.fb_in22k',
            pretrained=True,
            pretrained_cfg_overlay=dict(file='E:\\model\\checkpoints\\hub\\checkpoints\\convnext_tiny_22k_224.pth'),
            num_classes=0
        )
    elif model_select == 'convnext_xl':
        model = timm.create_model(
            'convnext_xlarge_in22k',
            pretrained=True,
            pretrained_cfg_overlay=dict(file='E:/model/checkpoints/hub/checkpoints/convnext_xlarge_22k_224.pth'),
            num_classes=0
        )
    else:
        print("Invalid selection!")
        exit()
    return model


def encode_images(model, img_transform, data_path):
    """Encode image data and return feature matrix, label list and file name list."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    features = []
    labels = []
    filenames = []
    with torch.no_grad():
        for img_path in tqdm(sorted(os.listdir(data_path))):
            if not img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                continue
            try:
                label = float(img_path.split('_')[0])
            except ValueError:
                print(f"Failed to parse label: {img_path}")
                continue
            labels.append(label)

            img = I.open(os.path.join(data_path, img_path)).convert('RGB')
            img = img_transform(img).unsqueeze(0).to(device)
            output = model(img).cpu().numpy().astype('float32')
            features.append(output[0])
            filenames.append(img_path)

    return np.array(features), np.array(labels), filenames


def group_filenames(filenames, delimiter='_', group_indices=None):
    """Group files by specified indices in their filename."""
    if group_indices is None:
        group_indices = [0]
    groups = defaultdict(list)
    for fname in filenames:
        parts = fname.split(delimiter)
        try:
            group_keys = tuple(parts[idx] for idx in group_indices)
            group_key = '_'.join(group_keys)
            groups[group_key].append(fname)
        except IndexError:
            print(f"Filename format does not meet expectations, cannot group: {fname}")
            continue
    return groups


def select_representative_samples(groups, num_samples=5, seed=42):
    """Randomly select representative samples from each group."""
    random.seed(seed)
    selected = {}
    for group, files in groups.items():
        if len(files) < num_samples:
            print(f"Group {group} has less than {num_samples} samples, selecting {len(files)}.")
            selected[group] = files
        else:
            selected[group] = random.sample(files, num_samples)
    return selected


def compute_group_averages(selected_groups, filenames, labels, y_pred):
    """Compute group mean actual/predicted."""
    avg_actuals = []
    avg_predicteds = []
    group_keys = []
    fname_to_index = {fname: idx for idx, fname in enumerate(filenames)}
    for group, files in selected_groups.items():
        indices = [fname_to_index[fname] for fname in files if fname in fname_to_index]
        if not indices:
            print(f"No valid samples found in group {group}.")
            continue
        actual = labels[indices]
        predicted = y_pred[indices]
        avg_actual = np.mean(actual)
        avg_predicted = np.mean(predicted)
        avg_actuals.append(avg_actual)
        avg_predicteds.append(avg_predicted)
        group_keys.append(group)
    return np.array(avg_actuals), np.array(avg_predicteds), group_keys


def compute_overall_metrics(avg_actuals, avg_predicteds):
    """Compute overall R², RMSE, MSE, Pearson."""
    overall_r2 = r2_score(avg_actuals, avg_predicteds)
    overall_mse = mean_squared_error(avg_actuals, avg_predicteds)
    overall_rmse = np.sqrt(overall_mse)
    overall_pearson = np.corrcoef(avg_actuals, avg_predicteds)[0, 1] if len(avg_actuals) > 1 else np.nan
    return overall_r2, overall_rmse, overall_pearson, overall_mse


def save_group_averages_to_excel(avg_predicteds, group_keys, output_file):
    """Save group average predictions to Excel."""
    data = {'Group': group_keys, 'Average Predicted': avg_predicteds}
    df = pd.DataFrame(data)
    df.to_excel(output_file, index=False)
    logging.info(f"Group averages saved to file: {output_file}")

# -------------------- Visualization functions (modified to save images) -------------------- #
def plot_group_averages_with_metrics(avg_actuals, avg_predicteds, group_keys, overall_r2, overall_rmse, save_path):
    """Plot bar chart comparing group-averaged actual vs predicted values, with metrics overlay."""
    x = np.arange(len(group_keys))
    width = 0.35
    plt.figure(figsize=(14, 8))
    plt.bar(x - width/2, avg_actuals, width, label='Avg_actuals', color='green')
    plt.bar(x + width/2, avg_predicteds, width, label='Avg_predicteds', color='orange')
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
    plt.savefig(save_path)
    plt.close()


def plot_group_scatter_with_metrics(avg_actuals, avg_predicteds, group_keys, overall_r2, overall_rmse, save_path):
    """Scatter plot comparing group-averaged actual vs predicted values, with metrics overlay."""
    plt.figure(figsize=(10, 8))
    plt.scatter(avg_actuals, avg_predicteds, edgecolor='k', s=200, alpha=0.7, color='skyblue')
    for i, group in enumerate(group_keys):
        plt.text(avg_actuals[i], avg_predicteds[i], group, fontsize=12, ha='right', va='bottom')
    min_val = min(avg_actuals.min(), avg_predicteds.min())
    max_val = max(avg_actuals.max(), avg_predicteds.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=3)
    plt.text(
        0.05, 0.95,
        f'R²: {overall_r2:.4f}\nRMSE: {overall_rmse:.4f}',
        transform=plt.gca().transAxes,
        fontsize=24,
        va='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.5)
    )
    plt.title('Group Average Predictions vs Actual', fontsize=32)
    plt.xlabel('Average Actual Values', fontsize=32)
    plt.ylabel('Average Predicted Values', fontsize=32)
    plt.xticks(fontsize=32)
    plt.yticks(fontsize=32)
    ax = plt.gca()
    ax.spines['top'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_avg_bin_rmse(avg_actuals, avg_predicteds, num_bins=10, save_path=None):
    """Compute RMSE for multiple bins of average values and plot bar chart."""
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

    # Print bin RMSE info
    for start, end, rmse_val in bin_rmse:
        logging.info(f'Avg value bin [{start:.2f}, {end:.2f}) RMSE: {rmse_val:.4f}')

    bin_starts = [bin[0] for bin in bin_rmse]
    bin_ends = [bin[1] for bin in bin_rmse]
    bin_rmse_values = [bin[2] for bin in bin_rmse]

    # Plot bin RMSE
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
    plt.savefig(save_path)
    plt.close()


def plot_all_subfolders_predictions(results, output_dir):
    """
    Plot combined scatter of Predictions vs Actual and Group-average Predictions vs Actual
    for all subfolders, and display R² and RMSE on figures.
    """

    colors = plt.cm.get_cmap('tab10', len(results))
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 18

    plt.figure(figsize=(16, 10))
    all_labels = []
    all_preds = []

    for i, result in enumerate(results):
        subfolder = result['subfolder']
        labels = result.get('Raw_Actual', [])
        y_pred = result.get('Raw_Pred', [])

        if len(labels) == 0 or len(y_pred) == 0:
            logging.warning(f"Subfolder {subfolder} missing raw data, skipped.")
            continue

        plt.scatter(
            labels, y_pred,
            s=60, alpha=0.7, label=subfolder,
            color=colors(i), edgecolor='k'
        )
        all_labels.extend(labels)
        all_preds.extend(y_pred)

    # ✅ 必要判断：为空直接退出
    if len(all_labels) == 0 or len(all_preds) == 0:
        logging.warning("No valid prediction data found. Skip global raw prediction plot.")
        return

    # ---- Compute global metrics ----
    r2 = r2_score(all_labels, all_preds)
    rmse = mean_squared_error(all_labels, all_preds, squared=False)

    min_val = min(all_labels)
    max_val = max(all_labels)
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=3)

    plt.title('Predictions vs Actual', fontsize=32)
    plt.xlabel('Actual Values', fontsize=32)
    plt.ylabel('Predicted Values', fontsize=32)
    plt.xticks(fontsize=32, fontweight='bold')
    plt.yticks(fontsize=32, fontweight='bold')
    plt.legend(fontsize=24, bbox_to_anchor=(1.05, 1), loc='upper left')

    # ---- Text Box ----
    plt.text(
        0.05, 0.95,
        f'$R^2$: {r2:.4f}\nRMSE: {rmse:.3f}',
        transform=plt.gca().transAxes,
        fontsize=26,
        va='top',
        ha='left',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.5)
    )

    ax = plt.gca()
    ax.spines['top'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    plt.tight_layout()

    save_path = os.path.join(output_dir, 'all_subfolders_pred_vs_actual.png')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    logging.info(f"Saved: {save_path}")
def test_with_saved_weights(data_path, model_select, model_path, output_dir,
                            group_indices=[1], num_samples=30, num_bins=10):
    """
    Test with the specified dataset, model, and weights,
    save all visualizations, and return raw and group-averaged data.
    """
    try:
        logging.info(f"Processing: data_path={data_path}, model={model_select}, weights={model_path}")
        
        # Create the output folder for this subfolder
        subfolder_name = os.path.basename(data_path)
        subfolder_output_dir = os.path.join(output_dir, subfolder_name)
        os.makedirs(subfolder_output_dir, exist_ok=True)
        
        # Generate unique output file names
        config_name = f"{model_select}_{subfolder_name}_{os.path.basename(model_path).split('.')[0]}"
        output_excel = os.path.join(subfolder_output_dir, f"group_avg_{config_name}.xlsx")
        plot_global_scatter = os.path.join(subfolder_output_dir, f"{config_name}_pred_vs_actual.png")
        plot_group_averages = os.path.join(subfolder_output_dir, f"{config_name}_group_avg_bar.png")
        plot_group_scatter = os.path.join(subfolder_output_dir, f"{config_name}_group_avg_scatter.png")
        plot_bin_rmse = os.path.join(subfolder_output_dir, f"{config_name}_bin_rmse.png")

        # Check whether dataset is empty
        if not os.listdir(data_path):
            logging.warning(f"Dataset path {data_path} is empty. Skipped.")
            return None

        # Image transformation
        img_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        
        # Load encoding model
        encoding_model = select_model(model_select)
        
        # Encode images
        features, labels, filenames = encode_images(encoding_model, img_transform, data_path)
        
        # Load projection + regression heads
        input_dim = features.shape[1]
        projection_head = ProjectionHead(input_dim).to(device)
        regressor = RegressionHead().to(device)

        checkpoint = torch.load(model_path, map_location=device)
        projection_head.load_state_dict(checkpoint['projection_head_state_dict'])
        regressor.load_state_dict(checkpoint['regressor_state_dict'])
        projection_head.eval()
        regressor.eval()
        
        with torch.no_grad():
            features_tensor = torch.tensor(features, dtype=torch.float32).to(device)
            z = projection_head(features_tensor)
            y_pred = regressor(z).squeeze().cpu().numpy()
        
        # Compute global metrics
        mse = mean_squared_error(labels, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(labels, y_pred)
        pearson_corr = np.corrcoef(labels, y_pred)[0, 1] if len(labels) > 1 else np.nan
        logging.info(f'MSE: {mse:.4f}')
        logging.info(f'RMSE: {rmse:.4f}')
        logging.info(f'R²: {r2:.4f}')
        
        # Plot global predictions vs actual
        plt.figure(figsize=(10, 8))
        plt.scatter(labels, y_pred, edgecolor='k', s=50, alpha=0.7,
                    label=f'$R^2$={r2:.4f}\nRMSE={rmse:.4f}')
        plt.plot([min(labels), max(labels)], [min(labels), max(labels)], 'r--', lw=3)
        plt.title('Predicted vs Actual', fontsize=24)
        plt.xlabel('Actual', fontsize=24)
        plt.ylabel('Predicted', fontsize=24)
        plt.xticks(fontsize=30, fontweight='bold')
        plt.yticks(fontsize=30, fontweight='bold')
        plt.legend(fontsize=20)
        ax = plt.gca()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(2)
        ax.spines['bottom'].set_linewidth(2)
        plt.tight_layout()
        plt.savefig(plot_global_scatter)
        plt.close()
        
        # Group files & select representative samples
        groups = group_filenames(filenames, delimiter='_', group_indices=group_indices)
        logging.info("\nGroup results:")
        for group, files in groups.items():
            logging.info(f"{group}: {len(files)} files")
        
        selected_groups = select_representative_samples(groups, num_samples=num_samples)
        logging.info("\nSelected representative samples:")
        for group, files in selected_groups.items():
            logging.info(f"{group}: {files}")
        
        # Compute group averages
        avg_actuals, avg_predicteds, group_keys = compute_group_averages(
            selected_groups, filenames, labels, y_pred
        )
        logging.info("\nGroup average actual vs predicted:")
        for group, avg_act, avg_pred in zip(group_keys, avg_actuals, avg_predicteds):
            logging.info(f"{group} - actual: {avg_act:.4f}, predicted: {avg_pred:.4f}")
        
        # Compute group-level metrics
        overall_r2, overall_rmse, overall_pearson, overall_mse = compute_overall_metrics(
            avg_actuals, avg_predicteds
        )
        logging.info(f'\nGroup-based overall R²: {overall_r2:.4f}')
        logging.info(f'Group-based overall RMSE: {overall_rmse:.4f}')
        logging.info(f'Group-based overall MSE: {overall_mse:.4f}')
        
        # Save group averages to Excel
        save_group_averages_to_excel(avg_predicteds, group_keys, output_excel)
        
        # Visualize and save
        plot_group_averages_with_metrics(avg_actuals, avg_predicteds,
                                         group_keys, overall_r2, overall_rmse, plot_group_averages)
        plot_group_scatter_with_metrics(avg_actuals, avg_predicteds,
                                        group_keys, overall_r2, overall_rmse, plot_group_scatter)
        plot_avg_bin_rmse(avg_actuals, avg_predicteds, num_bins=num_bins, save_path=plot_bin_rmse)
        
        # Return metrics and data for aggregation
        return {
            'subfolder': subfolder_name,
            'config': config_name,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2,
            'Pearson': pearson_corr,
            'Group_R2': overall_r2,
            'Group_RMSE': overall_rmse,
            'Group_MSE': overall_mse,
            'Group_Pearson': overall_pearson,
            'Excel_Out': output_excel,
            'Global_Scatter': plot_global_scatter,
            'Group_Avg_Bar': plot_group_averages,
            'Group_Avg_Scatter': plot_group_scatter,
            'Bin_RMSE': plot_bin_rmse,
            'Raw_Actual': labels,            # raw actual values
            'Raw_Pred': y_pred,              # raw predicted values
            'Group_Actual': avg_actuals,     # avg actual values
            'Group_Pred': avg_predicteds     # avg predicted values
        }
    
    except Exception as e:
        logging.error(
            f"Error occurred when processing {data_path}, {model_select}, {model_path}: {str(e)}"
        )
        return None



def batch_test_from_subfolders(main_folder, model_select, model_path,
                               output_dir='subfolder_results',
                               group_indices=[1], num_samples=30, num_bins=10):
    """
    Traverse all subfolders under the main folder, run tests,
    save results and visualizations, and generate aggregated overview figures.
    """
    # Check main folder existence
    if not os.path.exists(main_folder):
        logging.error(f"Main folder {main_folder} does not exist")
        return []

    # Get all subfolders
    subfolders = [
        os.path.join(main_folder, d) for d in os.listdir(main_folder)
        if os.path.isdir(os.path.join(main_folder, d))
    ]
    
    if not subfolders:
        logging.warning(f"No subfolders found in main folder {main_folder}")
        return []

    logging.info(f"Found {len(subfolders)} subfolders: {subfolders}")
    
    # Create root output folder
    os.makedirs(output_dir, exist_ok=True)
    
    # Build execution config per subfolder
    configs = [
        {
            'data_path': subfolder,
            'model_select': model_select,
            'model_path': model_path,
            'group_indices': group_indices,
            'num_samples': num_samples,
            'num_bins': num_bins
        }
        for subfolder in subfolders
    ]
    
    results = []
    
    # Run per-subfolder test
    for config in configs:
        result = test_with_saved_weights(
            data_path=config['data_path'],
            model_select=config['model_select'],
            model_path=config['model_path'],
            output_dir=output_dir,
            group_indices=config['group_indices'],
            num_samples=config['num_samples'],
            num_bins=config['num_bins']
        )
        if result:
            results.append(result)
    
    # Save summary
    if results:
        summary_df = pd.DataFrame(results)
        summary_file = os.path.join(output_dir, 'subfolder_summary.xlsx')
        summary_df.to_excel(summary_file, index=False)
        logging.info(f"Subfolder summary saved to {summary_file}")
        
        # Create aggregated comparison figures
        plot_all_subfolders_predictions(results, output_dir)
    
    return results



# -------------------- Main entry (no modification required) -------------------- #
if __name__ == "__main__":
    print("Running batch testing for each subfolder under the main dataset folder...")
    
    # Config
    main_folder = r'F:\git\basedata\example'
    model_select = 'convnext_xl'
    model_path = 'weights/checkpoint.pth'
    output_dir = 'subfolder_results'
    group_indices = [1]
    num_samples = 30
    num_bins = 10
    
    # Run batch test
    batch_results = batch_test_from_subfolders(
        main_folder=main_folder,
        model_select=model_select,
        model_path=model_path,
        output_dir=output_dir,
        group_indices=group_indices,
        num_samples=num_samples,
        num_bins=num_bins
    )
    
    print("Batch testing and aggregated visualization completed!")