import torch 
from torch.utils.data import Dataset
import numpy as np

def train(
    projection_head, regressor, train_loader, val_loader, 
    contrastive_criterion, regression_criterion, optimizer, device,
    epochs=10, save_path='weights/checkpoint.pth'
):
    """Train the model and save weights."""
    
    # Create save directory
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    best_val_loss = float('inf')
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.9, patience=10, verbose=True
    )
    
    for epoch in range(epochs):
        projection_head.train()
        regressor.train()
        total_train_loss = 0
        total_batches = 0
        
        # for anchor_features, anchor_qualities, pos_features, neg_features in train_loader:
        for anchor_features, anchor_qualities, pos_features, pos_qualities, neg_features, neg_qualities in train_loader:
            anchor_features = anchor_features.to(device)
            pos_features = pos_features.to(device)
            neg_features = neg_features.to(device)

            anchor_qualities = anchor_qualities.to(device)
            pos_qualities = pos_qualities.to(device)
            neg_qualities = neg_qualities.to(device)

            # Combine anchor + positive + negative features
            all_features = torch.cat((anchor_features, pos_features, neg_features), dim=0)
            all_qualities = torch.cat((anchor_qualities, pos_qualities, neg_qualities), dim=0)
                    
            z = projection_head(all_features)

            # 1. get contrastive loss for each sample
            contrastive_loss_per_anchor = contrastive_criterion(
                z, all_qualities, return_per_sample=True
            )

            # 2. Only apply weighting to anchor subset
            anchor_num = anchor_features.size(0)
            anchor_qualities = anchor_qualities.view(-1)

            # Assign weight based on quality value
            weights = torch.where(
                (anchor_qualities.view(-1) < 0.2) | (anchor_qualities.view(-1) > 0.9),
                torch.tensor(1.7, device=device),
                torch.tensor(1.0, device=device)
            )
            # Example alternative:
            # weights = torch.where(
            #     (anchor_qualities.view(-1) > 0.1) & (anchor_qualities.view(-1) < 0.5),
            #     torch.tensor(2.0, device=device),
            #     torch.tensor(1.0, device=device)
            # )

            # NOTE: only select first anchor_num elements (rest are pos/neg)
            contrastive_loss_anchors = contrastive_loss_per_anchor[:anchor_num]

            # 3. Weighted contrastive loss
            weighted_contrastive_loss = (contrastive_loss_anchors * weights).mean()

            # 4. Final contrastive loss
            final_contrastive_loss = weighted_contrastive_loss

            # 5. Add regression loss on anchor
            pred_qualities = regressor(z[:anchor_num]).squeeze()
            regression_loss = regression_criterion(pred_qualities, anchor_qualities.view(-1))

            # Final loss (optionally add a lambda coefficient)
            total_loss = regression_loss + final_contrastive_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            total_train_loss += total_loss.item()
            total_batches += 1
        
        avg_train_loss = total_train_loss / total_batches
        
        # ---- Validation ----
        val_contrastive_loss, val_regression_loss, _, _, _, _, _, _, _ = evaluate(
            projection_head, regressor, val_loader,
            contrastive_criterion, regression_criterion, device
        )
        
        # We only use regression loss here
        val_loss = val_regression_loss

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
    # ---- Save final model ----
    torch.save({
        'projection_head_state_dict': projection_head.state_dict(),
        'regressor_state_dict': regressor.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'val_loss': val_loss
    }, save_path)
    print(f"Model saved to {save_path}")


# Make sure evaluate() is available (imported from evaluate.py)
from evaluate import evaluate
