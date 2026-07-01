"""
FlareCast - Training Pipeline
Handles model training with Focal Loss, chronological splits, and logging.
Optimized for CPU training (16GB RAM laptop).
"""
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import datetime

from src.model import FlareCastModel, FocalLoss, FlareDataset, get_model


def chronological_split(samples: list, train_ratio=0.7, val_ratio=0.15):
    """
    Split samples chronologically (not randomly) to prevent data leakage.
    Flare samples sorted by peak_time, quiet samples randomly assigned.
    """
    flare_samples = [s for s in samples if s['is_flare']]
    quiet_samples = [s for s in samples if not s['is_flare']]
    
    # Sort flare samples by peak time
    flare_samples.sort(key=lambda x: x['peak_time'] if x['peak_time'] else datetime.min)
    
    n_flare = len(flare_samples)
    n_train_f = int(n_flare * train_ratio)
    n_val_f = int(n_flare * val_ratio)
    
    train_flares = flare_samples[:n_train_f]
    val_flares = flare_samples[n_train_f:n_train_f + n_val_f]
    test_flares = flare_samples[n_train_f + n_val_f:]
    
    # Distribute quiet samples proportionally
    np.random.shuffle(quiet_samples)
    n_quiet = len(quiet_samples)
    n_train_q = int(n_quiet * train_ratio)
    n_val_q = int(n_quiet * val_ratio)
    
    train_quiet = quiet_samples[:n_train_q]
    val_quiet = quiet_samples[n_train_q:n_train_q + n_val_q]
    test_quiet = quiet_samples[n_train_q + n_val_q:]
    
    train = train_flares + train_quiet
    val = val_flares + val_quiet
    test = test_flares + test_quiet
    
    np.random.shuffle(train)
    np.random.shuffle(val)
    np.random.shuffle(test)
    
    print(f"[FlareCast] Data split (chronological):")
    print(f"  Train: {len(train)} ({len(train_flares)} flare + {len(train_quiet)} quiet)")
    print(f"  Val:   {len(val)} ({len(val_flares)} flare + {len(val_quiet)} quiet)")
    print(f"  Test:  {len(test)} ({len(test_flares)} flare + {len(test_quiet)} quiet)")
    
    return train, val, test


def train_model(samples: list, 
                save_dir: str = "models",
                hidden_size: int = 64,
                n_epochs: int = 100,
                batch_size: int = 32,
                learning_rate: float = 1e-3,
                patience: int = 15,
                device: str = 'cpu'):
    """
    Full training pipeline.
    
    Args:
        samples: List of preprocessed sample dicts
        save_dir: Where to save checkpoints
        hidden_size: LSTM hidden dimension
        n_epochs: Maximum training epochs
        batch_size: Batch size
        learning_rate: Initial learning rate
        patience: Early stopping patience
        device: 'cpu' or 'cuda'
    
    Returns:
        model: Trained model
        history: Training history dict
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Split data
    train_samples, val_samples, test_samples = chronological_split(samples)
    
    # Save test samples for later evaluation
    torch.save(test_samples, os.path.join(save_dir, 'test_samples.pt'))
    
    # Create datasets and loaders
    train_dataset = FlareDataset(train_samples)
    val_dataset = FlareDataset(val_samples)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    model = get_model(hidden_size=hidden_size, device=device)
    
    # Loss functions
    focal_loss = FocalLoss(gamma=2.0, n_classes=4).to(device)
    mse_loss = nn.MSELoss()
    
    # Optimizer with weight decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7, verbose=True
    )
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_cls_loss': [], 'val_cls_loss': [],
        'train_lead_loss': [], 'val_lead_loss': [],
        'val_accuracy': [], 'best_epoch': 0,
    }
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    print(f"\n[FlareCast] === Training Started ===")
    print(f"  Epochs: {n_epochs}, Batch: {batch_size}, LR: {learning_rate}")
    print(f"  Device: {device}")
    print(f"  Early stopping patience: {patience}")
    
    start_time = time.time()
    
    for epoch in range(n_epochs):
        # --- TRAINING ---
        model.train()
        train_losses = {'total': 0, 'cls': 0, 'lead': 0}
        n_train_batches = 0
        
        for batch in train_loader:
            soft = batch['soft_xray'].to(device)
            hard = batch['hard_xray'].to(device)
            labels = batch['label'].to(device)
            lead_targets = batch['lead_time'].to(device)
            
            optimizer.zero_grad()
            
            class_logits, lead_pred = model(soft, hard)
            
            # Classification loss (Focal Loss)
            cls_loss = focal_loss(class_logits, labels)
            
            # Lead-time regression loss (only for flare samples)
            flare_mask = batch['is_flare']
            if flare_mask.any():
                lead_loss = mse_loss(
                    lead_pred[flare_mask].squeeze(),
                    lead_targets[flare_mask]
                )
            else:
                lead_loss = torch.tensor(0.0, device=device)
            
            # Combined loss
            loss = cls_loss + 0.1 * lead_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses['total'] += loss.item()
            train_losses['cls'] += cls_loss.item()
            train_losses['lead'] += lead_loss.item()
            n_train_batches += 1
        
        # Average train losses
        for k in train_losses:
            train_losses[k] /= max(n_train_batches, 1)
        
        # --- VALIDATION ---
        model.eval()
        val_losses = {'total': 0, 'cls': 0, 'lead': 0}
        correct = 0
        total = 0
        n_val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                soft = batch['soft_xray'].to(device)
                hard = batch['hard_xray'].to(device)
                labels = batch['label'].to(device)
                lead_targets = batch['lead_time'].to(device)
                
                class_logits, lead_pred = model(soft, hard)
                
                cls_loss = focal_loss(class_logits, labels)
                
                flare_mask = batch['is_flare']
                if flare_mask.any():
                    lead_loss = mse_loss(
                        lead_pred[flare_mask].squeeze(),
                        lead_targets[flare_mask]
                    )
                else:
                    lead_loss = torch.tensor(0.0, device=device)
                
                loss = cls_loss + 0.1 * lead_loss
                
                val_losses['total'] += loss.item()
                val_losses['cls'] += cls_loss.item()
                val_losses['lead'] += lead_loss.item()
                
                # Accuracy
                preds = class_logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                n_val_batches += 1
        
        for k in val_losses:
            val_losses[k] /= max(n_val_batches, 1)
        
        val_acc = correct / max(total, 1)
        
        # Record history
        history['train_loss'].append(train_losses['total'])
        history['val_loss'].append(val_losses['total'])
        history['train_cls_loss'].append(train_losses['cls'])
        history['val_cls_loss'].append(val_losses['cls'])
        history['train_lead_loss'].append(train_losses['lead'])
        history['val_lead_loss'].append(val_losses['lead'])
        history['val_accuracy'].append(val_acc)
        
        # Learning rate scheduling
        scheduler.step(val_losses['total'])
        
        # Logging
        elapsed = time.time() - start_time
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs} | "
                  f"Train: {train_losses['total']:.4f} | "
                  f"Val: {val_losses['total']:.4f} | "
                  f"Acc: {val_acc:.3f} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                  f"Time: {elapsed:.0f}s")
        
        # Early stopping + checkpointing
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            epochs_no_improve = 0
            history['best_epoch'] = epoch + 1
            
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_loss': best_val_loss,
                'val_accuracy': val_acc,
                'hidden_size': hidden_size,
                'history': history,
            }, os.path.join(save_dir, 'best_model.pt'))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n  Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break
    
    total_time = time.time() - start_time
    print(f"\n[FlareCast] === Training Complete ===")
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Best epoch: {history['best_epoch']} | Best val loss: {best_val_loss:.4f}")
    
    # Load best model
    checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Save history
    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump({k: [float(v) for v in vals] if isinstance(vals, list) else vals 
                   for k, vals in history.items()}, f, indent=2)
    
    return model, history, test_samples
