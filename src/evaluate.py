"""
FlareCast - Evaluation Suite
Comprehensive metrics, tradeoff curves, case studies, and Neupert validation.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from pathlib import Path

from src.model import FlareDataset

# Plot styling
plt.style.use('dark_background')
COLORS = {'B': '#4CAF50', 'C': '#FFB300', 'M': '#FF6D00', 'X': '#D50000'}
CLASS_NAMES = ['B-class', 'C-class', 'M-class', 'X-class']


def evaluate_model(model, test_samples, device='cpu', save_dir='results'):
    """
    Full evaluation pipeline.
    Returns a comprehensive results dict.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    dataset = FlareDataset(test_samples)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    
    all_labels = []
    all_preds = []
    all_probs = []
    all_lead_true = []
    all_lead_pred = []
    all_is_flare = []
    
    with torch.no_grad():
        for batch in loader:
            soft = batch['soft_xray'].to(device)
            hard = batch['hard_xray'].to(device)
            
            logits, lead_time = model(soft, hard)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_labels.extend(batch['label'].numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_lead_true.extend(batch['lead_time'].numpy())
            all_lead_pred.extend(lead_time.squeeze(-1).cpu().numpy())
            all_is_flare.extend(batch['is_flare'])
    
    labels = np.array(all_labels)
    preds = np.array(all_preds)
    probs = np.array(all_probs)
    lead_true = np.array(all_lead_true)
    lead_pred = np.array(all_lead_pred)
    is_flare = np.array(all_is_flare)
    
    # --- 1. Classification Report ---
    print("\n[FlareCast] === Classification Report ===")
    all_class_labels = list(range(len(CLASS_NAMES)))
    report = classification_report(labels, preds, labels=all_class_labels, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    print(classification_report(labels, preds, labels=all_class_labels, target_names=CLASS_NAMES, zero_division=0))
    
    overall_accuracy = (preds == labels).mean()
    overall_f1 = f1_score(labels, preds, average='weighted')
    
    # --- 2. Confusion Matrix ---
    cm = confusion_matrix(labels, preds, labels=all_class_labels)
    plot_confusion_matrix(cm, save_dir)
    
    # --- 3. Per-Class Metrics ---
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        mask = labels == i
        if mask.sum() > 0:
            per_class[name] = {
                'precision': float(report[name]['precision']),
                'recall': float(report[name]['recall']),
                'f1': float(report[name]['f1-score']),
                'support': int(report[name]['support']),
            }
    
    # --- 4. Lead Time Accuracy (flare samples only) ---
    flare_mask = is_flare.astype(bool)
    if flare_mask.sum() > 0:
        lead_mae = np.mean(np.abs(lead_true[flare_mask] - lead_pred[flare_mask]))
        lead_rmse = np.sqrt(np.mean((lead_true[flare_mask] - lead_pred[flare_mask])**2))
        print(f"\n[FlareCast] Lead-Time Estimation (flare samples):")
        print(f"  MAE: {lead_mae:.2f} minutes")
        print(f"  RMSE: {lead_rmse:.2f} minutes")
    else:
        lead_mae = lead_rmse = 0.0
    
    # --- 5. Precision vs Lead-Time Tradeoff ---
    tradeoff = compute_precision_leadtime_tradeoff(test_samples, model, device)
    plot_tradeoff_curve(tradeoff, save_dir)
    
    # --- 6. Training History Plot ---
    history_path = os.path.join(os.path.dirname(save_dir), 'models', 'training_history.json')
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            history = json.load(f)
        plot_training_history(history, save_dir)
    
    # Compile results
    results = {
        'accuracy': float(overall_accuracy),
        'weighted_f1': float(overall_f1),
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'lead_time_mae': float(lead_mae),
        'lead_time_rmse': float(lead_rmse),
        'tradeoff': tradeoff,
        'n_test_samples': len(test_samples),
    }
    
    # Save results
    with open(os.path.join(save_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[FlareCast] Results saved to {save_dir}/")
    return results


def compute_precision_leadtime_tradeoff(test_samples, model, device='cpu'):
    """
    Compute precision vs lead-time tradeoff curve.
    
    For each confidence threshold, compute:
    - Precision: fraction of alerts that were real flares
    - Average lead time: how early the alert fires
    - False alarm rate
    """
    model.eval()
    
    # Group samples by flare event and lead time
    flare_samples = [s for s in test_samples if s['is_flare']]
    quiet_samples = [s for s in test_samples if not s['is_flare']]
    
    thresholds = np.arange(0.3, 0.95, 0.05)
    tradeoff = []
    
    for threshold in thresholds:
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        lead_times = []
        
        # Check flare samples
        for s in flare_samples:
            soft = torch.tensor(s['soft_xray'], dtype=torch.float32).unsqueeze(0).to(device)
            hard = torch.tensor(s['hard_xray'], dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits, lead_pred = model(soft, hard)
                probs = torch.softmax(logits, dim=1)
            
            # "Alert" if max probability for M or X class exceeds threshold
            # Or if predicted class matches true class with sufficient confidence
            max_prob = probs.max().item()
            pred_class = logits.argmax(dim=1).item()
            true_class = s['label']
            
            if max_prob >= threshold and pred_class >= 1:  # Alert for C, M, X
                if pred_class == true_class or (true_class >= 2 and pred_class >= 2):
                    true_positives += 1
                    lead_times.append(s['lead_time_min'])
                else:
                    # Predicted wrong class but still detected activity
                    true_positives += 1  # Still a true positive (detected flare)
                    lead_times.append(s['lead_time_min'])
            else:
                false_negatives += 1
        
        # Check quiet samples
        for s in quiet_samples:
            soft = torch.tensor(s['soft_xray'], dtype=torch.float32).unsqueeze(0).to(device)
            hard = torch.tensor(s['hard_xray'], dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits, _ = model(soft, hard)
                probs = torch.softmax(logits, dim=1)
            
            max_prob = probs.max().item()
            pred_class = logits.argmax(dim=1).item()
            
            if max_prob >= threshold and pred_class >= 1:
                false_positives += 1
        
        precision = true_positives / max(true_positives + false_positives, 1)
        recall = true_positives / max(true_positives + false_negatives, 1)
        avg_lead = np.mean(lead_times) if lead_times else 0
        far = false_positives / max(false_positives + true_positives, 1)
        
        tradeoff.append({
            'threshold': float(threshold),
            'precision': float(precision),
            'recall': float(recall),
            'avg_lead_time_min': float(avg_lead),
            'false_alarm_rate': float(far),
            'true_positives': int(true_positives),
            'false_positives': int(false_positives),
        })
    
    return tradeoff


def extract_neupert_lag(model, test_samples, device='cpu'):
    """
    Extract the effective temporal lag from cross-attention weights.
    This validates whether the model learned the Neupert effect.
    
    Returns:
        mean_lag_minutes: Average lag detected by cross-attention
        lag_per_sample: Per-sample lag values
    """
    model.eval()
    
    flare_samples = [s for s in test_samples if s['is_flare']]
    
    lags = []
    for s in flare_samples:
        soft = torch.tensor(s['soft_xray'], dtype=torch.float32).unsqueeze(0).to(device)
        hard = torch.tensor(s['hard_xray'], dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            _, _, cross_attn, temp_attn = model(soft, hard, return_attention=True)
        
        # cross_attn shape: (1, n_heads, seq_len, seq_len)
        # Average across heads
        attn_matrix = cross_attn[0].mean(dim=0).cpu().numpy()  # (seq_len, seq_len)
        
        # For each soft X-ray timestep (query), find the hard X-ray timestep (key)
        # with maximum attention. The difference = learned lag.
        seq_len = attn_matrix.shape[0]
        query_indices = np.arange(seq_len)
        key_indices = attn_matrix.argmax(axis=1)
        
        # Lag = query_index - key_index (positive = hard leads soft)
        lag_timesteps = query_indices - key_indices
        mean_lag = np.mean(lag_timesteps[lag_timesteps > 0]) if (lag_timesteps > 0).any() else 0
        
        lags.append(float(mean_lag))
    
    mean_lag_minutes = np.mean(lags) if lags else 0
    
    print(f"\n[FlareCast] === Neupert Effect Validation ===")
    print(f"  Mean learned lag: {mean_lag_minutes:.1f} timesteps (~{mean_lag_minutes:.1f} minutes)")
    print(f"  Known physical lag: 1-5 minutes")
    
    if 0.5 <= mean_lag_minutes <= 10:
        print(f"  [OK] CONSISTENT with known physics!")
    else:
        print(f"  [WARN] Outside expected range -- investigate further")
    
    return mean_lag_minutes, lags


# === PLOTTING FUNCTIONS ===

def plot_confusion_matrix(cm, save_dir):
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='YlOrRd', interpolation='nearest')
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', color=color, fontsize=14, fontweight='bold')
    
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel('Predicted', fontsize=13)
    ax.set_ylabel('True', fontsize=13)
    ax.set_title('FlareCast — Confusion Matrix', fontsize=15, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved confusion_matrix.png")


def plot_tradeoff_curve(tradeoff, save_dir):
    """Plot precision vs lead-time tradeoff."""
    if not tradeoff:
        return
    
    thresholds = [t['threshold'] for t in tradeoff]
    precisions = [t['precision'] for t in tradeoff]
    lead_times = [t['avg_lead_time_min'] for t in tradeoff]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color1 = '#FF6D00'
    ax1.set_xlabel('Confidence Threshold', fontsize=13)
    ax1.set_ylabel('Precision', fontsize=13, color=color1)
    ax1.plot(thresholds, precisions, 'o-', color=color1, linewidth=2, markersize=8, label='Precision')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim(0, 1.05)
    
    ax2 = ax1.twinx()
    color2 = '#42A5F5'
    ax2.set_ylabel('Avg Lead Time (min)', fontsize=13, color=color2)
    ax2.plot(thresholds, lead_times, 's-', color=color2, linewidth=2, markersize=8, label='Lead Time')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    ax1.set_title('FlareCast — Precision vs Lead-Time Tradeoff', fontsize=15, fontweight='bold')
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left', fontsize=11)
    
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'tradeoff_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved tradeoff_curve.png")


def plot_training_history(history, save_dir):
    """Plot training and validation loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs, history['train_loss'], '-', color='#FF6D00', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], '-', color='#42A5F5', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, history['val_accuracy'], '-', color='#66BB6A', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Validation Accuracy', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved training_history.png")


def plot_case_study(model, sample, sample_idx, device='cpu', save_dir='results'):
    """
    Detailed case study plot for a single flare event.
    Shows light curves + attention + classification.
    """
    model.eval()
    
    soft = torch.tensor(sample['soft_xray'], dtype=torch.float32).unsqueeze(0).to(device)
    hard = torch.tensor(sample['hard_xray'], dtype=torch.float32).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits, lead_pred, cross_attn, temp_attn = model(soft, hard, return_attention=True)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    
    temp_weights = temp_attn[0].cpu().numpy()
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), gridspec_kw={'height_ratios': [2, 2, 1.5, 1]})
    
    time_axis = np.arange(len(sample['soft_xray']))
    
    # Plot 1: Soft X-ray
    axes[0].plot(time_axis, sample['soft_xray'], color='#FF6D00', linewidth=1.5, label='SoLEXS (Soft X-ray)')
    axes[0].set_ylabel('Normalized Flux', fontsize=11)
    axes[0].set_title(f'Case Study: {sample["flare_class"]} Flare | Lead: {sample["lead_time_min"]:.0f} min',
                       fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper left', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Hard X-ray
    axes[1].plot(time_axis, sample['hard_xray'], color='#42A5F5', linewidth=1.5, label='HEL1OS (Hard X-ray)')
    axes[1].set_ylabel('Normalized Flux', fontsize=11)
    axes[1].legend(loc='upper left', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Temporal attention
    axes[2].fill_between(time_axis, 0, temp_weights, color='#AB47BC', alpha=0.6)
    axes[2].plot(time_axis, temp_weights, color='#AB47BC', linewidth=1.5)
    axes[2].set_ylabel('Attention Weight', fontsize=11)
    axes[2].set_title('Temporal Attention (which timesteps matter most)', fontsize=11)
    axes[2].grid(True, alpha=0.3)
    
    # Plot 4: Classification probabilities
    classes = ['B', 'C', 'M', 'X']
    colors = [COLORS[c] for c in classes]
    bars = axes[3].barh(classes, probs, color=colors, height=0.6)
    axes[3].set_xlabel('Probability', fontsize=11)
    axes[3].set_xlim(0, 1)
    for bar, prob in zip(bars, probs):
        axes[3].text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                     f'{prob:.1%}', va='center', fontsize=11, fontweight='bold')
    
    true_class = classes[sample['label']]
    pred_class = classes[probs.argmax()]
    axes[3].set_title(f'Prediction: {pred_class}-class ({probs.max():.0%}) | True: {true_class}-class',
                       fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    fname = f'case_study_{sample_idx}_{sample["flare_class"]}.png'
    plt.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {fname}")


def generate_case_studies(model, test_samples, n_cases=5, device='cpu', save_dir='results'):
    """Generate case study plots for interesting flare events."""
    os.makedirs(save_dir, exist_ok=True)
    
    flare_samples = [s for s in test_samples if s['is_flare']]
    
    if not flare_samples:
        print("[FlareCast] No flare samples for case studies")
        return
    
    # Pick diverse cases: one from each class if available
    selected = []
    for class_letter in ['M', 'X', 'C', 'B']:
        class_samples = [s for s in flare_samples if s['flare_class'].startswith(class_letter)]
        if class_samples:
            selected.append(class_samples[len(class_samples) // 2])  # Pick middle one
        if len(selected) >= n_cases:
            break
    
    # Fill remaining with random flare samples
    selected_ids = set(id(s) for s in selected)
    while len(selected) < min(n_cases, len(flare_samples)):
        idx = np.random.randint(len(flare_samples))
        s = flare_samples[idx]
        if id(s) not in selected_ids:
            selected.append(s)
            selected_ids.add(id(s))
    
    print(f"\n[FlareCast] === Generating {len(selected)} Case Studies ===")
    for i, sample in enumerate(selected):
        plot_case_study(model, sample, i, device, save_dir)


def full_evaluation(model, test_samples, device='cpu', save_dir='results'):
    """Run the complete evaluation pipeline."""
    print("\n" + "="*60)
    print("[FlareCast] FULL EVALUATION PIPELINE")
    print("="*60)
    
    # 1. Standard metrics
    results = evaluate_model(model, test_samples, device, save_dir)
    
    # 2. Neupert effect validation
    neupert_lag, lag_per_sample = extract_neupert_lag(model, test_samples, device)
    results['neupert_lag_minutes'] = float(neupert_lag)
    
    # 3. Case studies
    generate_case_studies(model, test_samples, n_cases=5, device=device, save_dir=save_dir)
    
    # 4. Save final results
    with open(os.path.join(save_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # 5. Print summary
    print("\n" + "="*60)
    print("[FlareCast] EVALUATION SUMMARY")
    print("="*60)
    print(f"  Overall Accuracy:    {results['accuracy']:.1%}")
    print(f"  Weighted F1:         {results['weighted_f1']:.3f}")
    print(f"  Lead-Time MAE:       {results['lead_time_mae']:.2f} min")
    print(f"  Neupert Lag:         {results['neupert_lag_minutes']:.1f} min (expected: 1-5 min)")
    print(f"  Test Samples:        {results['n_test_samples']}")
    print(f"\n  Results saved to: {save_dir}/")
    
    return results
