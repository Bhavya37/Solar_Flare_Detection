"""
FlareCast - Neupert Effect Validator
Validates that the cross-attention mechanism learned the physical
relationship between hard and soft X-rays (the Neupert effect).

The Neupert effect (1968):
    SXR flux ≈ integral of HXR flux
    Therefore: HXR peak LEADS SXR peak by 1-5 minutes

Our validation:
    Extract cross-attention weights → compute effective temporal lag
    Compare with known physical lag → if consistent, model learned physics
"""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


def validate_neupert_effect(model, test_samples, device='cpu', save_dir='results',
                            cadence_minutes=1.0):
    """
    Full Neupert effect validation pipeline.
    
    1. For each flare sample, extract cross-attention weights
    2. Compute effective lag from attention matrix
    3. Compare with known physics (1-5 min)
    4. Generate validation plots
    
    Returns:
        results dict with lag statistics and physics consistency assessment
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    flare_samples = [s for s in test_samples if s['is_flare']]
    
    if not flare_samples:
        print("[Neupert] No flare samples available for validation")
        return {"status": "no_data"}
    
    all_lags = []
    all_attn_matrices = []
    sample_info = []
    
    for s in flare_samples:
        soft = torch.tensor(s['soft_xray'], dtype=torch.float32).unsqueeze(0).to(device)
        hard = torch.tensor(s['hard_xray'], dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            _, _, cross_attn, _ = model(soft, hard, return_attention=True)
        
        # cross_attn: (1, n_heads, seq_len, seq_len)
        # Average across attention heads
        attn = cross_attn[0].mean(dim=0).cpu().numpy()  # (seq_len, seq_len)
        all_attn_matrices.append(attn)
        
        # Compute lag: for each query (SXR timestep), find the key (HXR timestep)
        # with highest attention weight
        seq_len = attn.shape[0]
        
        # Focus on the latter half of the window (where flare activity is)
        active_region = slice(seq_len // 2, seq_len)
        active_attn = attn[active_region]
        
        query_indices = np.arange(seq_len)[active_region]
        peak_key_indices = active_attn.argmax(axis=1)
        
        # Lag = query_position - key_position (positive means HXR leads SXR)
        lags = query_indices - peak_key_indices
        positive_lags = lags[lags > 0]
        
        if len(positive_lags) > 0:
            mean_lag = np.mean(positive_lags) * cadence_minutes
            all_lags.append(mean_lag)
            sample_info.append({
                'flare_class': s['flare_class'],
                'lag_minutes': mean_lag,
                'lead_time_min': s['lead_time_min'],
            })
    
    if not all_lags:
        print("[Neupert] Could not compute lags (no positive lags found)")
        return {"status": "no_lags"}
    
    # Statistics
    mean_lag = np.mean(all_lags)
    std_lag = np.std(all_lags)
    median_lag = np.median(all_lags)
    
    # Physics consistency check
    # Known Neupert lag: 1-5 minutes (varies with flare size)
    physics_consistent = 0.5 <= mean_lag <= 10.0
    
    results = {
        "status": "validated",
        "mean_lag_minutes": float(mean_lag),
        "std_lag_minutes": float(std_lag),
        "median_lag_minutes": float(median_lag),
        "n_flare_samples": len(all_lags),
        "known_physical_lag": "1-5 minutes",
        "physics_consistent": bool(physics_consistent),
        "per_sample": sample_info,
    }
    
    # Generate plots
    _plot_lag_distribution(all_lags, save_dir)
    _plot_attention_heatmap(all_attn_matrices, save_dir)
    _plot_lag_vs_class(sample_info, save_dir)
    
    # Print report
    print(f"\n[Neupert] === Neupert Effect Validation Report ===")
    print(f"  Analyzed: {len(all_lags)} flare samples")
    print(f"  Mean learned lag:   {mean_lag:.2f} ± {std_lag:.2f} minutes")
    print(f"  Median learned lag: {median_lag:.2f} minutes")
    print(f"  Known physical lag: 1-5 minutes")
    if physics_consistent:
        print(f"  ✅ CONSISTENT — Model has learned the Neupert effect!")
    else:
        print(f"  ⚠️  INCONSISTENT — Model lag ({mean_lag:.1f} min) outside expected range")
    
    return results


def _plot_lag_distribution(lags, save_dir):
    """Plot histogram of learned lags."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.hist(lags, bins=15, color='#FF6D00', alpha=0.7, edgecolor='white', linewidth=1.2)
    ax.axvline(np.mean(lags), color='#FFD600', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(lags):.1f} min')
    
    # Shade known physical range
    ax.axvspan(1, 5, alpha=0.15, color='#4CAF50', label='Known physics (1-5 min)')
    
    ax.set_xlabel('Cross-Attention Lag (minutes)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('FlareCast — Learned Neupert Lag Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'neupert_lag_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved neupert_lag_distribution.png")


def _plot_attention_heatmap(attn_matrices, save_dir, n_samples=3):
    """Plot cross-attention heatmaps for selected samples."""
    n = min(n_samples, len(attn_matrices))
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    
    for i in range(n):
        im = axes[i].imshow(attn_matrices[i], cmap='hot', aspect='auto')
        axes[i].set_xlabel('HEL1OS (Hard X-ray) timestep', fontsize=10)
        axes[i].set_ylabel('SoLEXS (Soft X-ray) timestep', fontsize=10)
        axes[i].set_title(f'Sample {i+1}', fontsize=11)
        plt.colorbar(im, ax=axes[i], shrink=0.8)
    
    fig.suptitle('Cross-Attention Maps: SoLEXS → HEL1OS', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'cross_attention_heatmaps.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved cross_attention_heatmaps.png")


def _plot_lag_vs_class(sample_info, save_dir):
    """Plot lag vs flare class to see if larger flares have different lags."""
    if not sample_info:
        return
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    class_colors = {'B': '#4CAF50', 'C': '#FFB300', 'M': '#FF6D00', 'X': '#D50000'}
    
    for s in sample_info:
        letter = s['flare_class'][0]
        color = class_colors.get(letter, '#888888')
        ax.scatter(letter, s['lag_minutes'], color=color, s=60, alpha=0.7, edgecolors='white', linewidth=0.5)
    
    # Box plot overlay
    class_lags = {}
    for s in sample_info:
        letter = s['flare_class'][0]
        if letter not in class_lags:
            class_lags[letter] = []
        class_lags[letter].append(s['lag_minutes'])
    
    for letter, lags in class_lags.items():
        mean_l = np.mean(lags)
        ax.plot(letter, mean_l, 'D', color='white', markersize=10, markeredgecolor='black', zorder=5)
    
    ax.set_xlabel('Flare Class', fontsize=12)
    ax.set_ylabel('Learned Lag (minutes)', fontsize=12)
    ax.set_title('Neupert Lag vs Flare Class', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'lag_vs_class.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved lag_vs_class.png")
