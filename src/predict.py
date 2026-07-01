"""
FlareCast - Sliding Window Inference
Simulates real-time flare classification with live probability updates.
This is the "demo moment" — shows classification updating as the flare evolves.
"""
import numpy as np
import torch
import json
import os
from typing import Optional


def sliding_window_predict(model, soft_xray: np.ndarray, hard_xray: np.ndarray,
                           window_size: int = 60, step_size: int = 1,
                           device: str = 'cpu') -> list:
    """
    Run sliding window inference across a time-series.
    
    At each step, takes a window of data, runs the model, and records
    the classification probabilities. This shows how the model's
    confidence evolves as a flare develops.
    
    Args:
        model: Trained FlareCastModel
        soft_xray: Full soft X-ray time-series (normalized)
        hard_xray: Full hard X-ray time-series (normalized)
        window_size: Input window in timesteps (60 = 60 minutes)
        step_size: Slide step (1 = every minute)
        device: 'cpu' or 'cuda'
    
    Returns:
        List of prediction dicts for each window position
    """
    model.eval()
    
    n_points = len(soft_xray)
    predictions = []
    class_names = ['B', 'C', 'M', 'X']
    
    for i in range(window_size, n_points, step_size):
        # Extract window
        s = soft_xray[i - window_size:i]
        h = hard_xray[i - window_size:i]
        
        # Convert to tensors
        soft_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0).to(device)
        hard_t = torch.tensor(h, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits, lead_time, cross_attn, temp_attn = model(
                soft_t, hard_t, return_attention=True
            )
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        
        pred_class_idx = probs.argmax()
        
        predictions.append({
            'timestep': i,
            'probabilities': {name: float(probs[j]) for j, name in enumerate(class_names)},
            'predicted_class': class_names[pred_class_idx],
            'confidence': float(probs[pred_class_idx]),
            'lead_time_pred': float(lead_time[0].cpu().item()),
            'soft_xray_value': float(soft_xray[i - 1]),
            'hard_xray_value': float(hard_xray[i - 1]),
        })
    
    return predictions


def simulate_live_classification(model, soft_xray: np.ndarray, hard_xray: np.ndarray,
                                  flare_peak_idx: int, window_size: int = 60,
                                  device: str = 'cpu') -> list:
    """
    Simulate the "live classification updating" demo.
    
    Shows how the model's B/C/M/X probabilities change as we approach
    the flare peak. This is THE demo moment for judges.
    
    Args:
        model: Trained model
        soft_xray: Normalized soft X-ray array
        hard_xray: Normalized hard X-ray array
        flare_peak_idx: Index of the flare peak in the array
        window_size: Input window size
        device: Device
    
    Returns:
        List of snapshots showing probability evolution
    """
    model.eval()
    class_names = ['B', 'C', 'M', 'X']
    
    # Take snapshots at T-20, T-15, T-10, T-8, T-6, T-4, T-2, T-1, T (peak)
    offsets = [-20, -15, -10, -8, -6, -4, -2, -1, 0]
    
    snapshots = []
    for offset in offsets:
        end_idx = flare_peak_idx + offset
        start_idx = end_idx - window_size
        
        if start_idx < 0 or end_idx > len(soft_xray):
            continue
        
        s = soft_xray[start_idx:end_idx]
        h = hard_xray[start_idx:end_idx]
        
        soft_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0).to(device)
        hard_t = torch.tensor(h, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits, lead_time = model(soft_t, hard_t)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        
        pred_idx = probs.argmax()
        
        snapshots.append({
            'time_label': f'T{offset:+d} min' if offset != 0 else 'T (peak)',
            'offset_minutes': offset,
            'probabilities': {name: float(probs[j]) for j, name in enumerate(class_names)},
            'predicted_class': class_names[pred_idx],
            'confidence': float(probs[pred_idx]),
            'lead_time_pred': float(lead_time[0].cpu().item()),
        })
    
    return snapshots


def generate_demo_data(model, test_samples, device='cpu', save_dir='results'):
    """
    Generate all the data needed for the dashboard demo.
    Saves JSON files that the React frontend can consume.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Find a good flare sample for the live demo
    flare_samples = [s for s in test_samples if s['is_flare'] and s['lead_time_min'] >= 8]
    
    if not flare_samples:
        flare_samples = [s for s in test_samples if s['is_flare']]
    
    if not flare_samples:
        print("[Predict] No flare samples for demo. Using first test sample.")
        flare_samples = test_samples[:1]
    
    # Pick the most interesting flare (M or X class preferred)
    best_sample = max(flare_samples, key=lambda s: s['label'])
    
    # Generate sliding window predictions for this sample
    predictions = sliding_window_predict(
        model, best_sample['soft_xray'], best_sample['hard_xray'],
        window_size=30, step_size=1, device=device
    )
    
    # Generate live classification snapshots
    # (for the demo, we treat the end of the sample as the "peak")
    peak_idx = len(best_sample['soft_xray']) - 1
    snapshots = simulate_live_classification(
        model, best_sample['soft_xray'], best_sample['hard_xray'],
        flare_peak_idx=peak_idx, window_size=30, device=device
    )
    
    demo_data = {
        'flare_class': best_sample['flare_class'],
        'true_label': ['B', 'C', 'M', 'X'][best_sample['label']],
        'soft_xray': best_sample['soft_xray'].tolist(),
        'hard_xray': best_sample['hard_xray'].tolist(),
        'sliding_predictions': predictions,
        'live_snapshots': snapshots,
    }
    
    # Save for dashboard
    with open(os.path.join(save_dir, 'demo_data.json'), 'w') as f:
        json.dump(demo_data, f, indent=2)
    
    print(f"\n[Predict] Demo data generated for {best_sample['flare_class']} flare")
    print(f"  Sliding window: {len(predictions)} predictions")
    print(f"  Live snapshots: {len(snapshots)} snapshots")
    
    # Print the live classification evolution
    if snapshots:
        print(f"\n  📊 Live Classification Evolution:")
        for snap in snapshots:
            probs = snap['probabilities']
            pred = snap['predicted_class']
            conf = snap['confidence']
            bar = '█' * int(conf * 20) + '░' * (20 - int(conf * 20))
            print(f"    {snap['time_label']:>10s} | {pred} ({conf:.0%}) {bar}")
    
    return demo_data
