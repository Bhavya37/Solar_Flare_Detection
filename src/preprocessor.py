"""
FlareCast - Preprocessor Module
Background subtraction, quality flagging, normalization, and windowing.
"""
import numpy as np
import pandas as pd
from typing import Tuple, Optional


def estimate_background(series: pd.Series, window: str = '30min') -> pd.Series:
    """
    Estimate quiet-Sun background using a running median.
    
    The background is the quiet-Sun flux level. During a flare, the flux
    rises far above this level. We use a LARGE rolling median so that
    flare peaks don't bias the background estimate.
    """
    # Use a large percentile (10th) over a wide window to estimate background
    bg = series.rolling(window, center=True, min_periods=1).quantile(0.10)
    # Fill edges
    bg = bg.ffill().bfill()
    return bg


def subtract_background(df: pd.DataFrame) -> pd.DataFrame:
    """
    Subtract quiet-Sun background from both channels.
    Returns flux above background (excess flux from flares).
    """
    result = df.copy()
    
    for col in ['soft_xray', 'hard_xray']:
        bg = estimate_background(df[col])
        result[f'{col}_bg'] = bg
        result[f'{col}_excess'] = np.maximum(df[col] - bg, 0)
        # Keep original too
    
    return result


def quality_flag(df: pd.DataFrame, gap_threshold_minutes: int = 5) -> pd.DataFrame:
    """
    Flag data quality issues:
    - Large data gaps
    - Negative/zero flux values
    - Extreme outliers (likely SAA or instrument issues)
    """
    result = df.copy()
    result['quality_flag'] = 0  # 0 = good
    
    # Flag negative or zero values
    for col in ['soft_xray', 'hard_xray']:
        result.loc[result[col] <= 0, 'quality_flag'] = 1
    
    # Flag data gaps (large time jumps)
    time_diff = result.index.to_series().diff().dt.total_seconds()
    result.loc[time_diff > gap_threshold_minutes * 60, 'quality_flag'] = 2
    
    # Flag extreme outliers (> 10 sigma from rolling median)
    for col in ['soft_xray', 'hard_xray']:
        rolling_med = result[col].rolling('10min', center=True, min_periods=1).median()
        rolling_std = result[col].rolling('10min', center=True, min_periods=1).std()
        outlier_mask = np.abs(result[col] - rolling_med) > 10 * rolling_std
        result.loc[outlier_mask, 'quality_flag'] = 3
    
    n_flagged = (result['quality_flag'] > 0).sum()
    print(f"[FlareCast] Quality flagging: {n_flagged}/{len(result)} points flagged ({100*n_flagged/len(result):.1f}%)")
    
    return result


def normalize_flux(df: pd.DataFrame, log_transform: bool = True) -> pd.DataFrame:
    """
    Normalize flux values for model input.
    
    Steps:
    1. Log10 transform (flux spans orders of magnitude)
    2. Min-max normalize to [0, 1]
    """
    result = df.copy()
    
    for col in ['soft_xray', 'hard_xray']:
        values = result[col].values.copy()
        
        if log_transform:
            # Clip to prevent log(0)
            values = np.clip(values, 1e-9, None)
            values = np.log10(values)
        
        # Min-max normalize
        vmin, vmax = np.nanpercentile(values, [1, 99])
        if vmax - vmin > 0:
            values = (values - vmin) / (vmax - vmin)
        values = np.clip(values, 0, 1)
        
        result[f'{col}_norm'] = values
        result[f'{col}_log_min'] = vmin
        result[f'{col}_log_max'] = vmax
    
    return result


def compute_features(df: pd.DataFrame, cadence_seconds: int = 60) -> pd.DataFrame:
    """
    Compute engineered features for the model.
    
    Features:
    - Rise rate (derivative) for both channels
    - Rolling mean and std (3-min, 10-min windows)
    - Hard/soft ratio
    - Excess above background
    """
    result = df.copy()
    
    for col in ['soft_xray_norm', 'hard_xray_norm']:
        base = col.replace('_norm', '')
        
        # Rise rate (first derivative)
        result[f'{base}_rise_rate'] = result[col].diff() / (cadence_seconds / 60)
        
        # Second derivative (acceleration)
        result[f'{base}_accel'] = result[f'{base}_rise_rate'].diff()
        
        # Rolling statistics
        for window in ['3min', '10min']:
            result[f'{base}_mean_{window}'] = result[col].rolling(window, center=False, min_periods=1).mean()
            result[f'{base}_std_{window}'] = result[col].rolling(window, center=False, min_periods=1).std()
            result[f'{base}_max_{window}'] = result[col].rolling(window, center=False, min_periods=1).max()
    
    # Hard/soft ratio (in normalized space)
    result['hard_soft_ratio'] = result['hard_xray_norm'] / (result['soft_xray_norm'] + 1e-8)
    
    # Fill NaN from rolling operations
    result = result.ffill().bfill()
    
    return result


def create_labeled_windows(flux_df: pd.DataFrame, flare_cat: pd.DataFrame,
                           window_minutes: int = 60,
                           cadence_seconds: int = 60,
                           pre_flare_minutes: int = 30) -> list:
    """
    Create labeled training windows from continuous data + flare catalogue.
    
    For each flare:
    - Extract a window ending at various points during the rise phase
    - Label with the flare class
    - Record lead time to peak
    
    For quiet periods:
    - Extract windows labeled as 'Q' (quiet)
    
    Returns:
        List of dicts: {soft_xray, hard_xray, features, label, lead_time_min}
    """
    window_size = window_minutes * 60 // cadence_seconds
    
    # Feature columns
    feature_cols = [c for c in flux_df.columns if '_norm' in c or '_rise_rate' in c or 
                    '_mean_' in c or '_std_' in c or '_max_' in c or 'ratio' in c or '_accel' in c]
    
    samples = []
    
    # Class mapping
    class_to_idx = {'B': 0, 'C': 1, 'M': 2, 'X': 3}
    
    # --- FLARE SAMPLES ---
    for _, flare in flare_cat.iterrows():
        peak_time = pd.Timestamp(flare['peak_time'])
        start_time = pd.Timestamp(flare['start_time'])
        fl_class = flare['class_letter']
        
        if fl_class not in class_to_idx:
            continue
        
        # Create samples at different points during the rise phase
        # This gives us multiple training examples per flare with different lead times
        for lead_minutes in [2, 4, 6, 8, 10, 15, 20]:
            sample_end_time = peak_time - pd.Timedelta(minutes=lead_minutes)
            sample_start_time = sample_end_time - pd.Timedelta(minutes=window_minutes)
            
            # Check if the window falls within our data
            mask = (flux_df.index >= sample_start_time) & (flux_df.index <= sample_end_time)
            window_data = flux_df.loc[mask]
            
            if len(window_data) < window_size * 0.8:  # Need at least 80% of expected points
                continue
            
            # Resample to exact window size
            if len(window_data) > window_size:
                window_data = window_data.iloc[-window_size:]
            elif len(window_data) < window_size:
                # Pad with the first value
                pad_size = window_size - len(window_data)
                pad_df = pd.DataFrame([window_data.iloc[0]] * pad_size, 
                                       index=[window_data.index[0] - pd.Timedelta(seconds=i*cadence_seconds) 
                                              for i in range(pad_size, 0, -1)])
                pad_df.columns = window_data.columns
                window_data = pd.concat([pad_df, window_data])
            
            soft = window_data['soft_xray_norm'].values.astype(np.float32) if 'soft_xray_norm' in window_data else None
            hard = window_data['hard_xray_norm'].values.astype(np.float32) if 'hard_xray_norm' in window_data else None
            
            if soft is None or hard is None:
                continue
            
            feat_data = window_data[feature_cols].values.astype(np.float32) if feature_cols else None
            
            samples.append({
                'soft_xray': soft,
                'hard_xray': hard,
                'features': feat_data,
                'label': class_to_idx[fl_class],
                'lead_time_min': float(lead_minutes),
                'flare_class': flare['class'],
                'peak_time': peak_time,
                'is_flare': True,
            })
    
    # --- QUIET SAMPLES ---
    # Sample quiet windows (no flare within ±60 min)
    n_quiet = max(len(samples), 50)  # At least as many quiet as flare samples
    quiet_count = 0
    max_attempts = n_quiet * 10
    attempts = 0
    
    while quiet_count < n_quiet and attempts < max_attempts:
        attempts += 1
        
        # Random timestamp
        rand_idx = np.random.randint(window_size, len(flux_df) - 1)
        rand_time = flux_df.index[rand_idx]
        
        # Check if any flare is within ±60 minutes
        is_near_flare = False
        for _, flare in flare_cat.iterrows():
            peak = pd.Timestamp(flare['peak_time'])
            if abs((rand_time - peak).total_seconds()) < 3600:
                is_near_flare = True
                break
        
        if is_near_flare:
            continue
        
        window_data = flux_df.iloc[rand_idx - window_size:rand_idx]
        
        if len(window_data) < window_size:
            continue
        
        soft = window_data['soft_xray_norm'].values.astype(np.float32) if 'soft_xray_norm' in window_data else None
        hard = window_data['hard_xray_norm'].values.astype(np.float32) if 'hard_xray_norm' in window_data else None
        
        if soft is None or hard is None:
            continue
        
        feat_data = window_data[feature_cols].values.astype(np.float32) if feature_cols else None
        
        # Quiet = "below B-class" — we label it as B (class 0) for the 4-class model
        # Or we can add a 5th "quiet" class. For simplicity, we'll label as B.
        samples.append({
            'soft_xray': soft,
            'hard_xray': hard,
            'features': feat_data,
            'label': 0,  # Quiet → B-class (or sub-B)
            'lead_time_min': 0.0,
            'flare_class': 'Q',
            'peak_time': None,
            'is_flare': False,
        })
        quiet_count += 1
    
    np.random.shuffle(samples)
    
    # Summary
    flare_samples = sum(1 for s in samples if s['is_flare'])
    quiet_samples = sum(1 for s in samples if not s['is_flare'])
    print(f"[FlareCast] Created {len(samples)} training windows: {flare_samples} flare, {quiet_samples} quiet")
    
    return samples


def preprocess_pipeline(flux_df: pd.DataFrame, flare_cat: pd.DataFrame,
                        window_minutes: int = 60) -> Tuple[list, pd.DataFrame]:
    """
    Full preprocessing pipeline: background → quality → normalize → features → windows.
    """
    print("\n[FlareCast] === Preprocessing Pipeline ===")
    
    # Step 1: Background subtraction
    print("[1/5] Background subtraction...")
    df = subtract_background(flux_df)
    
    # Step 2: Quality flagging
    print("[2/5] Quality flagging...")
    df = quality_flag(df)
    
    # Keep only good-quality data
    df = df[df['quality_flag'] == 0].copy()
    
    # Step 3: Normalize
    print("[3/5] Log-transform + normalization...")
    df = normalize_flux(df)
    
    # Step 4: Feature engineering
    print("[4/5] Computing features...")
    df = compute_features(df)
    
    # Step 5: Create labeled windows
    print("[5/5] Creating labeled training windows...")
    samples = create_labeled_windows(df, flare_cat, window_minutes=window_minutes)
    
    print(f"\n[FlareCast] Preprocessing complete. {len(samples)} samples ready.")
    return samples, df
