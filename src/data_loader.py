"""
FlareCast - Data Loader Module
Handles GOES XRS data download (primary) and Aditya-L1 FITS reading (when available).
"""
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path


def download_goes_xrs(start_date: str, end_date: str, satellite: int = 16,
                      save_dir: str = "data/goes") -> pd.DataFrame:
    """
    Download GOES XRS soft/hard X-ray flux data via SunPy.
    
    GOES XRS has two channels:
    - xrsb (1-8 Angstrom): Soft X-ray → proxy for SoLEXS
    - xrsa (0.5-4 Angstrom): Shorter wavelength, responds faster → proxy for HEL1OS
    
    Args:
        start_date: Start date string 'YYYY-MM-DD'
        end_date: End date string 'YYYY-MM-DD'
        satellite: GOES satellite number (16 or 18)
        save_dir: Directory to save downloaded files
        
    Returns:
        DataFrame with columns: timestamp, soft_xray, hard_xray
    """
    from sunpy.net import Fido, attrs as a
    from sunpy import timeseries as ts
    
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"[FlareCast] Downloading GOES-{satellite} XRS data: {start_date} → {end_date}")
    
    # Search for GOES XRS data
    result = Fido.search(
        a.Time(start_date, end_date),
        a.Instrument("XRS"),
        a.goes.SatelliteNumber(satellite)
    )
    
    print(f"[FlareCast] Found {len(result[0])} files. Downloading...")
    files = Fido.fetch(result, path=save_dir + "/{file}")
    
    # Load into TimeSeries
    goes_ts = ts.TimeSeries(files, concatenate=True)
    df = goes_ts.to_dataframe()
    
    # Rename columns to our standard names
    # GOES-16+ uses 'xrsa' and 'xrsb' column names
    col_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if 'xrsb' in col_lower or 'b_flux' in col_lower:
            col_map[col] = 'soft_xray'  # 1-8 Å → SoLEXS proxy
        elif 'xrsa' in col_lower or 'a_flux' in col_lower:
            col_map[col] = 'hard_xray'  # 0.5-4 Å → HEL1OS proxy
    
    if not col_map:
        # Fallback: try to identify columns by position
        cols = [c for c in df.columns if df[c].dtype in [np.float64, np.float32]]
        if len(cols) >= 2:
            col_map[cols[0]] = 'hard_xray'
            col_map[cols[1]] = 'soft_xray'
    
    df = df.rename(columns=col_map)
    df.index.name = 'timestamp'
    
    # Keep only the columns we need
    keep_cols = [c for c in ['soft_xray', 'hard_xray'] if c in df.columns]
    df = df[keep_cols]
    
    # Remove rows with NaN or negative values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    df = df[(df > 0).all(axis=1)]
    
    print(f"[FlareCast] Loaded {len(df)} data points from GOES-{satellite}")
    print(f"  Soft X-ray range: {df['soft_xray'].min():.2e} — {df['soft_xray'].max():.2e} W/m²")
    print(f"  Hard X-ray range: {df['hard_xray'].min():.2e} — {df['hard_xray'].max():.2e} W/m²")
    
    return df


def download_flare_catalogue(start_date: str, end_date: str,
                              save_path: str = "data/flare_catalogue.csv") -> pd.DataFrame:
    """
    Download NOAA/SWPC solar flare event list.
    
    Uses the NOAA SWPC JSON API for recent flares, 
    or HEK (Heliophysics Event Knowledgebase) for historical data.
    
    Returns:
        DataFrame with columns: start_time, peak_time, end_time, class, class_num, peak_flux
    """
    from sunpy.net import hek
    
    print(f"[FlareCast] Downloading flare catalogue: {start_date} → {end_date}")
    
    client = hek.HEKClient()
    
    # Query for flares
    result = client.search(
        hek.attrs.Time(start_date, end_date),
        hek.attrs.EventType("FL"),  # FL = Flare
        hek.attrs.FRM.Name("SWPC")  # SWPC is the standard source
    )
    
    if len(result) == 0:
        # Try without FRM filter
        result = client.search(
            hek.attrs.Time(start_date, end_date),
            hek.attrs.EventType("FL")
        )
    
    flares = []
    for event in result:
        fl_class = event.get('fl_goescls', '')
        if not fl_class:
            continue
            
        # Parse flare class to numeric value
        class_letter = fl_class[0].upper() if fl_class else ''
        class_num = 0.0
        try:
            class_num = float(fl_class[1:]) if len(fl_class) > 1 else 1.0
        except (ValueError, IndexError):
            class_num = 1.0
        
        # Convert to peak flux (W/m²)
        class_multipliers = {'A': 1e-8, 'B': 1e-7, 'C': 1e-6, 'M': 1e-5, 'X': 1e-4}
        peak_flux = class_multipliers.get(class_letter, 1e-7) * class_num
        
        flares.append({
            'start_time': pd.Timestamp(event.get('event_starttime', '')),
            'peak_time': pd.Timestamp(event.get('event_peaktime', '')),
            'end_time': pd.Timestamp(event.get('event_endtime', '')),
            'class': fl_class,
            'class_letter': class_letter,
            'class_num': class_num,
            'peak_flux': peak_flux,
        })
    
    df = pd.DataFrame(flares)
    
    if len(df) > 0:
        df = df.sort_values('start_time').reset_index(drop=True)
        # Remove duplicates (same peak time)
        df = df.drop_duplicates(subset=['peak_time'], keep='first')
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    
    # Summary
    for letter in ['B', 'C', 'M', 'X']:
        count = len(df[df['class_letter'] == letter])
        if count > 0:
            print(f"  {letter}-class: {count} flares")
    
    print(f"[FlareCast] Total: {len(df)} flares catalogued")
    return df


def load_aditya_fits(solexs_dir: str, hel1os_dir: str) -> pd.DataFrame:
    """
    Load Aditya-L1 SoLEXS and HEL1OS data from FITS files.
    
    This loader reads Level-1 FITS files downloaded from the PRADAN portal.
    The exact column names may vary — this function auto-detects them.
    
    Args:
        solexs_dir: Path to directory containing SoLEXS FITS files
        hel1os_dir: Path to directory containing HEL1OS FITS files
        
    Returns:
        DataFrame with columns: timestamp (index), soft_xray, hard_xray
    """
    from astropy.io import fits
    from astropy.time import Time
    
    def read_fits_lightcurve(fits_dir, label):
        """Read all FITS files in a directory and extract light curve."""
        all_data = []
        fits_files = sorted(Path(fits_dir).glob("*.fits")) + sorted(Path(fits_dir).glob("*.FITS"))
        
        if not fits_files:
            raise FileNotFoundError(f"No FITS files found in {fits_dir}")
        
        print(f"[FlareCast] Reading {len(fits_files)} {label} FITS files...")
        
        for fpath in fits_files:
            try:
                with fits.open(str(fpath)) as hdul:
                    # Try to find the data extension (usually ext 1 or 2)
                    for ext_idx in range(1, len(hdul)):
                        ext = hdul[ext_idx]
                        if hasattr(ext, 'data') and ext.data is not None:
                            data = ext.data
                            columns = ext.columns.names if hasattr(ext, 'columns') else []
                            
                            # Find time column
                            time_col = None
                            for c in columns:
                                if c.upper() in ['TIME', 'MJD', 'DATE', 'TIMESTAMP', 'UTC']:
                                    time_col = c
                                    break
                            
                            # Find flux/count rate column
                            flux_col = None
                            for c in columns:
                                cu = c.upper()
                                if any(kw in cu for kw in ['FLUX', 'RATE', 'COUNT', 'INTENSITY', 'SIGNAL']):
                                    flux_col = c
                                    break
                            
                            if time_col is None:
                                # Use first numeric column as time
                                time_col = columns[0] if columns else None
                            if flux_col is None and len(columns) > 1:
                                flux_col = columns[1]
                            
                            if time_col and flux_col:
                                times = data[time_col]
                                fluxes = data[flux_col]
                                
                                # Handle multi-dimensional flux (take sum or first channel)
                                if fluxes.ndim > 1:
                                    fluxes = np.sum(fluxes, axis=1) if fluxes.ndim == 2 else fluxes.flatten()
                                
                                # Convert times to datetime
                                header = ext.header
                                mjdref = header.get('MJDREF', header.get('MJDREFF', 0)) + header.get('MJDREFI', 0)
                                timesys = header.get('TIMESYS', 'UTC')
                                timeunit = header.get('TIMEUNIT', 's')
                                
                                if mjdref > 0:
                                    # Time is offset from MJD reference
                                    if timeunit.lower() == 's':
                                        timestamps = Time(mjdref + times / 86400.0, format='mjd').datetime
                                    else:
                                        timestamps = Time(mjdref + times, format='mjd').datetime
                                elif np.mean(times) > 40000 and np.mean(times) < 70000:
                                    # Times are MJD values directly
                                    timestamps = Time(times, format='mjd').datetime
                                else:
                                    # Times might be seconds from start
                                    date_obs = header.get('DATE-OBS', header.get('DATE_OBS', ''))
                                    if date_obs:
                                        t0 = pd.Timestamp(date_obs)
                                        timestamps = [t0 + pd.Timedelta(seconds=float(t)) for t in times]
                                    else:
                                        continue
                                
                                for t, f in zip(timestamps, fluxes):
                                    if np.isfinite(f) and f > 0:
                                        all_data.append({'timestamp': pd.Timestamp(t), 'flux': float(f)})
                                
                                break  # Found data in this extension
            except Exception as e:
                print(f"  Warning: Could not read {fpath.name}: {e}")
                continue
        
        if not all_data:
            raise ValueError(f"No valid data extracted from {label} FITS files")
        
        df = pd.DataFrame(all_data)
        df = df.set_index('timestamp').sort_index()
        df = df[~df.index.duplicated(keep='first')]
        print(f"  Loaded {len(df)} data points from {label}")
        return df
    
    # Read both instruments
    solexs_df = read_fits_lightcurve(solexs_dir, "SoLEXS")
    hel1os_df = read_fits_lightcurve(hel1os_dir, "HEL1OS")
    
    # Align to common time base (resample to 1-minute cadence)
    solexs_1min = solexs_df.resample('1min').mean()
    hel1os_1min = hel1os_df.resample('1min').mean()
    
    # Merge on timestamp
    merged = pd.DataFrame({
        'soft_xray': solexs_1min['flux'],
        'hard_xray': hel1os_1min['flux']
    })
    merged = merged.dropna()
    merged.index.name = 'timestamp'
    
    print(f"[FlareCast] Merged Aditya-L1 data: {len(merged)} aligned timestamps")
    return merged


def generate_synthetic_flare_data(n_days: int = 30, n_flare_days: int = 10,
                                   cadence_seconds: int = 60,
                                   seed: int = 42) -> tuple:
    """
    Generate realistic synthetic dual-channel X-ray data for testing.
    Useful when real data is not yet available.
    
    Generates:
    - Quiet Sun background with realistic noise
    - B, C, M, X class flares with proper temporal profiles
    - Hard X-ray leading soft X-ray (Neupert effect)
    
    Returns:
        (flux_df, flare_catalogue_df)
    """
    np.random.seed(seed)
    
    n_points = n_days * 24 * 3600 // cadence_seconds
    timestamps = pd.date_range('2024-05-01', periods=n_points, freq=f'{cadence_seconds}s')
    
    # Quiet Sun background
    bg_soft = 1e-7  # ~B1 level
    bg_hard = 5e-8
    
    soft_xray = np.full(n_points, bg_soft) + np.random.lognormal(0, 0.05, n_points) * bg_soft * 0.1
    hard_xray = np.full(n_points, bg_hard) + np.random.lognormal(0, 0.08, n_points) * bg_hard * 0.1
    
    # Add slow solar rotation modulation
    rotation_period = 27 * 24 * 3600 / cadence_seconds
    modulation = 1 + 0.15 * np.sin(2 * np.pi * np.arange(n_points) / rotation_period)
    soft_xray *= modulation
    hard_xray *= modulation
    
    # Generate flare events
    flare_catalogue = []
    flare_classes = ['B', 'C', 'M', 'X']
    class_weights = [0.4, 0.35, 0.2, 0.05]  # Realistic distribution
    class_base_flux = {'B': 1e-7, 'C': 1e-6, 'M': 1e-5, 'X': 1e-4}
    
    # Pick random days for flares
    flare_day_indices = sorted(np.random.choice(n_days, size=n_flare_days, replace=False))
    
    for day_idx in flare_day_indices:
        # 1-3 flares per flare day
        n_flares_today = np.random.choice([1, 2, 3], p=[0.5, 0.35, 0.15])
        
        for _ in range(n_flares_today):
            # Random time within the day
            hour = np.random.uniform(0, 23)
            flare_center = int(day_idx * 24 * 3600 / cadence_seconds + hour * 3600 / cadence_seconds)
            
            if flare_center >= n_points - 200 or flare_center < 100:
                continue
            
            # Random class
            fl_class = np.random.choice(flare_classes, p=class_weights)
            fl_subclass = np.random.uniform(1.0, 9.9)
            peak_flux = class_base_flux[fl_class] * fl_subclass
            
            # Flare temporal profile
            rise_duration = int(np.random.uniform(3, 15) * 60 / cadence_seconds)  # 3-15 min rise
            decay_duration = int(rise_duration * np.random.uniform(2, 5))  # Decay is 2-5x rise
            
            # Hard X-ray: impulsive spike (leads soft by 1-5 min)
            hxr_lead = int(np.random.uniform(1, 5) * 60 / cadence_seconds)
            hxr_peak = peak_flux * np.random.uniform(0.5, 2.0)
            hxr_duration = int(rise_duration * 0.6)  # HXR is more impulsive
            
            # Generate soft X-ray profile (gradual rise, slow decay)
            for i in range(rise_duration):
                idx = flare_center - rise_duration + i
                if 0 <= idx < n_points:
                    frac = i / rise_duration
                    soft_xray[idx] += peak_flux * frac ** 2
            
            for i in range(decay_duration):
                idx = flare_center + i
                if 0 <= idx < n_points:
                    frac = i / decay_duration
                    soft_xray[idx] += peak_flux * np.exp(-3 * frac)
            
            # Generate hard X-ray profile (sharp spike, earlier)
            hxr_center = flare_center - hxr_lead
            for i in range(hxr_duration * 2):
                idx = hxr_center - hxr_duration + i
                if 0 <= idx < n_points:
                    dist = abs(i - hxr_duration) / hxr_duration
                    hard_xray[idx] += hxr_peak * np.exp(-4 * dist ** 2)
            
            # Record in catalogue
            start_idx = max(0, flare_center - rise_duration - hxr_lead)
            end_idx = min(n_points - 1, flare_center + decay_duration)
            
            flare_catalogue.append({
                'start_time': timestamps[start_idx],
                'peak_time': timestamps[flare_center],
                'end_time': timestamps[end_idx],
                'class': f"{fl_class}{fl_subclass:.1f}",
                'class_letter': fl_class,
                'class_num': fl_subclass,
                'peak_flux': peak_flux,
                'hxr_lead_minutes': hxr_lead * cadence_seconds / 60,
            })
    
    flux_df = pd.DataFrame({
        'soft_xray': soft_xray,
        'hard_xray': hard_xray
    }, index=timestamps)
    flux_df.index.name = 'timestamp'
    
    cat_df = pd.DataFrame(flare_catalogue).sort_values('start_time').reset_index(drop=True)
    
    print(f"[FlareCast] Generated synthetic data: {n_days} days, {len(cat_df)} flares")
    for letter in ['B', 'C', 'M', 'X']:
        count = len(cat_df[cat_df['class_letter'] == letter])
        if count > 0:
            print(f"  {letter}-class: {count}")
    
    return flux_df, cat_df
