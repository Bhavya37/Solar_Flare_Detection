"""
FlareCast - FITS File Explorer
Run this on your downloaded PRADAN FITS files to see their exact structure.
This helps us correctly read SoLEXS and HEL1OS data.

Usage:
    python explore_fits.py path/to/any_file.fits
    python explore_fits.py data/solexs/
    python explore_fits.py data/hel1os/
"""
import sys
import os
import numpy as np
from pathlib import Path
from astropy.io import fits

def explore_fits_file(filepath):
    """Print complete structure of a FITS file."""
    print(f"\n{'='*70}")
    print(f"  FILE: {os.path.basename(filepath)}")
    print(f"  SIZE: {os.path.getsize(filepath) / 1024:.1f} KB")
    print(f"{'='*70}")
    
    with fits.open(filepath) as hdul:
        print(f"\n  Total HDUs (extensions): {len(hdul)}")
        
        for i, hdu in enumerate(hdul):
            hdu_type = type(hdu).__name__
            print(f"\n  --- HDU {i}: {hdu.name} ({hdu_type}) ---")
            
            # Key header values
            header = hdu.header
            important_keys = [
                'TELESCOP', 'INSTRUME', 'DETECTOR', 'FILTER',
                'DATE-OBS', 'DATE-END', 'TSTART', 'TSTOP',
                'MJDREF', 'MJDREFF', 'MJDREFI', 'TIMESYS', 'TIMEUNIT', 'TIMEREF',
                'OBJECT', 'EXPOSURE', 'NAXIS', 'NAXIS1', 'NAXIS2',
                'HDUCLASS', 'HDUCLAS1', 'HDUCLAS2',
                'CHANTYPE', 'DETCHANS', 'TFIELDS',
            ]
            
            print("  Header (key values):")
            for key in important_keys:
                if key in header:
                    print(f"    {key:12s} = {header[key]}")
            
            # If it's a table, show columns
            if hasattr(hdu, 'columns') and hdu.columns is not None:
                print(f"\n  Table Columns ({len(hdu.columns)}):")
                for col in hdu.columns:
                    print(f"    {col.name:20s}  format={col.format:8s}  unit={col.unit or 'N/A'}")
                
                # Show data shape and sample values
                if hdu.data is not None and len(hdu.data) > 0:
                    print(f"\n  Data rows: {len(hdu.data)}")
                    for col in hdu.columns:
                        try:
                            vals = hdu.data[col.name]
                            if vals.ndim == 1:
                                print(f"    {col.name:20s}: min={np.nanmin(vals):.6g}, max={np.nanmax(vals):.6g}, mean={np.nanmean(vals):.6g}")
                            else:
                                print(f"    {col.name:20s}: shape={vals.shape}, first_row_sum={np.nansum(vals[0]):.6g}")
                        except Exception as e:
                            print(f"    {col.name:20s}: [could not read: {e}]")
            
            elif hasattr(hdu, 'data') and hdu.data is not None:
                print(f"  Image data shape: {hdu.data.shape}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python explore_fits.py <fits_file_or_directory>")
        print("\nExamples:")
        print("  python explore_fits.py data/solexs/some_file.fits")
        print("  python explore_fits.py data/solexs/")
        sys.exit(1)
    
    target = sys.argv[1]
    
    if os.path.isdir(target):
        fits_files = sorted(Path(target).glob("*.fits")) + sorted(Path(target).glob("*.FITS"))
        if not fits_files:
            print(f"No FITS files found in {target}")
            sys.exit(1)
        
        print(f"Found {len(fits_files)} FITS files in {target}")
        # Explore first 2 files in detail
        for f in fits_files[:2]:
            explore_fits_file(str(f))
        
        if len(fits_files) > 2:
            print(f"\n... and {len(fits_files) - 2} more files")
    else:
        explore_fits_file(target)
    
    print("\n" + "="*70)
    print("  NEXT STEP: Share this output with me and I'll update the data loader")
    print("  to read your exact FITS format correctly!")
    print("="*70)


if __name__ == '__main__':
    main()
