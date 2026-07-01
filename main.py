"""
FlareCast - Main Entry Point
Run this script to execute the full pipeline:
  1. Load/download data
  2. Preprocess
  3. Train model
  4. Evaluate
  5. Generate all plots

Usage:
    python main.py                    # Use synthetic data (instant, no downloads)
    python main.py --source goes      # Download GOES XRS data
    python main.py --source aditya    # Use Aditya-L1 FITS files from data/ folder
"""
import os
import sys
import argparse
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="FlareCast - Solar Flare Prediction Pipeline")
    parser.add_argument('--source', type=str, default='synthetic',
                        choices=['synthetic', 'goes', 'aditya'],
                        help='Data source: synthetic (default), goes (download), aditya (FITS files)')
    parser.add_argument('--start-date', type=str, default='2024-05-01',
                        help='Start date for GOES data (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default='2024-05-31',
                        help='End date for GOES data (YYYY-MM-DD)')
    parser.add_argument('--solexs-dir', type=str, default='data/solexs',
                        help='Directory containing SoLEXS FITS files')
    parser.add_argument('--hel1os-dir', type=str, default='data/hel1os',
                        help='Directory containing HEL1OS FITS files')
    parser.add_argument('--epochs', type=int, default=80,
                        help='Max training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--hidden-size', type=int, default=64,
                        help='LSTM hidden size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--window-minutes', type=int, default=60,
                        help='Input window size in minutes')
    parser.add_argument('--skip-train', action='store_true',
                        help='Skip training, load existing model')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device: cpu or cuda')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("  [*] FlareCast v1.0 - Solar Flare Prediction Pipeline")
    print("=" * 60)
    print(f"  Source:    {args.source}")
    print(f"  Device:    {args.device}")
    print(f"  Epochs:    {args.epochs}")
    print(f"  Hidden:    {args.hidden_size}")
    print(f"  Window:    {args.window_minutes} min")
    print("=" * 60)
    
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # =========================================
    # STEP 1: Load Data
    # =========================================
    print("\n[STEP 1] Loading Data...")
    
    from src.data_loader import (download_goes_xrs, download_flare_catalogue,
                                  load_aditya_fits, generate_synthetic_flare_data)
    
    if args.source == 'synthetic':
        print("  Using synthetic data (no downloads needed)")
        flux_df, flare_cat = generate_synthetic_flare_data(
            n_days=30, n_flare_days=10, seed=42
        )
    
    elif args.source == 'goes':
        print(f"  Downloading GOES XRS: {args.start_date} -> {args.end_date}")
        flux_df = download_goes_xrs(args.start_date, args.end_date)
        flare_cat = download_flare_catalogue(args.start_date, args.end_date)
    
    elif args.source == 'aditya':
        print(f"  Loading Aditya-L1 FITS files...")
        flux_df = load_aditya_fits(args.solexs_dir, args.hel1os_dir)
        flare_cat = download_flare_catalogue(args.start_date, args.end_date)
    
    print(f"\n  Data loaded: {len(flux_df)} data points, {len(flare_cat)} catalogued flares")
    
    # =========================================
    # STEP 2: Preprocess
    # =========================================
    print("\n[STEP 2] Preprocessing...")
    
    from src.preprocessor import preprocess_pipeline
    
    samples, processed_df = preprocess_pipeline(
        flux_df, flare_cat, window_minutes=args.window_minutes
    )
    
    if len(samples) < 10:
        print(f"\n[WARN] Only {len(samples)} samples generated. Need more data.")
        print("  Try: python main.py --source synthetic")
        return
    
    # =========================================
    # STEP 3: Train Model
    # =========================================
    if not args.skip_train:
        print("\n[STEP 3] Training Model...")
        
        from src.train import train_model
        
        model, history, test_samples = train_model(
            samples,
            save_dir='models',
            hidden_size=args.hidden_size,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            patience=15,
            device=args.device,
        )
    else:
        print("\n[STEP 3] Loading existing model...")
        from src.model import get_model
        
        checkpoint = torch.load('models/best_model.pt', weights_only=False, map_location=args.device)
        model = get_model(hidden_size=checkpoint.get('hidden_size', args.hidden_size), device=args.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        test_samples = torch.load('models/test_samples.pt', weights_only=False)
        print(f"  Model loaded. Test samples: {len(test_samples)}")
    
    # =========================================
    # STEP 4: Evaluate
    # =========================================
    print("\n[STEP 4] Full Evaluation...")
    
    from src.evaluate import full_evaluation
    
    results = full_evaluation(
        model, test_samples, device=args.device, save_dir='results'
    )
    
    # =========================================
    # STEP 5: Summary
    # =========================================
    print("\n" + "=" * 60)
    print("  [OK] FlareCast Pipeline Complete!")
    print("=" * 60)
    print(f"\n  Files generated:")
    print(f"     models/best_model.pt          - Trained model checkpoint")
    print(f"     models/training_history.json   - Loss/accuracy history")
    print(f"     results/evaluation_results.json - Full metrics")
    print(f"     results/confusion_matrix.png   - Confusion matrix")
    print(f"     results/tradeoff_curve.png     - Precision vs lead-time")
    print(f"     results/training_history.png   - Loss curves")
    print(f"     results/case_study_*.png       - Detailed case studies")
    
    print(f"\n  Key Results:")
    print(f"     Accuracy:     {results['accuracy']:.1%}")
    print(f"     Weighted F1:  {results['weighted_f1']:.3f}")
    print(f"     Lead-Time MAE: {results['lead_time_mae']:.1f} min")
    print(f"     Neupert Lag:  {results['neupert_lag_minutes']:.1f} min")
    
    print(f"\n  Next steps:")
    print(f"     1. Start API:       python api/server.py")
    print(f"     2. Start dashboard: cd dashboard && npm run dev")
    print(f"     3. Open browser:    http://localhost:5173")
    
    return results


if __name__ == '__main__':
    main()
