"""Quick test: Verify the full pipeline works end-to-end"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 50)
print("  FlareCast Pipeline Test")
print("=" * 50)

# 1. Data
print("\n[1/5] Testing data_loader...")
from src.data_loader import generate_synthetic_flare_data
df, cat = generate_synthetic_flare_data(n_days=30, n_flare_days=10, seed=42)
print(f"  OK: {len(df)} data points, {len(cat)} flares")

# 2. Preprocessor
print("\n[2/5] Testing preprocessor...")
from src.preprocessor import preprocess_pipeline
samples, proc_df = preprocess_pipeline(df, cat, window_minutes=60)
print(f"  OK: {len(samples)} samples")
if len(samples) > 0:
    s = samples[0]
    keys = list(s.keys())
    print(f"  Sample keys: {keys}")
    feat = s["features"]
    print(f"  Features shape: {feat.shape}")
    print(f"  Label: {s['label']}")

# 3. Model
print("\n[3/5] Testing model...")
from src.model import get_model
model = get_model(hidden_size=64, device='cpu')
n_params = sum(p.numel() for p in model.parameters())
print(f"  OK: {n_params:,} parameters")

# 4. Quick training (just 2 epochs to verify)
print("\n[4/5] Testing training (2 epochs)...")
from src.train import train_model
model, history, test_samples = train_model(
    samples, save_dir='models',
    hidden_size=64, n_epochs=2, batch_size=16,
    learning_rate=1e-3, patience=5, device='cpu'
)
print(f"  OK: Trained. Test samples: {len(test_samples)}")

# 5. Evaluation
print("\n[5/5] Testing evaluation...")
from src.evaluate import full_evaluation
results = full_evaluation(model, test_samples, device='cpu', save_dir='results')
print(f"  OK: Accuracy={results['accuracy']:.3f}, F1={results['weighted_f1']:.3f}")

print("\n" + "=" * 50)
print("  ALL TESTS PASSED!")
print("=" * 50)
