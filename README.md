# ☀️ FlareCast — Solar Flare Prediction from Aditya-L1

**PS15: Forecasting & Nowcasting Solar Flares using SoLEXS and HEL1OS Data**

A dual-channel X-ray fusion model that predicts solar flare class (B/C/M/X) during the rise phase, before the peak, with uncertainty quantification and physics validation.

## Quick Start

### 1. Install Dependencies
```bash
cd flarecast
pip install -r requirements.txt
```

### 2. Run the Full Pipeline (Synthetic Data — No Downloads)
```bash
python main.py
```
This uses built-in synthetic data to demonstrate the entire pipeline instantly.

### 3. Run with Real GOES Data
```bash
python main.py --source goes --start-date 2024-05-01 --end-date 2024-05-31
```

### 4. Run with Aditya-L1 Data
Place SoLEXS FITS files in `data/solexs/` and HEL1OS FITS files in `data/hel1os/`, then:
```bash
python main.py --source aditya
```

### 5. Start the Dashboard
```bash
# Terminal 1: Start API
python api/server.py

# Terminal 2: Start React Dashboard
cd dashboard
npm install
npm run dev
```
Open http://localhost:5173 in your browser.

## Architecture

```
Soft X-ray (SoLEXS) → LSTM Encoder 1 ─┐
                                         ├→ Cross-Attention → Classification (B/C/M/X)
Hard X-ray (HEL1OS) → LSTM Encoder 2 ─┘   (learns Neupert    + Lead-Time Estimation
                                            effect lag)
```

## Project Structure
```
flarecast/
├── main.py              # Run full pipeline
├── requirements.txt     # Python dependencies
├── src/
│   ├── data_loader.py   # GOES/Aditya-L1/synthetic data loading
│   ├── preprocessor.py  # Background subtraction, normalization
│   ├── model.py         # Dual-Stream LSTM + Cross-Attention
│   ├── train.py         # Training with Focal Loss
│   └── evaluate.py      # Metrics, tradeoff curves, Neupert validation
├── api/
│   └── server.py        # FastAPI backend
├── dashboard/           # React frontend
├── models/              # Saved checkpoints
└── results/             # Evaluation plots and metrics
```

## Key Features
- **Dual-Stream Cross-Attention** — Learns hard→soft X-ray temporal lag (Neupert effect)
- **Rise-Phase Classification** — Predicts flare class before the peak
- **Focal Loss** — Handles severe B/C/M/X class imbalance
- **Precision vs Lead-Time Tradeoff** — Operational decision support
- **Physics Validation** — Verifies learned attention matches known physics
- **Honest Limitations** — Transparent about weaknesses
