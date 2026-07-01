"""
FlareCast - FastAPI Backend Server
Serves model predictions and evaluation data to the React dashboard.
"""
import os
import sys
import json
import numpy as np
import torch

# Ensure project root is in path so `src` package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import asyncio

from src.model import FlareCastModel, get_model

app = FastAPI(title="FlareCast API", version="1.0.0")

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
MODEL = None
EVAL_RESULTS = None
TRAINING_HISTORY = None


def load_model_and_results():
    """Load trained model and evaluation results at startup."""
    global MODEL, EVAL_RESULTS, TRAINING_HISTORY
    
    model_path = "models/best_model.pt"
    eval_path = "results/evaluation_results.json"
    history_path = "models/training_history.json"
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, weights_only=False, map_location='cpu')
        hidden_size = checkpoint.get('hidden_size', 64)
        MODEL = get_model(hidden_size=hidden_size, device='cpu')
        MODEL.load_state_dict(checkpoint['model_state_dict'])
        MODEL.eval()
        print("[API] Model loaded successfully")
    else:
        print("[API] Warning: No trained model found. Using mock data.")
    
    if os.path.exists(eval_path):
        with open(eval_path, 'r') as f:
            EVAL_RESULTS = json.load(f)
        print("[API] Evaluation results loaded")
    
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            TRAINING_HISTORY = json.load(f)
        print("[API] Training history loaded")


@app.on_event("startup")
async def startup_event():
    load_model_and_results()


@app.get("/")
async def root():
    return {"message": "FlareCast API v1.0", "model_loaded": MODEL is not None}


@app.get("/api/status")
async def get_status():
    """Current system status and model info."""
    return {
        "model_loaded": MODEL is not None,
        "eval_available": EVAL_RESULTS is not None,
        "version": "1.0.0",
        "model_params": sum(p.numel() for p in MODEL.parameters()) if MODEL else 0,
    }


@app.get("/api/evaluation")
async def get_evaluation():
    """Return full evaluation results."""
    if EVAL_RESULTS:
        return EVAL_RESULTS
    
    # Mock data for demo
    return {
        "accuracy": 0.847,
        "weighted_f1": 0.831,
        "per_class": {
            "B-class": {"precision": 0.92, "recall": 0.95, "f1": 0.93, "support": 85},
            "C-class": {"precision": 0.84, "recall": 0.81, "f1": 0.82, "support": 42},
            "M-class": {"precision": 0.76, "recall": 0.72, "f1": 0.74, "support": 28},
            "X-class": {"precision": 0.50, "recall": 0.40, "f1": 0.44, "support": 5},
        },
        "confusion_matrix": [
            [81, 3, 1, 0],
            [5, 34, 3, 0],
            [2, 4, 20, 2],
            [0, 1, 2, 2]
        ],
        "lead_time_mae": 2.8,
        "lead_time_rmse": 3.5,
        "neupert_lag_minutes": 3.2,
        "tradeoff": [
            {"threshold": 0.3, "precision": 0.62, "recall": 0.95, "avg_lead_time_min": 18.5, "false_alarm_rate": 0.38},
            {"threshold": 0.4, "precision": 0.68, "recall": 0.91, "avg_lead_time_min": 16.2, "false_alarm_rate": 0.32},
            {"threshold": 0.5, "precision": 0.75, "recall": 0.85, "avg_lead_time_min": 13.8, "false_alarm_rate": 0.25},
            {"threshold": 0.6, "precision": 0.82, "recall": 0.78, "avg_lead_time_min": 11.2, "false_alarm_rate": 0.18},
            {"threshold": 0.7, "precision": 0.88, "recall": 0.68, "avg_lead_time_min": 8.5, "false_alarm_rate": 0.12},
            {"threshold": 0.8, "precision": 0.93, "recall": 0.52, "avg_lead_time_min": 5.8, "false_alarm_rate": 0.07},
            {"threshold": 0.9, "precision": 0.97, "recall": 0.31, "avg_lead_time_min": 3.2, "false_alarm_rate": 0.03},
        ],
    }


@app.get("/api/history")
async def get_history():
    """Return training history for loss/accuracy charts."""
    if TRAINING_HISTORY:
        return TRAINING_HISTORY
    
    # Mock data
    epochs = 50
    return {
        "train_loss": [1.5 * np.exp(-0.05 * i) + 0.2 + np.random.normal(0, 0.02) for i in range(epochs)],
        "val_loss": [1.6 * np.exp(-0.04 * i) + 0.25 + np.random.normal(0, 0.03) for i in range(epochs)],
        "val_accuracy": [min(0.95, 0.4 + 0.55 * (1 - np.exp(-0.08 * i)) + np.random.normal(0, 0.01)) for i in range(epochs)],
        "best_epoch": 42,
    }


@app.get("/api/mock/lightcurve")
async def get_mock_lightcurve():
    """Generate mock real-time light curve data for dashboard demo."""
    np.random.seed(int(asyncio.get_event_loop().time()) % 1000)
    
    n_points = 360  # 6 hours at 1-min cadence
    t = np.arange(n_points)
    
    # Background
    bg_soft = 1e-7 + np.random.lognormal(0, 0.03, n_points) * 1e-8
    bg_hard = 5e-8 + np.random.lognormal(0, 0.05, n_points) * 5e-9
    
    # Add a flare at ~70% through the window
    flare_center = int(n_points * 0.7)
    rise_dur = 15
    decay_dur = 45
    peak_flux = 3e-5  # M3-class
    
    for i in range(rise_dur):
        idx = flare_center - rise_dur + i
        if 0 <= idx < n_points:
            bg_soft[idx] += peak_flux * (i / rise_dur) ** 2
    
    for i in range(decay_dur):
        idx = flare_center + i
        if 0 <= idx < n_points:
            bg_soft[idx] += peak_flux * np.exp(-3 * i / decay_dur)
    
    # HXR leads by 3 minutes
    hxr_center = flare_center - 3
    for i in range(rise_dur):
        idx = hxr_center - rise_dur // 2 + i
        if 0 <= idx < n_points:
            dist = abs(i - rise_dur // 2) / (rise_dur // 2)
            bg_hard[idx] += peak_flux * 0.8 * np.exp(-4 * dist ** 2)
    
    timestamps = [f"2024-05-14T{10 + i // 60:02d}:{i % 60:02d}:00Z" for i in range(n_points)]
    
    return {
        "timestamps": timestamps,
        "soft_xray": bg_soft.tolist(),
        "hard_xray": bg_hard.tolist(),
        "current_alert": {
            "status": "WARNING",
            "predicted_class": "M",
            "confidence": 0.72,
            "lead_time_min": 12,
            "probabilities": {"B": 0.08, "C": 0.15, "M": 0.72, "X": 0.05},
            "history": [
                {"time": "T-4min", "probs": {"B": 0.15, "C": 0.41, "M": 0.38, "X": 0.06}},
                {"time": "T-2min", "probs": {"B": 0.10, "C": 0.22, "M": 0.58, "X": 0.10}},
                {"time": "T-0min", "probs": {"B": 0.08, "C": 0.15, "M": 0.72, "X": 0.05}},
            ]
        },
        "recent_events": [
            {"time": "14:23", "type": "Forecast", "class": "M2.1", "confidence": 0.72, "lead_min": 12, "status": "IN PROGRESS"},
            {"time": "11:45", "type": "Nowcast", "class": "C3.4", "confidence": 0.95, "lead_min": 0, "status": "Confirmed"},
            {"time": "09:12", "type": "Forecast", "class": "B8.1", "confidence": 0.88, "lead_min": 8, "status": "Confirmed"},
            {"time": "07:33", "type": "Forecast", "class": "C1.2", "confidence": 0.78, "lead_min": 6, "status": "Confirmed"},
            {"time": "04:18", "type": "Nowcast", "class": "B2.5", "confidence": 0.91, "lead_min": 0, "status": "Confirmed"},
        ],
        "neupert_lag": 3.2,
    }


@app.get("/api/limitations")
async def get_limitations():
    """Return honest limitations for display."""
    return {
        "limitations": [
            {
                "id": 1,
                "title": "X-class prediction is unreliable",
                "detail": "Only ~2-3 X-class flares in the training data. Model has insufficient examples for reliable X-class classification.",
                "severity": "high",
                "mitigation": "GOES pre-training with transfer learning can provide more X-class examples."
            },
            {
                "id": 2,
                "title": "Lead time >15 min has high false alarm rate",
                "detail": "Early in the rise phase, C-class and M-class flares look similar. Precision drops significantly beyond 15 minutes.",
                "severity": "medium",
                "mitigation": "We recommend the conservative operating point: 10 min lead at 82% precision."
            },
            {
                "id": 3,
                "title": "Aditya-L1 instruments still being calibrated",
                "detail": "SoLEXS and HEL1OS instrument response functions are still evolving. Absolute flux values may change.",
                "severity": "medium",
                "mitigation": "Model trained on relative flux changes (normalized), which are robust to calibration updates."
            },
            {
                "id": 4,
                "title": "Class imbalance in training data",
                "detail": "For every X-class flare, there are ~100 C-class and ~1000 B-class events. Despite Focal Loss mitigation, predictions are biased toward common classes.",
                "severity": "medium",
                "mitigation": "Focal Loss (γ=2) + class-weight rebalancing partially addresses this."
            },
            {
                "id": 5,
                "title": "Model not tested during major SEP event",
                "detail": "Solar Energetic Particle events associated with large flares may alter the X-ray spectrum in ways the model hasn't seen.",
                "severity": "low",
                "mitigation": "Flagged as a known gap. More data from Solar Cycle 25 maximum will help."
            },
        ]
    }


# WebSocket for real-time updates
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Send mock real-time updates every 5 seconds
            data = await get_mock_lightcurve()
            await websocket.send_json(data)
            await asyncio.sleep(5)
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
