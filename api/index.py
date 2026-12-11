"""
StrokeAI backend (FastAPI, numpy only -> small enough for Vercel).

Local run (from the stroke-app folder):
    uvicorn api.index:app --reload
Open http://127.0.0.1:8000
"""
import json
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL = json.loads((ROOT / "model" / "model.json").read_text(encoding="utf-8"))
METRICS = json.loads((ROOT / "model" / "metrics.json").read_text(encoding="utf-8"))

THRESHOLD = float(METRICS["threshold"])     # the threshold the team defended
LOW_CUTOFF = float(METRICS["low_cutoff"])   # below this -> Low risk

PRE = MODEL["preprocessing"]
LAYERS = [(np.array(l["W"], dtype=np.float64), np.array(l["b"], dtype=np.float64), l["activation"])
          for l in MODEL["layers"]]

app = FastAPI(title="StrokeAI")


class Patient(BaseModel):
    gender: Literal["Male", "Female", "Other"]
    age: float = Field(ge=0, le=120)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=40, le=400)
    bmi: float = Field(ge=10, le=80)
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"]


def preprocess(row: dict) -> np.ndarray:
    """Same steps as the notebook's ColumnTransformer, using the TRAIN statistics."""
    parts = []
    for col, median, mean, scale in zip(PRE["num_cols"], PRE["num_median"], PRE["num_mean"], PRE["num_scale"]):
        v = row.get(col)
        v = median if v is None else float(v)
        parts.append((v - mean) / scale)
    for col, fill, cats in zip(PRE["cat_cols"], PRE["cat_fill"], PRE["cat_categories"]):
        v = row.get(col)
        v = fill if v is None else v
        parts.extend(1.0 if v == c else 0.0 for c in cats)   # unknown category -> all zeros
    return np.array(parts, dtype=np.float64)


def forward(x: np.ndarray) -> np.ndarray:
    for W, b, act in LAYERS:
        x = x @ W + b
        if act == "relu":
            x = np.maximum(x, 0.0)
        elif act == "softmax":
            e = np.exp(x - x.max())
            x = e / e.sum()
    return x


def risk_level(p: float) -> str:
    if p >= THRESHOLD:
        return "High"
    if p >= LOW_CUTOFF:
        return "Medium"
    return "Low"


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/metrics")
def get_metrics():
    return METRICS


@app.post("/api/predict")
def predict(patient: Patient):
    try:
        probs = forward(preprocess(patient.model_dump()))
        probability = float(probs[1])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    return {"probability": probability, "risk": risk_level(probability),
            "threshold": THRESHOLD, "low_cutoff": LOW_CUTOFF}


# Local development only: on Vercel the files in /public are served by its CDN.
PUBLIC = ROOT / "public"
if PUBLIC.exists():
    app.mount("/", StaticFiles(directory=PUBLIC, html=True), name="site")
