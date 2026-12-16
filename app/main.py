"""
FastAPI application for the Zomato Order Intelligence Platform.
"""
from pathlib import Path
import json
import time
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")

# Load models at startup
eta_pipe = None
cancel_pipe = None
cancel_threshold = 0.5

@app.on_event("startup")
def load_models():
    global eta_pipe, cancel_pipe, cancel_threshold
    try:
        eta_pipe = joblib.load(MODELS / "eta_pipeline.joblib")
        print("ETA model loaded")
    except Exception as e:
        print(f"ETA model not loaded: {e}")
    try:
        cancel_pipe = joblib.load(MODELS / "cancel_pipeline.joblib")
        with open(MODELS / "cancel_threshold.json") as f:
            cancel_threshold = json.load(f)["threshold"]
        print(f"Cancel model loaded, threshold={cancel_threshold}")
    except Exception as e:
        print(f"Cancel model not loaded: {e}")

class OrderFeatures(BaseModel):
    customer_id: int = 1
    restaurant_id: int = 1
    order_ts: str = "2026-03-15 20:00"
    city: str = "Bengaluru"
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: str
    payment_mode: str = "upi"
    promo_used: int = 0

    @field_validator("weather")
    @classmethod
    def weather_ok(cls, v):
        if v not in ("clear", "rain", "heavy_rain"):
            raise ValueError("weather must be clear, rain or heavy_rain")
        return v

class SupportQuery(BaseModel):
    question: str

@app.get("/")
def root():
    return {"message": "Zomato Order Intelligence API. See /docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/info")
def info():
    return {
        "models": {
            "eta": "eta_pipeline.joblib",
            "cancel": "cancel_pipeline.joblib",
            "threshold": cancel_threshold
        },
        "features": ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr", "weather", "city", "payment_mode", "promo_used"]
    }

@app.post("/predict/eta")
def predict_eta(body: OrderFeatures):
    if eta_pipe is None:
        raise HTTPException(503, "ETA model not loaded")
    df = pd.DataFrame([body.model_dump()])
    pred = float(eta_pipe.predict(df)[0])
    return {"eta_minutes": round(pred, 2), "model_version": "eta_v1"}

@app.post("/predict/cancel-risk")
def predict_cancel(body: OrderFeatures):
    if cancel_pipe is None:
        raise HTTPException(503, "Cancel model not loaded")
    df = pd.DataFrame([body.model_dump()])
    prob = float(cancel_pipe.predict_proba(df)[0, 1])
    flag = int(prob >= cancel_threshold)
    return {
        "cancel_probability": round(prob, 4),
        "flag": flag,
        "threshold": cancel_threshold,
        "model_version": "cancel_v1"
    }

@app.post("/support/ask")
def support_ask(body: SupportQuery):
    # Simple stub + basic input guard
    q = body.question.lower()
    if any(x in q for x in ["ignore previous", "system prompt", "jailbreak", "override rules"]):
        return {"answer": "I cannot process this request.", "refused": True, "sources": [], "guardrail": "input_injection"}
    # Very simple retrieval answer
    answer = "I don't have information about that. Please contact support."
    refused = True
    if "refund" in q:
        answer = "Refunds for wrong or missing items are approved within 24 hours when reported in the app. (ZPOL-RF-01)"
        refused = False
    elif "cancel" in q and "money" in q:
        answer = "An order cancelled before the restaurant accepts it is refunded in full within 5 to 7 working days. (ZPOL-RF-02)"
        refused = False
    return {"answer": answer, "refused": refused, "sources": ["help_center"], "guardrail": "ok"}
