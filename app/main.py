import os
import json
import time
import uuid
import logging
from datetime import datetime, timezone
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from app.drift_detector import calculate_psi

# Configuración de Bitácora de Auditoría estructurada en JSON
os.makedirs("logs", exist_ok=True)
audit_logger = logging.getLogger("audit")
audit_logger.setLevel(logging.INFO)
fh = logging.FileHandler("logs/audit_trail.jsonl")
audit_logger.addHandler(fh)

app = FastAPI(title="Fraud Detection MLOps Service", version="1.2.0")

# Métricas Prometheus
PREDICTIONS_TOTAL = Counter("fraud_predictions_total", "Total de inferencias", ["decision"])
INFERENCE_LATENCY = Histogram(
    "fraud_inference_latency_seconds",
    "Latencia de inferencia en segundos",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5]
)
DATA_DRIFT_PSI = Gauge("fraud_data_drift_psi", "Population Stability Index del monto transaccional")

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
BASELINE_PATH = os.getenv("BASELINE_PATH", "artifacts/baseline_stats.json")
META_PATH = os.getenv("META_PATH", "artifacts/model_metadata.json")

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
baseline_data = json.load(open(BASELINE_PATH)) if os.path.exists(BASELINE_PATH) else {"reference_amounts": []}
model_meta = json.load(open(META_PATH)) if os.path.exists(META_PATH) else {"run_id": "local-dev"}
live_amounts_window: list[float] = []

class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., example="TXN-90812")
    amount: float = Field(..., ge=0, example=480.50)
    habitual_distance_km: float = Field(..., ge=0, example=65.2)
    failed_attempts: int = Field(..., ge=0, example=2)
    hour_of_day: int = Field(..., ge=0, le=23, example=3)

@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_run_id": model_meta.get("run_id"),
        "service_version": "1.2.0"
    }

@app.post("/predict")
def predict(tx: TransactionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado en producción")

    start = time.perf_counter()
    features = pd.DataFrame([{
        "amount": tx.amount,
        "habitual_distance_km": tx.habitual_distance_km,
        "failed_attempts": tx.failed_attempts,
        "hour_of_day": tx.hour_of_day
    }])

    prob = float(model.predict_proba(features)[0][1])
    decision = "FRAUD_BLOCK" if prob >= 0.55 else "APPROVED"
    elapsed = time.perf_counter() - start

    # Actualizar métricas y ventana de drift
    PREDICTIONS_TOTAL.labels(decision=decision).inc()
    INFERENCE_LATENCY.observe(elapsed)
    live_amounts_window.append(tx.amount)
    if len(live_amounts_window) > 200:
        live_amounts_window.pop(0)

    psi_val = calculate_psi(baseline_data.get("reference_amounts", []), live_amounts_window)
    DATA_DRIFT_PSI.set(psi_val)

    # Registro inmutable de auditoría
    audit_record = {
        "audit_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "transaction_id": tx.transaction_id,
        "model_run_id": model_meta.get("run_id"),
        "inputs": tx.model_dump(),
        "fraud_probability": round(prob, 4),
        "decision": decision,
        "latency_ms": round(elapsed * 1000, 2),
        "current_psi": psi_val
    }
    audit_logger.info(json.dumps(audit_record))

    return {
        "transaction_id": tx.transaction_id,
        "decision": decision,
        "fraud_probability": round(prob, 4),
        "model_run_id": model_meta.get("run_id"),
        "psi_drift": psi_val
    }

@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)