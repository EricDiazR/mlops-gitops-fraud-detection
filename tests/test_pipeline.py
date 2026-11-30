from fastapi.testclient import TestClient
from src.validate_data import generate_synthetic_fraud_data, validate_dataset
from src.train import run_training
from app.drift_detector import calculate_psi

def test_data_quality():
    df = generate_synthetic_fraud_data(n_samples=500, seed=7)
    assert validate_dataset(df) is True

def test_training_quality_gate():
    metrics = run_training(tracking_uri="file:./mlruns_test")
    assert metrics["f1_score"] >= 0.80
    assert metrics["roc_auc"] >= 0.85

def test_psi_drift_calculation():
    ref = [float(x) for x in range(50, 150)]
    same = [float(x) for x in range(50, 150)]
    shifted = [float(x) for x in range(850, 950)]
    assert calculate_psi(ref, same) == 0.0
    assert calculate_psi(ref, shifted) > 0.25

def test_api_inference_and_metrics():
    # Importar después de run_training para asegurar artefactos listos
    from app.main import app
    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "healthy"

    payload = {
        "transaction_id": "TXN-TEST-01",
        "amount": 850.0,
        "habitual_distance_km": 120.0,
        "failed_attempts": 3,
        "hour_of_day": 2
    }
    pred_res = client.post("/predict", json=payload)
    assert pred_res.status_code == 200
    data = pred_res.json()
    assert data["decision"] == "FRAUD_BLOCK"
    assert 0.0 <= data["fraud_probability"] <= 1.0

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert "fraud_predictions_total" in metrics_res.text