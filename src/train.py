import os
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from src.validate_data import generate_synthetic_fraud_data, validate_dataset

MIN_F1_THRESHOLD = 0.80

def run_training(tracking_uri: str = "file:./mlruns"):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("fraud-detection-prod")

    df = generate_synthetic_fraud_data(n_samples=3000, seed=42)
    validate_dataset(df)

    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    params = {"n_estimators": 120, "max_depth": 8, "class_weight": "balanced", "random_state": 42}

    with mlflow.start_run(run_name="rf-fraud-candidate") as run:
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        metrics = {
            "f1_score": round(float(f1_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "precision": round(float(precision_score(y_test, preds)), 4),
            "recall": round(float(recall_score(y_test, preds)), 4),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Guardar distribución base de referencia para monitoreo de Data Drift
        os.makedirs("artifacts", exist_ok=True)
        baseline_stats = {
            "amount_mean": float(X_train["amount"].mean()),
            "amount_std": float(X_train["amount"].std()),
            "distance_mean": float(X_train["habitual_distance_km"].mean()),
            "distance_std": float(X_train["habitual_distance_km"].std()),
            "reference_amounts": X_train["amount"].sample(500, random_state=42).tolist(),
        }
        with open("artifacts/baseline_stats.json", "w") as f:
            json.dump(baseline_stats, f, indent=2)

        mlflow.log_artifact("artifacts/baseline_stats.json")

        print(f"[MLFLOW RUN {run.info.run_id}] Métricas: {metrics}")

        if metrics["f1_score"] < MIN_F1_THRESHOLD:
            raise ValueError(
                f"Quality Gate Fallido: F1={metrics['f1_score']} < {MIN_F1_THRESHOLD}"
            )

        joblib.dump(model, "artifacts/model.joblib")
        with open("artifacts/model_metadata.json", "w") as f:
            json.dump({"run_id": run.info.run_id, "metrics": metrics, "params": params}, f, indent=2)

        print("[QUALITY GATE PASSED] Artefacto exportado en artifacts/model.joblib")
        return metrics

if __name__ == "__main__":
    run_training()