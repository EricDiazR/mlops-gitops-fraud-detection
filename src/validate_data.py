import pandas as pd
import numpy as np
import sys

def generate_synthetic_fraud_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Genera dataset transaccional con variables de negocio justificadas."""
    rng = np.random.default_rng(seed)
    amount = rng.exponential(scale=120.0, size=n_samples)
    habitual_distance_km = rng.gamma(shape=2.0, scale=15.0, size=n_samples)
    failed_attempts = rng.poisson(lam=0.3, size=n_samples)
    hour_of_day = rng.integers(0, 24, size=n_samples)

    # Regla latente de fraude con ruido realista
    fraud_score = (
        0.015 * amount
        + 0.04 * habitual_distance_km
        + 1.35 * failed_attempts
        + np.where((hour_of_day >= 1) & (hour_of_day <= 4), 1.1, 0.0)
        + rng.normal(0, 0.8, size=n_samples)
    )
    is_fraud = (fraud_score > 4.2).astype(int)

    return pd.DataFrame({
        "amount": np.round(amount, 2),
        "habitual_distance_km": np.round(habitual_distance_km, 2),
        "failed_attempts": failed_attempts,
        "hour_of_day": hour_of_day,
        "is_fraud": is_fraud
    })

def validate_dataset(df: pd.DataFrame) -> bool:
    """Valida esquema, nulos, rangos físicos y balance mínimo de clases."""
    expected_cols = ["amount", "habitual_distance_km", "failed_attempts", "hour_of_day", "is_fraud"]
    assert list(df.columns) == expected_cols, f"Esquema inválido: {df.columns}"
    assert df.isnull().sum().sum() == 0, "Existen valores nulos en el dataset"
    assert (df["amount"] >= 0).all(), "Montos negativos detectados"
    assert (df["habitual_distance_km"] >= 0).all(), "Distancias negativas detectadas"
    assert (df["failed_attempts"] >= 0).all(), "Intentos fallidos negativos detectados"
    assert df["hour_of_day"].between(0, 23).all(), "Hora del día fuera de rango [0, 23]"

    fraud_rate = df["is_fraud"].mean()
    assert 0.02 <= fraud_rate <= 0.40, f"Tasa de fraude anómala: {fraud_rate:.4f}"
    print(f"[DATA VALIDATION OK] Registros: {len(df)} | Tasa de fraude: {fraud_rate:.2%}")
    return True

if __name__ == "__main__":
    df = generate_synthetic_fraud_data()
    validate_dataset(df)
    df.to_csv("data_validated.csv", index=False)