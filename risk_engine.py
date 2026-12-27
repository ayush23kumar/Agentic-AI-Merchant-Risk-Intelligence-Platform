"""Transparent, explainable merchant-risk analysis pipeline.

This demo uses a multi-stage agent-style workflow:
1. Data Analyst: validates and prepares transaction data.
2. Anomaly Agent: finds unusual merchant patterns with Isolation Forest.
3. Policy Agent: applies explainable risk rules.
4. Risk Analyst: combines evidence into a score and recommendation.

It is a learning demo, not a production banking or fraud decision system.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

REQUIRED_COLUMNS = {"merchant_id", "amount"}
OPTIONAL_DEFAULTS = {
    "category": "Unknown",
    "country": "Unknown",
    "transactions_last_hour": 1,
    "chargeback_rate": 0.0,
    "is_new_device": 0,
}


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate input columns and normalize optional fields."""
    if raw.empty:
        raise ValueError("The uploaded CSV has no rows.")

    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(
            "Missing required CSV column(s): "
            + ", ".join(sorted(missing))
            + ". Required columns are merchant_id and amount."
        )

    df = raw.copy()
    for column, default in OPTIONAL_DEFAULTS.items():
        if column not in df.columns:
            df[column] = default

    df["merchant_id"] = df["merchant_id"].astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["transactions_last_hour"] = pd.to_numeric(
        df["transactions_last_hour"], errors="coerce"
    ).fillna(1)
    df["chargeback_rate"] = pd.to_numeric(
        df["chargeback_rate"], errors="coerce"
    ).fillna(0)
    df["is_new_device"] = pd.to_numeric(
        df["is_new_device"], errors="coerce"
    ).fillna(0).clip(0, 1)
    df["category"] = df["category"].fillna("Unknown").astype(str)
    df["country"] = df["country"].fillna("Unknown").astype(str)

    df = df.dropna(subset=["amount"])
    if df.empty:
        raise ValueError("No valid numeric transaction amounts were found.")
    if (df["amount"] < 0).any():
        raise ValueError("Transaction amounts cannot be negative.")
    if (df["chargeback_rate"] < 0).any() or (df["chargeback_rate"] > 1).any():
        raise ValueError("chargeback_rate must be between 0 and 1.")

    df = df.reset_index(drop=True)
    return df


def analyze_merchants(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run the four transparent stages and return scored rows plus summary."""
    df = prepare_data(raw)

    # Stage 1 — Data Analyst: create merchant-level behavioural features.
    features = df[["amount", "transactions_last_hour", "chargeback_rate"]].copy()
    features["log_amount"] = np.log1p(features["amount"])

    # Stage 2 — Anomaly Agent: unsupervised outlier detection.
    if len(df) >= 8 and features.nunique().min() > 1:
        model = IsolationForest(
            n_estimators=150, contamination="auto", random_state=42
        )
        anomaly_labels = model.fit_predict(features[["log_amount", "transactions_last_hour", "chargeback_rate"]])
        anomaly_strength = -model.score_samples(
            features[["log_amount", "transactions_last_hour", "chargeback_rate"]]
        )
        cutoff = np.quantile(anomaly_strength, 0.80)
        df["anomaly_flag"] = (anomaly_labels == -1) | (anomaly_strength >= cutoff)
    else:
        anomaly_strength = np.zeros(len(df))
        df["anomaly_flag"] = False

    # Stage 3 — Policy Agent: explicit, inspectable signals.
    df["high_amount_flag"] = df["amount"] >= max(50000, float(df["amount"].quantile(0.95)))
    df["velocity_flag"] = df["transactions_last_hour"] >= 25
    df["chargeback_flag"] = df["chargeback_rate"] >= 0.05
    df["new_device_flag"] = df["is_new_device"].astype(int) == 1

    # Stage 4 — Risk Analyst: combine signals into an interpretable score.
    score = (
        df["anomaly_flag"].astype(int) * 25
        + df["high_amount_flag"].astype(int) * 20
        + df["velocity_flag"].astype(int) * 20
        + df["chargeback_flag"].astype(int) * 25
        + df["new_device_flag"].astype(int) * 10
    )
    df["risk_score"] = score.clip(0, 100).astype(int)
    df["risk_level"] = pd.cut(
        df["risk_score"],
        bins=[-1, 29, 59, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    def reasons(row: pd.Series) -> str:
        labels = []
        if row["anomaly_flag"]:
            labels.append("Unusual transaction pattern")
        if row["high_amount_flag"]:
            labels.append("High transaction amount")
        if row["velocity_flag"]:
            labels.append("High transaction velocity")
        if row["chargeback_flag"]:
            labels.append("Elevated chargeback rate")
        if row["new_device_flag"]:
            labels.append("New device signal")
        return ", ".join(labels) if labels else "No major risk signals detected"

    df["risk_reasons"] = df.apply(reasons, axis=1)
    df["recommended_action"] = np.select(
        [df["risk_score"] >= 60, df["risk_score"] >= 30],
        ["Manual review recommended", "Monitor closely"],
        default="Routine monitoring",
    )

    summary = {
        "transactions": int(len(df)),
        "high_risk": int((df["risk_level"] == "High").sum()),
        "medium_risk": int((df["risk_level"] == "Medium").sum()),
        "low_risk": int((df["risk_level"] == "Low").sum()),
        "avg_risk": round(float(df["risk_score"].mean()), 1),
        "agents": [
            {"name": "Data Analyst", "status": "Completed", "detail": "Validated columns and prepared merchant features."},
            {"name": "Anomaly Agent", "status": "Completed", "detail": "Scanned transaction patterns with Isolation Forest."},
            {"name": "Policy Agent", "status": "Completed", "detail": "Checked amount, velocity, chargeback and device signals."},
            {"name": "Risk Analyst", "status": "Completed", "detail": "Combined evidence into a 0–100 risk score and action."},
        ],
    }
    return df, summary
