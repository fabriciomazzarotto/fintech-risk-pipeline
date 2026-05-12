"""
AWS Lambda — Fintech Fraud Scorer
Recebe uma transacao via API Gateway, aplica o modelo XGBoost e retorna o score.
Envia alerta SNS para risco high/critical.

Event format esperado:
{
  "transaction_id": "tx-123",
  "customer_id":    "c-456",
  "merchant_id":    "m-789",
  "amount":          500.0,
  "channel":        "mobile",
  "payment_method": "credit",
  "country":        "BR",
  "velocity": {
    "tx_count_1h": 3, "tx_count_24h": 5, "tx_count_7d": 12,
    "amount_sum_1h": 1200.0, "amount_sum_24h": 2000.0,
    "merchant_tx_count_24h": 8, "merchant_chargeback_rate": 0.12,
    "geo_distance_km": 0.0
  },
  "customer": {"credit_score": 650, "account_age_days": 180, "is_defaulted": false},
  "merchant":  {"risk_tier": "high"}
}
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any

import boto3
import numpy as np
import xgboost as xgb

# ─── Variaveis de ambiente (configuradas no setup_lambda.py) ──────────────────
S3_BUCKET        = os.environ["S3_BUCKET"]
SNS_TOPIC_ARN    = os.environ.get("SNS_TOPIC_ARN", "")
MODEL_S3_KEY     = os.environ.get("MODEL_S3_KEY",    "models/fraud_detector.json")
CONTRACT_S3_KEY  = os.environ.get("CONTRACT_S3_KEY", "models/feature_contract.json")

# ─── Cold start: carrega modelo e contrato uma unica vez ──────────────────────
# Em Lambda, variaveis de modulo persistem entre invocacoes no mesmo container.
# Download do S3 so acontece no primeiro cold start (~2-3s overhead).

_s3       = boto3.client("s3")
_sns      = boto3.client("sns") if SNS_TOPIC_ARN else None
_model    = None
_contract = None


def _load_artifacts() -> tuple:
    global _model, _contract
    if _model is None:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            _s3.download_fileobj(S3_BUCKET, MODEL_S3_KEY, f)
            tmp_path = f.name
        _model = xgb.XGBClassifier()
        _model.load_model(tmp_path)

    if _contract is None:
        resp      = _s3.get_object(Bucket=S3_BUCKET, Key=CONTRACT_S3_KEY)
        _contract = json.loads(resp["Body"].read())

    return _model, _contract


# ─── Feature engineering (sem Spark — logica escalar para Lambda) ─────────────

_CHANNEL_MAP        = {"mobile": 0, "web": 1, "atm": 2, "pos": 3}
_PAYMENT_MAP        = {"credit": 0, "debit": 1, "pix": 2}
_RISK_TIER_MAP      = {"low": 0, "medium": 1, "high": 2, "blacklisted": 3}


def _build_feature_vector(tx: dict, feature_names: list[str]) -> list[float]:
    """
    Monta o vetor de features na MESMA ordem que o modelo foi treinado.
    feature_names vem do feature_contract.json — contrato entre treino e inferencia.
    """
    vel  = tx.get("velocity", {})
    cust = tx.get("customer", {})
    merch = tx.get("merchant", {})

    raw: dict[str, float] = {
        # Numericas diretas
        "amount":                  float(tx.get("amount", 0)),
        "tx_count_1h":             float(vel.get("tx_count_1h", 0)),
        "tx_count_24h":            float(vel.get("tx_count_24h", 0)),
        "tx_count_7d":             float(vel.get("tx_count_7d", 0)),
        "amount_sum_1h":           float(vel.get("amount_sum_1h", 0)),
        "amount_sum_24h":          float(vel.get("amount_sum_24h", 0)),
        "merchant_tx_count_24h":   float(vel.get("merchant_tx_count_24h", 0)),
        "merchant_chargeback_rate": float(vel.get("merchant_chargeback_rate", 0)),
        "geo_distance_km":         float(vel.get("geo_distance_km", 0)),
        "credit_score":            float(cust.get("credit_score", 650)),
        "account_age_days":        float(cust.get("account_age_days", 365)),
        "is_defaulted_int":        float(1 if cust.get("is_defaulted") else 0),
        # One-hot: channel
        "channel_mobile": 1.0 if tx.get("channel") == "mobile" else 0.0,
        "channel_web":    1.0 if tx.get("channel") == "web"    else 0.0,
        "channel_atm":    1.0 if tx.get("channel") == "atm"    else 0.0,
        "channel_pos":    1.0 if tx.get("channel") == "pos"    else 0.0,
        # One-hot: payment_method
        "payment_method_credit": 1.0 if tx.get("payment_method") == "credit" else 0.0,
        "payment_method_debit":  1.0 if tx.get("payment_method") == "debit"  else 0.0,
        "payment_method_pix":    1.0 if tx.get("payment_method") == "pix"    else 0.0,
        # One-hot: merchant_risk_tier
        "merchant_risk_tier_low":         1.0 if merch.get("risk_tier") == "low"         else 0.0,
        "merchant_risk_tier_medium":      1.0 if merch.get("risk_tier") == "medium"      else 0.0,
        "merchant_risk_tier_high":        1.0 if merch.get("risk_tier") == "high"        else 0.0,
        "merchant_risk_tier_blacklisted": 1.0 if merch.get("risk_tier") == "blacklisted" else 0.0,
    }

    # Garante ordem identica ao treino — features ausentes recebem 0.0
    return [raw.get(f, 0.0) for f in feature_names]


def _get_risk_level(score: float, threshold: float) -> str:
    if score >= threshold + 0.30:  return "critical"
    if score >= threshold + 0.15:  return "high"
    if score >= threshold:         return "medium"
    return "low"


def _get_reasons(tx: dict, score: float) -> list[str]:
    reasons = []
    vel = tx.get("velocity", {})
    if float(tx.get("amount", 0)) > 3000:
        reasons.append("high_amount")
    if vel.get("tx_count_1h", 0) >= 3:
        reasons.append("velocity_1h")
    if vel.get("geo_distance_km", 0) > 5000:
        reasons.append("geo_anomaly")
    if tx.get("merchant", {}).get("risk_tier") in ("high", "blacklisted"):
        reasons.append("high_risk_merchant")
    if tx.get("customer", {}).get("is_defaulted"):
        reasons.append("customer_defaulted")
    return reasons


def _send_sns_alert(result: dict) -> None:
    if not _sns or not SNS_TOPIC_ARN:
        return
    _sns.publish(
        TopicArn=SNS_TOPIC_ARN,
        Subject=f"[FRAUDE {result['risk_level'].upper()}] tx={result['transaction_id']}",
        Message=json.dumps(result, indent=2),
        MessageAttributes={
            "risk_level": {"DataType": "String", "StringValue": result["risk_level"]},
            "fraud_score": {"DataType": "Number", "StringValue": str(result["fraud_score"])},
        },
    )


# ─── Handler ──────────────────────────────────────────────────────────────────

def lambda_handler(event: dict, context: Any) -> dict:
    # suporta evento direto OU body de API Gateway
    if "body" in event:
        tx = json.loads(event["body"]) if isinstance(event["body"], str) else event["body"]
    else:
        tx = event

    model, contract = _load_artifacts()
    feature_names   = contract["feature_names"]
    threshold       = contract["optimal_threshold"]

    features    = _build_feature_vector(tx, feature_names)
    X           = np.array([features], dtype=np.float32)
    fraud_proba = float(model.predict_proba(X)[0, 1])
    risk_level  = _get_risk_level(fraud_proba, threshold)

    result = {
        "transaction_id":  tx.get("transaction_id"),
        "customer_id":     tx.get("customer_id"),
        "fraud_score":     round(fraud_proba, 4),
        "is_fraud":        fraud_proba >= threshold,
        "risk_level":      risk_level,
        "threshold_used":  threshold,
        "reasons":         _get_reasons(tx, fraud_proba),
    }

    if risk_level in ("high", "critical"):
        _send_sns_alert(result)

    return {
        "statusCode": 200,
        "headers":    {"Content-Type": "application/json"},
        "body":       json.dumps(result),
    }
