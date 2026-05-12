from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import ML_RANDOM_STATE, ML_TEST_SIZE, get_path

# ─── Contrato de features ─────────────────────────────────────────────────────
# Lista canonica — a MESMA usada no training e no Lambda scorer (Fase 10).
# Qualquer alteracao aqui deve ser versionada junto ao modelo no MLflow.

NUMERIC_FEATURES: list[str] = [
    "amount",
    "tx_count_1h",
    "tx_count_24h",
    "tx_count_7d",
    "amount_sum_1h",
    "amount_sum_24h",
    "merchant_tx_count_24h",
    "merchant_chargeback_rate",
    "geo_distance_km",
    "credit_score",
    "account_age_days",
    "is_defaulted_int",       # bool convertido para 0/1
]

CATEGORICAL_FEATURES: list[str] = [
    "channel",
    "payment_method",
    "merchant_risk_tier",
]

LABEL_COL = "is_fraud"


# ─── Carregamento e preparacao ────────────────────────────────────────────────

def load_feature_dataframe(
    use_s3: bool = False,
    sample_fraction: float = 1.0,
) -> pd.DataFrame:
    """
    Le Silver via Spark, faz join com fraud_labels e retorna pandas DataFrame.
    sample_fraction < 1.0 para escala prod (10M+ registros).
    """
    from pyspark.sql import functions as F

    from pipeline.delta_utils import get_spark_session

    spark = get_spark_session()

    df_tx = spark.read.format("delta").load(get_path("transactions", "silver", use_s3=use_s3))
    df_labels = spark.read.format("delta").load(get_path("fraud_labels", "silver", use_s3=use_s3))
    df_customers = spark.read.format("delta").load(get_path("customers", "silver", use_s3=use_s3))

    # fraud_labels: left join — transacoes sem label = nao-fraude
    df = df_tx.join(
        df_labels.select("transaction_id", F.col("is_fraud")),
        on="transaction_id",
        how="left",
    ).withColumn(LABEL_COL, F.coalesce(F.col(LABEL_COL), F.lit(False)))

    # Enriquece com atributos do customer
    df = df.join(
        df_customers.select("customer_id", "credit_score", "account_age_days", "is_defaulted"),
        on="customer_id",
        how="left",
    )

    # Seleciona colunas necessarias antes de ir para pandas
    cols = (
        ["transaction_id", LABEL_COL]
        + [c for c in NUMERIC_FEATURES if c != "is_defaulted_int"]
        + CATEGORICAL_FEATURES
        + ["is_defaulted"]
    )
    existing = [c for c in cols if c in df.columns]
    df = df.select(existing)

    if sample_fraction < 1.0:
        df = df.sample(fraction=sample_fraction, seed=ML_RANDOM_STATE)

    return df.toPandas()


def preprocess(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Prepara pandas DataFrame para XGBoost:
      - converte bool → int
      - imputa nulls
      - one-hot encode categoricals
    Retorna (X, y, feature_names).
    """
    df = df.copy()

    # ── Label ─────────────────────────────────────────────────────────────────
    y = df[LABEL_COL].astype(int).values
    df = df.drop(columns=[LABEL_COL, "transaction_id"], errors="ignore")

    # ── Bool → int ────────────────────────────────────────────────────────────
    if "is_defaulted" in df.columns:
        df["is_defaulted_int"] = df["is_defaulted"].astype(int)
        df = df.drop(columns=["is_defaulted"])

    # ── Imputacao de nulls ────────────────────────────────────────────────────
    # geo_distance_km: NULL = primeira transacao do customer → sem deslocamento
    df["geo_distance_km"] = df["geo_distance_km"].fillna(0.0)

    # credit_score: NULL → mediana (cliente sem historico)
    if df["credit_score"].isnull().any():
        df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

    # Demais numericas: NULL → 0
    for col in NUMERIC_FEATURES:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(0.0)

    # ── One-hot encode categoricals ───────────────────────────────────────────
    # XGBoost suporta categoricos nativamente, mas one-hot e mais portatil
    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=False, dtype=int)

    feature_names = df.columns.tolist()
    X = df.values.astype(np.float32)

    return X, y, feature_names


def build_train_test_split(
    use_s3: bool = False,
    sample_fraction: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Pipeline completo: carrega → preprocessa → split."""
    df = load_feature_dataframe(use_s3=use_s3, sample_fraction=sample_fraction)
    X, y, feature_names = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ML_TEST_SIZE,
        random_state=ML_RANDOM_STATE,
        stratify=y,   # preserva proporcao de fraudes em train e test
    )

    fraud_pct = y.mean() * 100
    print(f"  Dataset: {len(y):,} registros | fraudes: {fraud_pct:.2f}% | features: {len(feature_names)}")
    print(f"  Train: {len(y_train):,} | Test: {len(y_test):,}")

    return X_train, X_test, y_train, y_test, feature_names
