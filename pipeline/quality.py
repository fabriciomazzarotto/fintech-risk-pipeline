from __future__ import annotations

from datetime import datetime, timezone

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config.settings import (
    MAX_CREDIT_SCORE,
    MAX_REJECTION_RATE,
    MIN_CREDIT_SCORE,
    VALID_ALERT_TYPES,
    VALID_CHANNELS,
    VALID_EVENT_TYPES,
    VALID_PAYMENT_METHODS,
    VALID_RISK_TIERS,
    VALID_SEVERITIES,
    VALID_STATUSES,
    get_path,
)

# ─── Regras de rejeicao por tabela ────────────────────────────────────────────
# Cada funcao retorna uma Column do tipo StringType:
#   - NULL  → registro valido
#   - valor → motivo da rejeicao (vai para DLQ)
# Usamos when/otherwise em cascata: o PRIMEIRO motivo encontrado vence.


def _rejection_reason_transactions(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "_rejection_reason",
        F.when(F.col("transaction_id").isNull(), "null_transaction_id")
         .when(F.col("customer_id").isNull(), "null_customer_id")
         .when(F.col("merchant_id").isNull(), "null_merchant_id")
         .when(F.col("timestamp").isNull(), "null_timestamp")
         .when(F.col("amount").isNull() | (F.col("amount").cast("double") <= 0), "invalid_amount")
         .when(~F.col("status").isin(VALID_STATUSES), "invalid_status")
         .when(~F.col("channel").isin(VALID_CHANNELS), "invalid_channel")
         .when(~F.col("payment_method").isin(VALID_PAYMENT_METHODS), "invalid_payment_method")
         .otherwise(None),
    )


def _rejection_reason_customers(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "_rejection_reason",
        F.when(F.col("customer_id").isNull(), "null_customer_id")
         .when(
             F.col("credit_score").isNotNull() & (
                 (F.col("credit_score") < MIN_CREDIT_SCORE) |
                 (F.col("credit_score") > MAX_CREDIT_SCORE)
             ),
             "invalid_credit_score",
         )
         .when(
             F.col("age").isNotNull() & ((F.col("age") < 18) | (F.col("age") > 120)),
             "invalid_age",
         )
         .otherwise(None),
    )


def _rejection_reason_merchants(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "_rejection_reason",
        F.when(F.col("merchant_id").isNull(), "null_merchant_id")
         .when(~F.col("risk_tier").isin(VALID_RISK_TIERS), "invalid_risk_tier")
         .when(
             F.col("chargeback_rate").isNotNull() & (
                 (F.col("chargeback_rate") < 0) | (F.col("chargeback_rate") > 1)
             ),
             "invalid_chargeback_rate",
         )
         .otherwise(None),
    )


def _rejection_reason_fraud_labels(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "_rejection_reason",
        F.when(F.col("transaction_id").isNull(), "null_transaction_id")
         .when(F.col("is_fraud").isNull(), "null_is_fraud")
         .otherwise(None),
    )


def _rejection_reason_credit_events(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "_rejection_reason",
        F.when(F.col("event_id").isNull(), "null_event_id")
         .when(F.col("customer_id").isNull(), "null_customer_id")
         .when(F.col("timestamp").isNull(), "null_timestamp")
         .when(~F.col("event_type").isin(VALID_EVENT_TYPES), "invalid_event_type")
         .when(
             F.col("days_late").isNotNull() & (F.col("days_late") < 0),
             "invalid_days_late",
         )
         .otherwise(None),
    )


def _rejection_reason_risk_alerts(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "_rejection_reason",
        F.when(F.col("alert_id").isNull(), "null_alert_id")
         .when(F.col("customer_id").isNull(), "null_customer_id")
         .when(F.col("timestamp").isNull(), "null_timestamp")
         .when(~F.col("alert_type").isin(VALID_ALERT_TYPES), "invalid_alert_type")
         .when(~F.col("severity").isin(VALID_SEVERITIES), "invalid_severity")
         .otherwise(None),
    )


_RULE_FNS = {
    "transactions":  _rejection_reason_transactions,
    "customers":     _rejection_reason_customers,
    "merchants":     _rejection_reason_merchants,
    "fraud_labels":  _rejection_reason_fraud_labels,
    "credit_events": _rejection_reason_credit_events,
    "risk_alerts":   _rejection_reason_risk_alerts,
}


# ─── Split clean / rejected ───────────────────────────────────────────────────

def validate_table(df: DataFrame, table: str) -> tuple[DataFrame, DataFrame]:
    """
    Aplica regras de qualidade e separa registros validos dos rejeitados.
    Retorna (df_clean, df_rejected).
    """
    rule_fn = _RULE_FNS[table]
    df_with_reason = rule_fn(df)

    df_rejected = df_with_reason.filter(F.col("_rejection_reason").isNotNull())
    df_clean    = df_with_reason.filter(F.col("_rejection_reason").isNull()) \
                                .drop("_rejection_reason")

    return df_clean, df_rejected


# ─── DLQ ──────────────────────────────────────────────────────────────────────

def write_dlq(df_rejected: DataFrame, table: str, use_s3: bool = False) -> None:
    """Persiste registros rejeitados na DLQ com metadados de auditoria."""
    if df_rejected.isEmpty():
        return

    dlq_path = get_path(f"dlq_{table}", "silver", use_s3=use_s3)

    df_rejected \
        .withColumn("_rejected_at", F.lit(datetime.now(tz=timezone.utc).isoformat()).cast("timestamp")) \
        .withColumn("_source_table", F.lit(table)) \
        .write.format("delta").mode("append").save(dlq_path)


# ─── Validacao de taxa de rejeicao ────────────────────────────────────────────

def check_rejection_rate(n_total: int, n_rejected: int, table: str) -> None:
    """
    Lanca ValueError se a taxa de rejeicao superar MAX_REJECTION_RATE.
    Protege contra bugs no gerador ou corrupcao inesperada de dados.
    """
    if n_total == 0:
        return
    rate = n_rejected / n_total
    if rate > MAX_REJECTION_RATE:
        raise ValueError(
            f"[{table}] Taxa de rejeicao {rate:.1%} excede limite de "
            f"{MAX_REJECTION_RATE:.0%} ({n_rejected}/{n_total} registros)"
        )
    print(f"  [{table:20s}] qualidade OK — rejeicao: {rate:.2%} ({n_rejected}/{n_total})")
