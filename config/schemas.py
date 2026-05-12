from __future__ import annotations

from pyspark.sql.types import (
    BooleanType,
    DecimalType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# ─── transactions ─────────────────────────────────────────────────────────────
# Tabela central do pipeline — ~10M registros/mes
# amount em DecimalType(12,2): precisao financeira exata na ingestao
# Para ML features (Fase 4+) sera convertido para DoubleType

TRANSACTION_SCHEMA = StructType([
    StructField("transaction_id",  StringType(),       nullable=False),
    StructField("customer_id",     StringType(),       nullable=False),
    StructField("merchant_id",     StringType(),       nullable=False),
    StructField("amount",          DecimalType(12, 2), nullable=False),
    StructField("timestamp",       TimestampType(),    nullable=False),
    StructField("channel",         StringType(),       nullable=False),  # mobile/web/atm/pos
    StructField("payment_method",  StringType(),       nullable=False),  # credit/debit/pix
    StructField("status",          StringType(),       nullable=False),  # approved/declined/reversed/chargeback
    StructField("country",         StringType(),       nullable=True),
])

# ─── customers ────────────────────────────────────────────────────────────────
# Dimensao pequena (~1M) — candidata a broadcast join na Silver/Gold

CUSTOMER_SCHEMA = StructType([
    StructField("customer_id",      StringType(),  nullable=False),
    StructField("age",              IntegerType(), nullable=True),
    StructField("credit_score",     IntegerType(), nullable=True),   # 300-850
    StructField("income_bracket",   StringType(),  nullable=True),
    StructField("account_age_days", IntegerType(), nullable=True),
    StructField("country",          StringType(),  nullable=True),
    StructField("state",            StringType(),  nullable=True),
    StructField("is_defaulted",     BooleanType(), nullable=False),
])

# ─── merchants ────────────────────────────────────────────────────────────────
# Dimensao pequena (~200K) — candidata a broadcast join na Silver/Gold

MERCHANT_SCHEMA = StructType([
    StructField("merchant_id",      StringType(),  nullable=False),
    StructField("name",             StringType(),  nullable=True),
    StructField("category",         StringType(),  nullable=True),   # MCC code
    StructField("country",          StringType(),  nullable=True),
    StructField("risk_tier",        StringType(),  nullable=False),  # low/medium/high/blacklisted
    StructField("avg_ticket",       DoubleType(),  nullable=True),
    StructField("chargeback_rate",  DoubleType(),  nullable=True),
])

# ─── fraud_labels ─────────────────────────────────────────────────────────────
# Ground truth de fraude — ~2% das transacoes (intencional no gerador)
# confirmed_at pode ser NULL quando fraude ainda nao confirmada

FRAUD_LABEL_SCHEMA = StructType([
    StructField("transaction_id", StringType(),   nullable=False),
    StructField("is_fraud",       BooleanType(),  nullable=False),
    StructField("fraud_type",     StringType(),   nullable=True),   # card_not_present/account_takeover/...
    StructField("detected_at",    TimestampType(), nullable=True),
    StructField("confirmed_at",   TimestampType(), nullable=True),
])

# ─── credit_events ────────────────────────────────────────────────────────────
# Historico de credito — base para risk_scoring e collection_performance

CREDIT_EVENT_SCHEMA = StructType([
    StructField("event_id",    StringType(),   nullable=False),
    StructField("customer_id", StringType(),   nullable=False),
    StructField("event_type",  StringType(),   nullable=False),  # payment_on_time/late_payment/delinquency/default/recovery
    StructField("amount",      DoubleType(),   nullable=True),
    StructField("days_late",   IntegerType(),  nullable=True),
    StructField("timestamp",   TimestampType(), nullable=False),
])

# ─── risk_alerts ──────────────────────────────────────────────────────────────
# Alertas gerados pelo pipeline — alimenta SNS na Fase 10

RISK_ALERT_SCHEMA = StructType([
    StructField("alert_id",       StringType(),   nullable=False),
    StructField("customer_id",    StringType(),   nullable=False),
    StructField("transaction_id", StringType(),   nullable=True),
    StructField("alert_type",     StringType(),   nullable=False),  # velocity/geo_anomaly/device_change/high_amount
    StructField("severity",       StringType(),   nullable=False),  # low/medium/high/critical
    StructField("timestamp",      TimestampType(), nullable=False),
    StructField("resolved",       BooleanType(),  nullable=False),
])

# ─── Lookup dict ──────────────────────────────────────────────────────────────
# Usado em testes e no Bronze para enforcar schema na leitura

ALL_SCHEMAS: dict[str, StructType] = {
    "transactions":  TRANSACTION_SCHEMA,
    "customers":     CUSTOMER_SCHEMA,
    "merchants":     MERCHANT_SCHEMA,
    "fraud_labels":  FRAUD_LABEL_SCHEMA,
    "credit_events": CREDIT_EVENT_SCHEMA,
    "risk_alerts":   RISK_ALERT_SCHEMA,
}
