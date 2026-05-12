from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ─────────────────────────────────────────────────────────────────────────────
# Cada funcao recebe DataFrames Silver ja carregados e retorna um DataFrame Gold.
# Gold e sempre sobrescrito (overwrite) — recomputado diariamente a partir da Silver.
# Nao ha MERGE no Gold: idempotencia e garantida pela natureza das agregacoes.
# ─────────────────────────────────────────────────────────────────────────────


# ── 1. fraud_metrics ──────────────────────────────────────────────────────────

def build_fraud_metrics(
    df_transactions: DataFrame,
    df_fraud_labels: DataFrame,
) -> DataFrame:
    """
    Metricas de fraude por dia / channel / country.
    Inclui: fraud_rate, chargeback_rate, detection_lag_hours, fraud_amount.
    """
    df = df_transactions.join(
        df_fraud_labels.select(
            "transaction_id",
            "is_fraud",
            "fraud_type",
            "detected_at",
        ),
        on="transaction_id",
        how="left",
    ).withColumn("is_fraud", F.coalesce(F.col("is_fraud"), F.lit(False)))

    return df.groupBy(
        F.to_date("timestamp").alias("data"),
        "channel",
        "country",
    ).agg(
        F.count("transaction_id").alias("total_transactions"),
        F.sum(F.col("is_fraud").cast("int")).alias("fraud_count"),
        F.round(
            F.sum(F.col("is_fraud").cast("int")) / F.count("transaction_id"), 6
        ).alias("fraud_rate"),
        F.round(
            F.avg(
                F.when(
                    F.col("detected_at").isNotNull(),
                    (F.unix_timestamp("detected_at") - F.unix_timestamp("timestamp")) / 3600,
                )
            ), 2
        ).alias("avg_detection_lag_hours"),
        F.sum(
            F.when(F.col("status") == "chargeback", 1).otherwise(0)
        ).alias("chargeback_count"),
        F.round(
            F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)) /
            F.count("transaction_id"), 6
        ).alias("chargeback_rate"),
        F.round(F.sum(F.col("amount").cast("double")), 2).alias("total_amount_brl"),
        F.round(
            F.sum(F.when(F.col("is_fraud"), F.col("amount").cast("double")).otherwise(0)), 2
        ).alias("fraud_amount_brl"),
    )


# ── 2. risk_scoring ───────────────────────────────────────────────────────────

def build_risk_scoring(
    df_customers: DataFrame,
    df_transactions: DataFrame,
    df_credit_events: DataFrame,
) -> DataFrame:
    """
    Score de risco 0-100 por customer. Quanto maior, mais arriscado.
    Componentes: historico de credito (40pts), inadimplencia (30pts),
                 velocidade recente (20pts), anomalia geo (10pts).
    risk_tier: low(0-25) / medium(26-50) / high(51-75) / critical(76-100).
    """
    # ── Features de transacoes mais recente por customer ─────────────────────
    w_last = Window.partitionBy("customer_id").orderBy(F.col("timestamp").desc())
    latest_tx = (
        df_transactions
        .withColumn("_rn", F.row_number().over(w_last))
        .filter(F.col("_rn") == 1)
        .select(
            "customer_id",
            F.coalesce(F.col("tx_count_24h"),  F.lit(0)).alias("tx_count_24h"),
            F.coalesce(F.col("tx_count_7d"),   F.lit(0)).alias("tx_count_7d"),
            F.col("geo_distance_km"),
            F.to_date("timestamp").alias("last_tx_date"),
        )
    )

    # ── Contagem de eventos negativos de credito ──────────────────────────────
    bad_events = (
        df_credit_events
        .filter(F.col("event_type").isin("delinquency", "default"))
        .groupBy("customer_id")
        .agg(F.count("*").alias("bad_event_count"))
    )

    # ── Composicao do score ───────────────────────────────────────────────────
    df = (
        df_customers
        .join(latest_tx,  on="customer_id", how="left")
        .join(bad_events, on="customer_id", how="left")
        .withColumn("bad_event_count", F.coalesce(F.col("bad_event_count"), F.lit(0)))
    )

    risk_credit   = F.least(F.lit(40.0),
                       F.greatest(F.lit(0.0),
                           (F.lit(850.0) - F.col("credit_score").cast("double")) / 550.0 * 40.0))
    risk_default  = F.when(F.col("is_defaulted"), F.lit(30.0)).otherwise(F.lit(0.0))
    risk_velocity = F.least(F.lit(20.0),
                       F.col("tx_count_24h").cast("double") / 10.0 * 20.0)
    risk_geo      = F.when(F.col("geo_distance_km") > 5000, F.lit(10.0)).otherwise(F.lit(0.0))

    total_score = F.least(
        F.lit(100.0),
        F.coalesce(risk_credit,   F.lit(20.0))  # fallback se credit_score null
        + risk_default + risk_velocity
        + F.coalesce(risk_geo, F.lit(0.0)),
    )

    risk_tier = (
        F.when(total_score <= 25, "low")
         .when(total_score <= 50, "medium")
         .when(total_score <= 75, "high")
         .otherwise("critical")
    )

    return df.select(
        "customer_id",
        F.round(total_score, 2).alias("risk_score"),
        risk_tier.alias("risk_tier"),
        F.col("credit_score"),
        F.col("is_defaulted"),
        F.col("tx_count_24h"),
        F.col("tx_count_7d"),
        F.col("bad_event_count"),
        F.col("last_tx_date"),
        F.current_date().alias("snapshot_date"),
    )


# ── 3. merchant_health ────────────────────────────────────────────────────────

def build_merchant_health(
    df_merchants: DataFrame,
    df_transactions: DataFrame,
    df_fraud_labels: DataFrame,
) -> DataFrame:
    """
    Saude do merchant: chargeback_rate atual, fraud_exposure, volume.
    Usado para decidir suspensao ou monitoramento de merchants.
    """
    df_tx_fraud = df_transactions.join(
        df_fraud_labels.select("transaction_id", "is_fraud"),
        on="transaction_id",
        how="left",
    ).withColumn("is_fraud", F.coalesce(F.col("is_fraud"), F.lit(False)))

    tx_metrics = df_tx_fraud.groupBy("merchant_id").agg(
        F.count("transaction_id").alias("total_transactions"),
        F.round(F.sum(F.col("amount").cast("double")), 2).alias("total_volume_brl"),
        F.round(F.avg(F.col("amount").cast("double")), 2).alias("avg_ticket_actual"),
        F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)).alias("chargeback_count"),
        F.round(
            F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)) /
            F.count("transaction_id"), 6
        ).alias("chargeback_rate_actual"),
        F.sum(F.col("is_fraud").cast("int")).alias("fraud_tx_count"),
        F.round(
            F.sum(F.when(F.col("is_fraud"), F.col("amount").cast("double")).otherwise(0)), 2
        ).alias("fraud_exposure_brl"),
    )

    return (
        df_merchants.select("merchant_id", "name", "category", "risk_tier", "chargeback_rate")
        .join(tx_metrics, on="merchant_id", how="left")
        .withColumn("snapshot_date", F.current_date())
    )


# ── 4. customer_risk ──────────────────────────────────────────────────────────

def build_customer_risk(
    df_customers: DataFrame,
    df_transactions: DataFrame,
    df_credit_events: DataFrame,
) -> DataFrame:
    """
    RFM adaptado para fintech: recency, frequency, monetary + indicadores de credito.
    Base para segmentacao e campanhas de colecao.
    """
    # ── RFM ──────────────────────────────────────────────────────────────────
    today = F.current_date()
    rfm = df_transactions.groupBy("customer_id").agg(
        F.datediff(today, F.max(F.to_date("timestamp"))).alias("recency_days"),
        F.count("transaction_id").alias("frequency_tx"),
        F.round(F.sum(F.col("amount").cast("double")), 2).alias("total_spend_brl"),
        F.round(F.avg(F.col("amount").cast("double")), 2).alias("avg_ticket"),
    )

    # ── Ultima pontuacao de credito (credit_events podem ter historico) ───────
    w_credit = Window.partitionBy("customer_id").orderBy(F.col("timestamp").desc())
    latest_credit = (
        df_credit_events
        .withColumn("_rn", F.row_number().over(w_credit))
        .filter(F.col("_rn") == 1)
        .select(
            "customer_id",
            F.col("event_type").alias("last_credit_event"),
            F.col("days_late").alias("last_days_late"),
        )
    )

    return (
        df_customers.select(
            "customer_id", "credit_score", "income_bracket",
            "account_age_days", "is_defaulted",
        )
        .join(rfm,           on="customer_id", how="left")
        .join(latest_credit, on="customer_id", how="left")
        .withColumn("snapshot_date", F.current_date())
    )


# ── 5. portfolio_overview ─────────────────────────────────────────────────────

def build_portfolio_overview(
    df_transactions: DataFrame,
    df_customers: DataFrame,
) -> DataFrame:
    """
    Visao diaria do portfolio: GMV, taxas de aprovacao/declinio, inadimplencia.
    Alimenta o dm_credit_portfolio no Diamond (C-level).
    """
    # ── Metricas diarias de transacoes ────────────────────────────────────────
    daily_tx = df_transactions.groupBy(
        F.to_date("timestamp").alias("data")
    ).agg(
        F.count("transaction_id").alias("total_transactions"),
        F.round(
            F.sum(F.when(F.col("status") == "approved", 1).otherwise(0)) /
            F.count("transaction_id"), 4
        ).alias("approval_rate"),
        F.round(
            F.sum(F.when(F.col("status") == "declined", 1).otherwise(0)) /
            F.count("transaction_id"), 4
        ).alias("decline_rate"),
        F.round(
            F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)) /
            F.count("transaction_id"), 4
        ).alias("chargeback_rate"),
        F.round(
            F.sum(F.when(F.col("status") == "approved", F.col("amount").cast("double")).otherwise(0)), 2
        ).alias("gmv_brl"),
        F.countDistinct("customer_id").alias("active_customers"),
    )

    # ── Snapshot de inadimplencia (snapshot do dia, nao diario historico) ─────
    default_snapshot = df_customers.agg(
        F.count("customer_id").alias("total_customers"),
        F.sum(F.col("is_defaulted").cast("int")).alias("defaulted_customers"),
        F.round(
            F.sum(F.col("is_defaulted").cast("int")) / F.count("customer_id"), 6
        ).alias("default_rate"),
    ).withColumn("data", F.current_date())

    return daily_tx.join(default_snapshot, on="data", how="left")


# ── 6. collection_performance ─────────────────────────────────────────────────

def build_collection_performance(
    df_credit_events: DataFrame,
    df_customers: DataFrame,
) -> DataFrame:
    """
    Performance de cobranca: recovery_rate, avg_days_to_recovery, cohort_default_rate.
    Metrica chave para o time de Collections e para provisioning BACEN.
    """
    # ── Defaults e recoveries por customer ────────────────────────────────────
    defaults = (
        df_credit_events.filter(F.col("event_type") == "default")
        .groupBy("customer_id")
        .agg(
            F.count("*").alias("default_count"),
            F.round(F.sum("amount"), 2).alias("total_default_amount"),
            F.min("timestamp").alias("first_default_at"),
        )
    )

    recoveries = (
        df_credit_events.filter(F.col("event_type") == "recovery")
        .groupBy("customer_id")
        .agg(
            F.count("*").alias("recovery_count"),
            F.round(F.sum("amount"), 2).alias("total_recovered_amount"),
            F.min("timestamp").alias("first_recovery_at"),
        )
    )

    df = (
        defaults
        .join(recoveries, on="customer_id", how="left")
        .withColumn("recovery_count",        F.coalesce(F.col("recovery_count"),        F.lit(0)))
        .withColumn("total_recovered_amount", F.coalesce(F.col("total_recovered_amount"), F.lit(0.0)))
        .withColumn(
            "recovery_rate",
            F.round(F.col("recovery_count") / F.col("default_count"), 4),
        )
        .withColumn(
            "days_to_recovery",
            F.when(
                F.col("first_recovery_at").isNotNull(),
                F.datediff(F.col("first_recovery_at"), F.col("first_default_at")),
            ),
        )
    )

    # ── Coorte de inadimplencia por income_bracket ────────────────────────────
    cohort = (
        df_customers.select("customer_id", "income_bracket", "is_defaulted")
        .groupBy("income_bracket")
        .agg(
            F.count("customer_id").alias("cohort_size"),
            F.round(
                F.sum(F.col("is_defaulted").cast("int")) / F.count("customer_id"), 4
            ).alias("cohort_default_rate"),
        )
    )

    return (
        df.join(df_customers.select("customer_id", "income_bracket"), on="customer_id", how="left")
        .join(cohort, on="income_bracket", how="left")
        .withColumn("snapshot_date", F.current_date())
    )
