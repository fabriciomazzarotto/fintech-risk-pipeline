"""
Glue 4.0 — Gold Job
Le da Silver, produz as 6 tabelas Gold em Delta.
Broadcast join para customers e merchants (dimensoes pequenas).
"""
import sys

from awsglue.context import GlueContext
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F
from pyspark.sql.window import Window

args = getResolvedOptions(sys.argv, ["S3_BUCKET"])
S3_BUCKET = args["S3_BUCKET"]

SILVER_PATH = f"s3a://{S3_BUCKET}/silver"
GOLD_PATH   = f"s3a://{S3_BUCKET}/gold"

sc           = SparkContext()
glue_context = GlueContext(sc)
spark        = glue_context.spark_session
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.shuffle.partitions", "200")


def read(table): return spark.read.format("delta").load(f"{SILVER_PATH}/{table}")
def write(df, table):
    path = f"{GOLD_PATH}/{table}"
    df.write.format("delta").mode("overwrite").option("overwriteSchema","true").save(path)
    print(f"[gold] {table:30s} → {df.count():>8,} registros")


# ─── Carrega Silver (broadcast das dimensoes) ─────────────────────────────────
df_tx      = read("transactions").cache()
df_cust    = read("customers").cache()
df_merch   = read("merchants").cache()
df_fraud   = read("fraud_labels").cache()
df_credit  = read("credit_events").cache()

# ── fraud_metrics ─────────────────────────────────────────────────────────────
df_fm = (
    df_tx.join(df_fraud.select("transaction_id","is_fraud","fraud_type","detected_at"), "transaction_id", "left")
    .withColumn("is_fraud", F.coalesce(F.col("is_fraud"), F.lit(False)))
    .groupBy(F.to_date("timestamp").alias("data"), "channel", "country")
    .agg(
        F.count("transaction_id").alias("total_transactions"),
        F.sum(F.col("is_fraud").cast("int")).alias("fraud_count"),
        F.round(F.sum(F.col("is_fraud").cast("int")) / F.count("transaction_id"), 6).alias("fraud_rate"),
        F.round(F.avg(F.when(F.col("detected_at").isNotNull(),
            (F.unix_timestamp("detected_at") - F.unix_timestamp("timestamp")) / 3600)), 2).alias("avg_detection_lag_hours"),
        F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)).alias("chargeback_count"),
        F.round(F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)) / F.count("transaction_id"), 6).alias("chargeback_rate"),
        F.round(F.sum(F.col("amount").cast("double")), 2).alias("total_amount_brl"),
        F.round(F.sum(F.when(F.col("is_fraud"), F.col("amount").cast("double")).otherwise(0)), 2).alias("fraud_amount_brl"),
    )
)
write(df_fm, "fraud_metrics")

# ── risk_scoring ──────────────────────────────────────────────────────────────
w_last  = Window.partitionBy("customer_id").orderBy(F.col("timestamp").desc())
latest  = (df_tx.withColumn("_rn", F.row_number().over(w_last)).filter(F.col("_rn") == 1)
           .select("customer_id", F.coalesce("tx_count_24h", F.lit(0)).alias("tx_count_24h"),
                   F.coalesce("tx_count_7d", F.lit(0)).alias("tx_count_7d"), "geo_distance_km",
                   F.to_date("timestamp").alias("last_tx_date")))
bad_ev  = (df_credit.filter(F.col("event_type").isin("delinquency","default"))
           .groupBy("customer_id").agg(F.count("*").alias("bad_event_count")))
df_rs = (
    df_cust.join(latest, "customer_id", "left").join(bad_ev, "customer_id", "left")
    .withColumn("bad_event_count", F.coalesce(F.col("bad_event_count"), F.lit(0)))
)
risk_credit   = F.least(F.lit(40.0), F.greatest(F.lit(0.0), (F.lit(850.0) - F.col("credit_score").cast("double")) / 550.0 * 40.0))
risk_default  = F.when(F.col("is_defaulted"), F.lit(30.0)).otherwise(F.lit(0.0))
risk_velocity = F.least(F.lit(20.0), F.col("tx_count_24h").cast("double") / 10.0 * 20.0)
risk_geo      = F.when(F.col("geo_distance_km") > 5000, F.lit(10.0)).otherwise(F.lit(0.0))
total_score   = F.least(F.lit(100.0), F.coalesce(risk_credit, F.lit(20.0)) + risk_default + risk_velocity + F.coalesce(risk_geo, F.lit(0.0)))
write(
    df_rs.select("customer_id", F.round(total_score, 2).alias("risk_score"),
        F.when(total_score <= 25,"low").when(total_score <= 50,"medium").when(total_score <= 75,"high").otherwise("critical").alias("risk_tier"),
        "credit_score", "is_defaulted", "tx_count_24h", "tx_count_7d", "bad_event_count", "last_tx_date",
        F.current_date().alias("snapshot_date")),
    "risk_scoring"
)

# ── merchant_health ───────────────────────────────────────────────────────────
tx_fraud = df_tx.join(df_fraud.select("transaction_id","is_fraud"), "transaction_id", "left").withColumn("is_fraud", F.coalesce(F.col("is_fraud"), F.lit(False)))
tx_met = tx_fraud.groupBy("merchant_id").agg(
    F.count("transaction_id").alias("total_transactions"),
    F.round(F.sum(F.col("amount").cast("double")), 2).alias("total_volume_brl"),
    F.round(F.avg(F.col("amount").cast("double")), 2).alias("avg_ticket_actual"),
    F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)).alias("chargeback_count"),
    F.round(F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)) / F.count("transaction_id"), 6).alias("chargeback_rate_actual"),
    F.sum(F.col("is_fraud").cast("int")).alias("fraud_tx_count"),
    F.round(F.sum(F.when(F.col("is_fraud"), F.col("amount").cast("double")).otherwise(0)), 2).alias("fraud_exposure_brl"),
)
write(df_merch.select("merchant_id","name","category","risk_tier","chargeback_rate").join(tx_met, "merchant_id", "left").withColumn("snapshot_date", F.current_date()), "merchant_health")

# ── customer_risk ─────────────────────────────────────────────────────────────
today = F.current_date()
rfm = df_tx.groupBy("customer_id").agg(
    F.datediff(today, F.max(F.to_date("timestamp"))).alias("recency_days"),
    F.count("transaction_id").alias("frequency_tx"),
    F.round(F.sum(F.col("amount").cast("double")), 2).alias("total_spend_brl"),
    F.round(F.avg(F.col("amount").cast("double")), 2).alias("avg_ticket"),
)
w_cr = Window.partitionBy("customer_id").orderBy(F.col("timestamp").desc())
last_ev = (df_credit.withColumn("_rn", F.row_number().over(w_cr)).filter(F.col("_rn") == 1)
           .select("customer_id", F.col("event_type").alias("last_credit_event"), F.col("days_late").alias("last_days_late")))
write(
    df_cust.select("customer_id","credit_score","income_bracket","account_age_days","is_defaulted")
    .join(rfm, "customer_id", "left").join(last_ev, "customer_id", "left")
    .withColumn("snapshot_date", F.current_date()),
    "customer_risk"
)

# ── portfolio_overview ────────────────────────────────────────────────────────
daily = df_tx.groupBy(F.to_date("timestamp").alias("data")).agg(
    F.count("transaction_id").alias("total_transactions"),
    F.round(F.sum(F.when(F.col("status") == "approved", 1).otherwise(0)) / F.count("transaction_id"), 4).alias("approval_rate"),
    F.round(F.sum(F.when(F.col("status") == "declined", 1).otherwise(0)) / F.count("transaction_id"), 4).alias("decline_rate"),
    F.round(F.sum(F.when(F.col("status") == "chargeback", 1).otherwise(0)) / F.count("transaction_id"), 4).alias("chargeback_rate"),
    F.round(F.sum(F.when(F.col("status") == "approved", F.col("amount").cast("double")).otherwise(0)), 2).alias("gmv_brl"),
    F.countDistinct("customer_id").alias("active_customers"),
)
snap = df_cust.agg(F.count("customer_id").alias("total_customers"),
    F.sum(F.col("is_defaulted").cast("int")).alias("defaulted_customers"),
    F.round(F.sum(F.col("is_defaulted").cast("int")) / F.count("customer_id"), 6).alias("default_rate")
).withColumn("data", F.current_date())
write(daily.join(snap, "data", "left"), "portfolio_overview")

# ── collection_performance ────────────────────────────────────────────────────
defs = df_credit.filter(F.col("event_type") == "default").groupBy("customer_id").agg(
    F.count("*").alias("default_count"), F.round(F.sum("amount"), 2).alias("total_default_amount"),
    F.min("timestamp").alias("first_default_at"))
recs = df_credit.filter(F.col("event_type") == "recovery").groupBy("customer_id").agg(
    F.count("*").alias("recovery_count"), F.round(F.sum("amount"), 2).alias("total_recovered_amount"),
    F.min("timestamp").alias("first_recovery_at"))
df_col = (defs.join(recs, "customer_id", "left")
    .withColumn("recovery_count", F.coalesce("recovery_count", F.lit(0)))
    .withColumn("recovery_rate",  F.round(F.col("recovery_count") / F.col("default_count"), 4))
    .withColumn("days_to_recovery", F.when(F.col("first_recovery_at").isNotNull(), F.datediff("first_recovery_at","first_default_at"))))
cohort = df_cust.groupBy("income_bracket").agg(
    F.count("customer_id").alias("cohort_size"),
    F.round(F.sum(F.col("is_defaulted").cast("int")) / F.count("customer_id"), 4).alias("cohort_default_rate"))
write(
    df_col.join(df_cust.select("customer_id","income_bracket"), "customer_id", "left")
    .join(cohort, "income_bracket", "left").withColumn("snapshot_date", F.current_date()),
    "collection_performance"
)

for df in (df_tx, df_cust, df_merch, df_fraud, df_credit):
    df.unpersist()

print("[gold] Concluido — 6 tabelas escritas.")
