"""
Glue 4.0 — Silver Job
Aplica qualidade + velocity features + geo_distance inline.
Escreve em Delta com overwrite (sem MERGE — evita falha com duplicatas do Bronze diario).
"""
import sys

from awsglue.context import GlueContext
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.window import Window

args = getResolvedOptions(sys.argv, ["S3_BUCKET"])
S3_BUCKET = args["S3_BUCKET"]

BRONZE_PATH = f"s3a://{S3_BUCKET}/bronze"
SILVER_PATH = f"s3a://{S3_BUCKET}/silver"

sc           = SparkContext()
glue_context = GlueContext(sc)
spark        = glue_context.spark_session
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.shuffle.partitions", "200")

MAX_REJECTION_RATE = 0.30

VALID_STATUSES        = {"approved", "declined", "reversed", "chargeback"}
VALID_CHANNELS        = {"mobile", "web", "atm", "pos"}
VALID_PAYMENT_METHODS = {"credit", "debit", "pix"}
VALID_RISK_TIERS      = {"low", "medium", "high", "blacklisted"}


# ─── Qualidade inline ─────────────────────────────────────────────────────────

def apply_quality_transactions(df: DataFrame):
    df = df.withColumn(
        "_rejection_reason",
        F.when(F.col("transaction_id").isNull(), "null_transaction_id")
         .when(F.col("amount").cast("double") <= 0, "invalid_amount")
         .when(~F.col("status").isin(VALID_STATUSES), "invalid_status")
         .when(~F.col("channel").isin(VALID_CHANNELS), "invalid_channel")
         .when(~F.col("payment_method").isin(VALID_PAYMENT_METHODS), "invalid_payment_method")
         .otherwise(None),
    )
    clean    = df.filter(F.col("_rejection_reason").isNull()).drop("_rejection_reason")
    rejected = df.filter(F.col("_rejection_reason").isNotNull())
    return clean, rejected


# ─── Velocity features inline ─────────────────────────────────────────────────

_1H  = 3_600
_24H = 86_400
_7D  = 604_800

COUNTRY_LAT = {"BR": -14.235, "US": 37.09, "AR": -38.416, "CL": -35.675, "MX": 23.634, "CO": 4.571, "PE": -9.19}
COUNTRY_LON = {"BR": -51.925, "US": -95.71, "AR": -63.616, "CL": -71.543, "MX": -102.55, "CO": -74.297, "PE": -75.015}

def _lat(col):
    e = F.lit(0.0)
    for k, v in COUNTRY_LAT.items():
        e = F.when(col == k, F.lit(v)).otherwise(e)
    return e

def _lon(col):
    e = F.lit(0.0)
    for k, v in COUNTRY_LON.items():
        e = F.when(col == k, F.lit(v)).otherwise(e)
    return e

def _haversine(lat1, lon1, lat2, lon2):
    dlat = F.radians(lat2 - lat1)
    dlon = F.radians(lon2 - lon1)
    a = F.pow(F.sin(dlat / 2), 2) + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.pow(F.sin(dlon / 2), 2)
    return F.lit(6371.0) * 2 * F.asin(F.sqrt(F.least(F.lit(1.0), a)))


def add_features(df: DataFrame, df_merchants: DataFrame) -> DataFrame:
    ts = F.col("timestamp").cast("long")

    w_c1h  = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-_1H,  -1)
    w_c24h = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-_24H, -1)
    w_c7d  = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-_7D,  -1)
    w_m24h = Window.partitionBy("merchant_id").orderBy(ts).rangeBetween(-_24H, -1)
    w_geo  = Window.partitionBy("customer_id").orderBy("timestamp")

    amt = F.col("amount").cast("double")

    df = (
        df
        .withColumn("tx_count_1h",          F.count("transaction_id").over(w_c1h))
        .withColumn("tx_count_24h",         F.count("transaction_id").over(w_c24h))
        .withColumn("tx_count_7d",          F.count("transaction_id").over(w_c7d))
        .withColumn("amount_sum_1h",        F.coalesce(F.sum(amt).over(w_c1h),  F.lit(0.0)))
        .withColumn("amount_sum_24h",       F.coalesce(F.sum(amt).over(w_c24h), F.lit(0.0)))
        .withColumn("merchant_tx_count_24h", F.count("transaction_id").over(w_m24h))
        .withColumn("geo_distance_km",
            F.when(F.lag("country").over(w_geo).isNull(), F.lit(None).cast("double"))
             .otherwise(_haversine(
                 _lat(F.lag("country").over(w_geo)), _lon(F.lag("country").over(w_geo)),
                 _lat(F.col("country")),             _lon(F.col("country")),
             ))
        )
    )

    merchant_feats = df_merchants.select(
        "merchant_id",
        F.col("chargeback_rate").alias("merchant_chargeback_rate"),
        F.col("risk_tier").alias("merchant_risk_tier"),
    )
    return df.join(F.broadcast(merchant_feats), on="merchant_id", how="left")


# ─── Escrita Silver (overwrite diario) ────────────────────────────────────────

def write_silver(df: DataFrame, table: str) -> int:
    path  = f"{SILVER_PATH}/{table}"
    count = df.count()
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(path)
    print(f"[silver] {table:20s} → {count:>8,} registros")
    return count


# ─── Main ─────────────────────────────────────────────────────────────────────

print("[silver] Processando merchants...")
df_merchants = spark.read.format("delta").load(f"{BRONZE_PATH}/merchants")
write_silver(df_merchants, "merchants")

df_merch_silver = spark.read.format("delta").load(f"{SILVER_PATH}/merchants")

for table in ("customers", "fraud_labels", "credit_events", "risk_alerts"):
    print(f"[silver] Processando {table}...")
    df = spark.read.format("delta").load(f"{BRONZE_PATH}/{table}")
    write_silver(df, table)

print("[silver] Processando transactions (com velocity features)...")
df_tx = spark.read.format("delta").load(f"{BRONZE_PATH}/transactions")
df_clean, df_rejected = apply_quality_transactions(df_tx)

n_total    = df_tx.count()
n_rejected = df_rejected.count()
rejection_rate = n_rejected / max(n_total, 1)

print(f"[silver] Rejeicao: {n_rejected}/{n_total} ({rejection_rate:.2%})")
if rejection_rate > MAX_REJECTION_RATE:
    raise RuntimeError(f"Taxa de rejeicao {rejection_rate:.1%} excede {MAX_REJECTION_RATE:.0%}")

df_rejected \
    .withColumn("_rejected_at", F.current_timestamp()) \
    .write.format("delta").mode("append").save(f"{SILVER_PATH}/dlq_transactions")

df_featured = add_features(df_clean, df_merch_silver)
write_silver(df_featured, "transactions")

print("[silver] Concluido.")
