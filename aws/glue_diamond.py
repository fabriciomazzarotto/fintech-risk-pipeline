"""
Glue 4.0 — Diamond Job
Le da Gold (Delta) e escreve Parquet — NAO Delta.
Parquet direto = Athena funciona sem Crawlers ou configuracao extra.
Licao aplicada: Diamond em Parquet > Delta para Athena.
"""
import sys

from awsglue.context import GlueContext
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F

args = getResolvedOptions(sys.argv, ["S3_BUCKET"])
S3_BUCKET = args["S3_BUCKET"]

GOLD_PATH    = f"s3a://{S3_BUCKET}/gold"
DIAMOND_PATH = f"s3a://{S3_BUCKET}/diamond"

sc           = SparkContext()
glue_context = GlueContext(sc)
spark        = glue_context.spark_session
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.shuffle.partitions", "200")


def read(t): return spark.read.format("delta").load(f"{GOLD_PATH}/{t}")

def write_parquet(df, table: str) -> int:
    path  = f"{DIAMOND_PATH}/{table}"
    count = df.count()
    # Parquet: Athena consulta direto sem configuracao extra
    df.write.mode("overwrite").parquet(path)
    print(f"[diamond] {table:35s} → {count:>8,} registros → {path}")
    return count


# ── dm_fraud_dashboard ────────────────────────────────────────────────────────
df_fm = read("fraud_metrics")
write_parquet(
    df_fm.withColumn("fraud_amount_pct", F.round(F.col("fraud_amount_brl") / F.nullif(F.col("total_amount_brl"), F.lit(0)) * 100, 2))
         .withColumn("fraud_status",
             F.when(F.col("fraud_rate") > 0.05, "CRITICO")
              .when(F.col("fraud_rate") > 0.02, "ALERTA")
              .when(F.col("fraud_rate") > 0.01, "ATENCAO")
              .otherwise("NORMAL"))
         .orderBy(F.col("data").desc(), F.col("fraud_rate").desc()),
    "dm_fraud_dashboard"
)

# ── dm_credit_portfolio ───────────────────────────────────────────────────────
df_po = read("portfolio_overview")
write_parquet(
    df_po.withColumn("estimated_loss_brl", F.round(F.col("default_rate") * F.col("gmv_brl"), 2))
         .withColumn("arpu_brl", F.round(F.col("gmv_brl") / F.nullif(F.col("active_customers"), F.lit(0)), 2))
         .withColumn("portfolio_status",
             F.when(F.col("default_rate") > 0.10, "ALTO_RISCO")
              .when(F.col("default_rate") > 0.05, "ATENCAO")
              .otherwise("SAUDAVEL"))
         .orderBy(F.col("data").desc()),
    "dm_credit_portfolio"
)

# ── dm_merchant_risk ──────────────────────────────────────────────────────────
df_mh = read("merchant_health")
write_parquet(
    df_mh.withColumn("fraud_exposure_pct",
              F.round(F.col("fraud_exposure_brl") / F.nullif(F.col("total_volume_brl"), F.lit(0)) * 100, 2))
         .withColumn("recomendacao",
             F.when(F.col("chargeback_rate_actual") > 0.15, "SUSPENDER")
              .when(F.col("chargeback_rate_actual") > 0.08, "MONITORAR")
              .when(F.col("risk_tier") == "blacklisted", "BLOQUEADO")
              .otherwise("OK"))
         .orderBy(F.col("fraud_exposure_brl").desc()),
    "dm_merchant_risk"
)

# ── dm_regulatory_report ──────────────────────────────────────────────────────
df_cp = read("collection_performance")
write_parquet(
    df_cp.withColumn("net_loss_brl",
              F.round(F.col("total_default_amount") - F.coalesce(F.col("total_recovered_amount"), F.lit(0)), 2))
         .withColumn("bacen_risk_class",
             F.when(F.col("cohort_default_rate") == 0,    "AA")
              .when(F.col("cohort_default_rate") < 0.02,  "A")
              .when(F.col("cohort_default_rate") < 0.05,  "B")
              .when(F.col("cohort_default_rate") < 0.08,  "C")
              .otherwise("D"))
         .withColumn("provisioning_brl",
             F.round(
                 F.when(F.col("cohort_default_rate") == 0,   0.000)
                  .when(F.col("cohort_default_rate") < 0.02, 0.005)
                  .when(F.col("cohort_default_rate") < 0.05, 0.010)
                  .when(F.col("cohort_default_rate") < 0.08, 0.030)
                  .otherwise(0.100) * F.col("total_default_amount"), 2))
         .orderBy(F.col("cohort_default_rate").desc()),
    "dm_regulatory_report"
)

print("[diamond] Concluido — 4 data marts Parquet escritos.")
