"""
Glue 4.0 — Bronze Job
Licoes aplicadas do Amazon Pipeline:
  - s3a:// obrigatorio (nao s3://)
  - SEM --conf extra: Glue 4.0 + --datalake-formats delta configura Delta automaticamente
  - getResolvedOptions: NUNCA combinar --conf em string unica (string vazia no bucket)
  - overwrite com partitionBy: sobreescreve apenas as particoes do batch atual
"""
import sys
import uuid
from datetime import datetime, timezone

from awsglue.context import GlueContext
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType, DecimalType, DoubleType, IntegerType, StringType,
    StructField, StructType, TimestampType,
)

# ─── Args do job ──────────────────────────────────────────────────────────────
args = getResolvedOptions(sys.argv, ["S3_BUCKET"])
S3_BUCKET = args["S3_BUCKET"]

RAW_PATH    = f"s3a://{S3_BUCKET}/raw"
BRONZE_PATH = f"s3a://{S3_BUCKET}/bronze"

# ─── Spark / Glue context ─────────────────────────────────────────────────────
sc           = SparkContext()
glue_context = GlueContext(sc)
spark        = glue_context.spark_session
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.shuffle.partitions", "200")

BATCH_ID = str(uuid.uuid4())
NOW_UTC  = datetime.now(tz=timezone.utc).isoformat()


# ─── Schemas (inline — sem import de modulos locais no Glue) ──────────────────

SCHEMAS = {
    "transactions": StructType([
        StructField("transaction_id",  StringType(),       False),
        StructField("customer_id",     StringType(),       False),
        StructField("merchant_id",     StringType(),       False),
        StructField("amount",          DecimalType(12, 2), False),
        StructField("timestamp",       TimestampType(),    False),
        StructField("channel",         StringType(),       False),
        StructField("payment_method",  StringType(),       False),
        StructField("status",          StringType(),       False),
        StructField("country",         StringType(),       True),
    ]),
    "customers": StructType([
        StructField("customer_id",      StringType(),  False),
        StructField("age",              IntegerType(), True),
        StructField("credit_score",     IntegerType(), True),
        StructField("income_bracket",   StringType(),  True),
        StructField("account_age_days", IntegerType(), True),
        StructField("country",          StringType(),  True),
        StructField("state",            StringType(),  True),
        StructField("is_defaulted",     BooleanType(), False),
    ]),
    "merchants": StructType([
        StructField("merchant_id",     StringType(),  False),
        StructField("name",            StringType(),  True),
        StructField("category",        StringType(),  True),
        StructField("country",         StringType(),  True),
        StructField("risk_tier",       StringType(),  False),
        StructField("avg_ticket",      DoubleType(),  True),
        StructField("chargeback_rate", DoubleType(),  True),
    ]),
    "fraud_labels": StructType([
        StructField("transaction_id", StringType(),   False),
        StructField("is_fraud",       BooleanType(),  False),
        StructField("fraud_type",     StringType(),   True),
        StructField("detected_at",    TimestampType(), True),
        StructField("confirmed_at",   TimestampType(), True),
    ]),
    "credit_events": StructType([
        StructField("event_id",    StringType(),   False),
        StructField("customer_id", StringType(),   False),
        StructField("event_type",  StringType(),   False),
        StructField("amount",      DoubleType(),   True),
        StructField("days_late",   IntegerType(),  True),
        StructField("timestamp",   TimestampType(), False),
    ]),
    "risk_alerts": StructType([
        StructField("alert_id",       StringType(),   False),
        StructField("customer_id",    StringType(),   False),
        StructField("transaction_id", StringType(),   True),
        StructField("alert_type",     StringType(),   False),
        StructField("severity",       StringType(),   False),
        StructField("timestamp",      TimestampType(), False),
        StructField("resolved",       BooleanType(),  False),
    ]),
}

PARTITION_COLS = {
    "transactions": "data_transacao",
    "fraud_labels": "data_deteccao",
}


# ─── Ingestao ─────────────────────────────────────────────────────────────────

def ingest_table(table: str) -> int:
    source = f"{RAW_PATH}/{table}.csv"
    dest   = f"{BRONZE_PATH}/{table}"
    schema = SCHEMAS[table]

    df = (
        spark.read
        .option("header", "true")
        .schema(schema)
        .csv(source)
        .withColumn("_ingested_at", F.lit(NOW_UTC).cast("timestamp"))
        .withColumn("_source_file", F.lit(source))
        .withColumn("_batch_id",    F.lit(BATCH_ID))
    )

    # particao derivada do timestamp
    partition_col = PARTITION_COLS.get(table)
    if table == "transactions":
        df = df.withColumn(partition_col, F.to_date(F.col("timestamp")))
    elif table == "fraud_labels":
        df = df.withColumn(
            partition_col,
            F.coalesce(F.to_date(F.col("detected_at")), F.current_date()),
        )

    count  = df.count()
    writer = df.write.format("delta").mode("overwrite")

    if partition_col and partition_col in df.columns:
        # dynamic partition overwrite: sobreescreve somente as particoes presentes
        spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
        writer = writer.partitionBy(partition_col)

    writer.save(dest)
    print(f"[bronze] {table:20s} → {count:>8,} registros → {dest}")
    return count


# ─── Main ─────────────────────────────────────────────────────────────────────

total = 0
for t in SCHEMAS:
    try:
        total += ingest_table(t)
    except Exception as e:
        print(f"[bronze] ERRO em {t}: {e}")
        raise

print(f"\n[bronze] Total: {total:,} registros ingeridos")
