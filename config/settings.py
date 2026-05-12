from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_ENV = os.getenv("PIPELINE_ENV", "dev")
load_dotenv(f".env.{_ENV}", override=True)

# ─── Spark ────────────────────────────────────────────────────────────────────

SPARK_APP_NAME               = "FintechRiskPipeline"
SPARK_SHUFFLE_PARTITIONS_DEV  = 4
SPARK_SHUFFLE_PARTITIONS_PROD = 200
SPARK_SHUFFLE_PARTITIONS      = int(os.getenv("SHUFFLE_PARTITIONS", str(SPARK_SHUFFLE_PARTITIONS_DEV)))
SPARK_AQE_ENABLED             = True
SPARK_BROADCAST_THRESHOLD_MB  = 256

# ─── Paths locais (dev) ───────────────────────────────────────────────────────

BASE_DIR      = Path(__file__).resolve().parents[1]
DATA_DIR      = BASE_DIR / "data"
BRONZE_LOCAL  = str(DATA_DIR / "bronze")
SILVER_LOCAL  = str(DATA_DIR / "silver")
GOLD_LOCAL    = str(DATA_DIR / "gold")
DIAMOND_LOCAL = str(DATA_DIR / "diamond")
MODELS_LOCAL  = str(DATA_DIR / "models")
MLRUNS_LOCAL  = str(BASE_DIR / "mlruns")

# ─── S3 (prod) ────────────────────────────────────────────────────────────────
# Glue exige s3a:// para leitura/escrita Delta Lake (nao s3://)

S3_BUCKET  = os.getenv("S3_BUCKET", "fintech-pipeline-prod")
S3_REGION  = os.getenv("AWS_DEFAULT_REGION", "us-east-2")
S3_RAW     = f"s3a://{S3_BUCKET}/raw"
S3_BRONZE  = f"s3a://{S3_BUCKET}/bronze"
S3_SILVER  = f"s3a://{S3_BUCKET}/silver"
S3_GOLD    = f"s3a://{S3_BUCKET}/gold"
S3_DIAMOND = f"s3a://{S3_BUCKET}/diamond"
S3_MODELS  = f"s3a://{S3_BUCKET}/models"

# ─── AWS ──────────────────────────────────────────────────────────────────────

AWS_ACCOUNT_ID       = "175690104612"
AWS_REGION           = os.getenv("AWS_DEFAULT_REGION", "us-east-2")
GLUE_ROLE            = "fintech-pipeline-glue-role"
SFN_ROLE             = "fintech-pipeline-sfn-role"
GLUE_DATABASE        = "fintech_pipeline"
LAMBDA_FUNCTION_NAME = "fintech-fraud-scorer"
SFN_NAME             = "fintech-pipeline-daily"
SNS_TOPIC_ARN        = os.getenv("SNS_TOPIC_ARN", "")

# ─── Databricks ───────────────────────────────────────────────────────────────

DATABRICKS_HOST   = os.getenv("DATABRICKS_HOST", "")
DATABRICKS_TOKEN  = os.getenv("DATABRICKS_TOKEN", "")
UC_CATALOG        = os.getenv("UC_CATALOG", "fintech_catalog")
UC_SCHEMA_BRONZE  = "bronze"
UC_SCHEMA_SILVER  = "silver"
UC_SCHEMA_GOLD    = "gold"
UC_SCHEMA_DIAMOND = "diamond"

# ─── Qualidade de dados ───────────────────────────────────────────────────────

MAX_REJECTION_RATE = 0.30  # margem para ~2% fraude intencional + ruido

VALID_STATUSES        = {"approved", "declined", "reversed", "chargeback"}
VALID_CHANNELS        = {"mobile", "web", "atm", "pos"}
VALID_PAYMENT_METHODS = {"credit", "debit", "pix"}
VALID_RISK_TIERS      = {"low", "medium", "high", "blacklisted"}
VALID_SEVERITIES      = {"low", "medium", "high", "critical"}
VALID_FRAUD_TYPES     = {"card_not_present", "account_takeover", "synthetic_identity", "friendly_fraud"}
VALID_EVENT_TYPES     = {"payment_on_time", "late_payment", "delinquency", "default", "recovery"}
VALID_ALERT_TYPES     = {"velocity", "geo_anomaly", "device_change", "high_amount"}

MIN_CREDIT_SCORE = 300
MAX_CREDIT_SCORE = 850
MIN_AMOUNT       = 0.01

# ─── Escala simulada ──────────────────────────────────────────────────────────

TARGET_TRANSACTIONS_PROD = 10_000_000
TARGET_TRANSACTIONS_DEV  = 50_000
FRAUD_RATE               = 0.02

# ─── ML ───────────────────────────────────────────────────────────────────────

ML_MODEL_NAME      = "fraud_detector"
ML_EXPERIMENT_NAME = "fintech-fraud-detection"
ML_FRAUD_THRESHOLD = 0.30   # recall-optimized: custo de falso negativo > falso positivo
ML_N_ESTIMATORS    = 200
ML_MAX_DEPTH       = 8
ML_RANDOM_STATE    = 42
ML_TEST_SIZE       = 0.20
ML_TRACKING_URI    = os.getenv("MLFLOW_TRACKING_URI", MLRUNS_LOCAL)


def get_spark_conf() -> dict[str, str]:
    """Retorna configuracao Spark para SparkSession.builder.config()."""
    return {
        "spark.sql.extensions": "io.delta.sql.DeltaSparkSessionExtension",
        "spark.sql.catalog.spark_catalog": "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        "spark.sql.adaptive.enabled": str(SPARK_AQE_ENABLED).lower(),
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        "spark.sql.shuffle.partitions": str(SPARK_SHUFFLE_PARTITIONS),
        "spark.sql.autoBroadcastJoinThreshold": str(SPARK_BROADCAST_THRESHOLD_MB * 1024 * 1024),
    }


def get_path(table: str, layer: str, use_s3: bool = False) -> str:
    """Retorna caminho local ou S3 para uma tabela em uma camada."""
    layer_map = {
        "bronze":  (BRONZE_LOCAL,  S3_BRONZE),
        "silver":  (SILVER_LOCAL,  S3_SILVER),
        "gold":    (GOLD_LOCAL,    S3_GOLD),
        "diamond": (DIAMOND_LOCAL, S3_DIAMOND),
    }
    local_base, s3_base = layer_map[layer]
    base = s3_base if use_s3 else local_base
    return f"{base}/{table}"
