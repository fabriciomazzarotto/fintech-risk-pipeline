from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config.settings import get_path
from pipeline.delta_utils import get_spark_session, table_exists
from pipeline.features import build_silver_features
from pipeline.quality import check_rejection_rate, validate_table, write_dlq

# ─── Chaves de merge por tabela ───────────────────────────────────────────────
# MERGE usa a chave natural para idempotencia: re-rodar o Silver nunca duplica.

_MERGE_KEYS: dict[str, str] = {
    "transactions":  "transaction_id",
    "customers":     "customer_id",
    "merchants":     "merchant_id",
    "fraud_labels":  "transaction_id",
    "credit_events": "event_id",
    "risk_alerts":   "alert_id",
}

# ─── Tabelas que sao dimensoes (full load da Bronze) ─────────────────────────
_DIMENSION_TABLES = {"customers", "merchants"}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _merge_into_silver(
    spark: SparkSession,
    df_new: DataFrame,
    table: str,
    output_path: str,
) -> None:
    """
    MERGE idempotente: atualiza se a chave ja existe, insere se e nova.
    Garante que re-execucoes nao gerem duplicatas na Silver.
    """
    from delta.tables import DeltaTable

    key = _MERGE_KEYS[table]
    condition = f"existing.{key} = new.{key}"

    if not table_exists(spark, output_path):
        # Primeira carga — escrita direta, sem MERGE overhead
        df_new.write.format("delta").mode("overwrite").save(output_path)
        return

    DeltaTable.forPath(spark, output_path) \
        .alias("existing") \
        .merge(df_new.alias("new"), condition) \
        .whenMatchedUpdateAll() \
        .whenNotMatchedInsertAll() \
        .execute()


def _dedup(df: DataFrame, key: str) -> DataFrame:
    """Remove duplicatas mantendo o registro mais recente por chave."""
    from pyspark.sql.window import Window
    w = Window.partitionBy(key).orderBy(F.col("_ingested_at").desc())
    return (
        df.withColumn("_rn", F.row_number().over(w))
          .filter(F.col("_rn") == 1)
          .drop("_rn")
    )


# ─── Processamento por tabela ─────────────────────────────────────────────────

def _process_table(
    spark: SparkSession,
    table: str,
    df_merchants_silver: DataFrame | None,
    use_s3: bool,
) -> int:
    bronze_path = get_path(table, "bronze", use_s3=use_s3)
    silver_path = get_path(table, "silver", use_s3=use_s3)

    # ── Leitura Bronze ────────────────────────────────────────────────────────
    df_bronze = spark.read.format("delta").load(bronze_path)

    # ── Qualidade ─────────────────────────────────────────────────────────────
    df_clean, df_rejected = validate_table(df_bronze, table)

    n_total    = df_bronze.count()
    n_rejected = df_rejected.count()

    check_rejection_rate(n_total, n_rejected, table)
    write_dlq(df_rejected, table, use_s3=use_s3)

    # ── Feature engineering (apenas transactions) ─────────────────────────────
    if table == "transactions":
        if df_merchants_silver is None:
            raise RuntimeError("Merchants Silver deve ser processado antes de transactions.")
        df_clean = build_silver_features(df_clean, df_merchants_silver)

    # ── Deduplicacao antes do MERGE ───────────────────────────────────────────
    key = _MERGE_KEYS[table]
    df_clean = _dedup(df_clean, key)

    n_clean = df_clean.count()

    # ── MERGE idempotente na Silver ───────────────────────────────────────────
    _merge_into_silver(spark, df_clean, table, silver_path)

    print(f"  [{table:20s}] {n_clean:>8,} registros → Silver  (rejeitados: {n_rejected})")
    return n_clean


# ─── Entry point ──────────────────────────────────────────────────────────────

def run_silver(use_s3: bool = False) -> dict[str, int]:
    """
    Roda a Silver completa.
    Ordem importa: merchants deve ser processado antes de transactions
    para que o broadcast join de merchant_risk_features funcione.
    """
    spark = get_spark_session()

    print(f"\n{'='*60}")
    print(f"  SILVER PIPELINE  [use_s3={use_s3}]")
    print(f"{'='*60}\n")

    results: dict[str, int] = {}

    # ── 1. Dimensoes primeiro (sem dependencias) ──────────────────────────────
    for table in ("customers", "merchants", "fraud_labels", "credit_events", "risk_alerts"):
        try:
            results[table] = _process_table(spark, table, None, use_s3)
        except Exception as exc:
            print(f"  [{table}] ERRO: {exc}")
            results[table] = -1

    # ── 2. Transactions por ultimo (depende de merchants Silver) ──────────────
    try:
        merchants_silver_path = get_path("merchants", "silver", use_s3=use_s3)
        df_merchants_silver   = spark.read.format("delta").load(merchants_silver_path)
        results["transactions"] = _process_table(spark, "transactions", df_merchants_silver, use_s3)
    except Exception as exc:
        print(f"  [transactions] ERRO: {exc}")
        results["transactions"] = -1

    total = sum(v for v in results.values() if v > 0)
    print(f"\n  Total Silver: {total:,} registros")
    print(f"{'='*60}\n")
    return results


if __name__ == "__main__":
    run_silver()
