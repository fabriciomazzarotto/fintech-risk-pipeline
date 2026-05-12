from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from config.settings import get_path
from pipeline.delta_utils import get_spark_session
from pipeline.transform import (
    build_collection_performance,
    build_customer_risk,
    build_fraud_metrics,
    build_merchant_health,
    build_portfolio_overview,
    build_risk_scoring,
)

# ─── Gold e overwrite, nao MERGE ─────────────────────────────────────────────
# Gold e recomputado integralmente a cada run.
# Idempotencia e garantida pelas agregacoes — rodar 2x no mesmo Silver
# produz exatamente o mesmo resultado.

def _write_gold(df: DataFrame, table: str, use_s3: bool) -> int:
    path = get_path(table, "gold", use_s3=use_s3)
    count = df.count()
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(path)
    print(f"  [{table:30s}] {count:>8,} registros → {path}")
    return count


def _load_silver(spark: SparkSession, table: str, use_s3: bool) -> DataFrame:
    return spark.read.format("delta").load(get_path(table, "silver", use_s3=use_s3))


# ─── Entry point ──────────────────────────────────────────────────────────────

def run_gold(use_s3: bool = False) -> dict[str, int]:
    spark = get_spark_session()

    print(f"\n{'='*60}")
    print(f"  GOLD PIPELINE  [use_s3={use_s3}]")
    print(f"{'='*60}\n")

    # ── Carrega Silver uma vez e reutiliza ────────────────────────────────────
    # cache() mantem na memoria entre as multiplas agregacoes abaixo
    df_tx       = _load_silver(spark, "transactions",  use_s3).cache()
    df_cust     = _load_silver(spark, "customers",     use_s3).cache()
    df_merch    = _load_silver(spark, "merchants",     use_s3).cache()
    df_fraud    = _load_silver(spark, "fraud_labels",  use_s3).cache()
    df_credit   = _load_silver(spark, "credit_events", use_s3).cache()

    results: dict[str, int] = {}

    builds = [
        ("fraud_metrics",          lambda: build_fraud_metrics(df_tx, df_fraud)),
        ("risk_scoring",           lambda: build_risk_scoring(df_cust, df_tx, df_credit)),
        ("merchant_health",        lambda: build_merchant_health(df_merch, df_tx, df_fraud)),
        ("customer_risk",          lambda: build_customer_risk(df_cust, df_tx, df_credit)),
        ("portfolio_overview",     lambda: build_portfolio_overview(df_tx, df_cust)),
        ("collection_performance", lambda: build_collection_performance(df_credit, df_cust)),
    ]

    for table, build_fn in builds:
        try:
            df_gold = build_fn()
            results[table] = _write_gold(df_gold, table, use_s3)
        except Exception as exc:
            print(f"  [{table}] ERRO: {exc}")
            results[table] = -1

    # libera cache apos todas as escritas
    for df in (df_tx, df_cust, df_merch, df_fraud, df_credit):
        df.unpersist()

    total = sum(v for v in results.values() if v > 0)
    print(f"\n  Total Gold: {total:,} registros")
    print(f"{'='*60}\n")
    return results


if __name__ == "__main__":
    run_gold()
