from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType

from config.schemas import ALL_SCHEMAS
from config.settings import get_path
from pipeline.delta_utils import get_spark_session, table_exists
from pipeline.watermark import get_last_watermark, now_utc, save_watermark

# ─── Tabelas com coluna de particao propria ────────────────────────────────────
# transactions  → data_transacao  (derivada de timestamp)
# fraud_labels  → data_deteccao   (derivada de detected_at)
# demais        → sem particao    (volumes menores)

_PARTITION_COLS: dict[str, str] = {
    "transactions": "data_transacao",
    "fraud_labels": "data_deteccao",
}

# ─── Coluna de timestamp usada para filtro incremental por tabela ──────────────
_TIMESTAMP_COL: dict[str, str] = {
    "transactions":  "timestamp",
    "customers":     None,           # dimensao — sempre full load
    "merchants":     None,           # dimensao — sempre full load
    "fraud_labels":  "detected_at",
    "credit_events": "timestamp",
    "risk_alerts":   "timestamp",
}


# ─── Core ─────────────────────────────────────────────────────────────────────

def _add_lineage(df: DataFrame, source_file: str, batch_id: str) -> DataFrame:
    """Adiciona colunas de lineage obrigatorias na Bronze."""
    return (
        df
        .withColumn("_ingested_at",  F.lit(datetime.now(tz=timezone.utc).isoformat()).cast("timestamp"))
        .withColumn("_source_file",  F.lit(source_file))
        .withColumn("_batch_id",     F.lit(batch_id))
    )


def _add_partition_col(df: DataFrame, table: str) -> DataFrame:
    """Deriva coluna de particao a partir do timestamp da entidade."""
    partition_col = _PARTITION_COLS.get(table)
    if partition_col is None:
        return df

    if table == "transactions":
        return df.withColumn(partition_col, F.to_date(F.col("timestamp")))
    if table == "fraud_labels":
        # detected_at pode ser null para transacoes legitimas — usa current_date como fallback
        return df.withColumn(
            partition_col,
            F.coalesce(F.to_date(F.col("detected_at")), F.current_date()),
        )
    return df


def _read_csv(
    spark: SparkSession,
    source_path: str,
    schema: StructType,
) -> DataFrame:
    """Le CSV com schema explícito. try_to_timestamp() evita excecao em datas malformadas."""
    return spark.read.option("header", "true").schema(schema).csv(source_path)


def _write_bronze(
    df: DataFrame,
    table: str,
    output_path: str,
    use_s3: bool = False,
) -> None:
    """Escrita Bronze — sempre append-only. Nunca MERGE, nunca overwrite."""
    partition_col = _PARTITION_COLS.get(table)
    writer = df.write.format("delta").mode("append")
    if partition_col and partition_col in df.columns:
        writer = writer.partitionBy(partition_col)
    writer.save(output_path)


# ─── Ingestao por tabela ───────────────────────────────────────────────────────

def ingest_table(
    spark: SparkSession,
    table: str,
    raw_dir: str,
    use_s3: bool = False,
) -> int:
    """
    Ingere uma tabela do raw (CSV) para a Bronze (Delta).
    Retorna o numero de registros ingeridos.
    """
    source_file = str(Path(raw_dir) / f"{table}.csv")
    output_path = get_path(table, "bronze", use_s3=use_s3)
    schema      = ALL_SCHEMAS[table]
    batch_id    = str(uuid.uuid4())
    ts_col      = _TIMESTAMP_COL.get(table)

    # ── Leitura ──────────────────────────────────────────────────────────────
    df = _read_csv(spark, source_file, schema)

    # ── Filtro incremental (apenas tabelas com timestamp) ────────────────────
    if ts_col is not None:
        last_wm = get_last_watermark(table)
        df = df.filter(F.col(ts_col) > F.lit(last_wm.isoformat()).cast("timestamp"))

    # ── Lineage + particao ───────────────────────────────────────────────────
    df = _add_lineage(df, source_file=source_file, batch_id=batch_id)
    df = _add_partition_col(df, table)

    count = df.count()
    if count == 0:
        print(f"  [{table}] Nenhum registro novo desde {last_wm if ts_col else 'N/A'} — skip")
        return 0

    # ── Escrita Delta append-only ─────────────────────────────────────────────
    _write_bronze(df, table, output_path, use_s3=use_s3)

    # ── Atualiza watermark apos escrita bem-sucedida ─────────────────────────
    if ts_col is not None:
        save_watermark(table, now_utc())

    print(f"  [{table:20s}] {count:>8,} registros → {output_path}")
    return count


# ─── Entry point ──────────────────────────────────────────────────────────────

def run_bronze(raw_dir: str | None = None, use_s3: bool = False) -> dict[str, int]:
    """Roda a Bronze completa para todas as 6 tabelas. Retorna contagem por tabela."""
    from config.settings import DATA_DIR

    raw_path = raw_dir or str(DATA_DIR / "raw")
    spark    = get_spark_session()

    print(f"\n{'='*60}")
    print(f"  BRONZE PIPELINE  [use_s3={use_s3}]")
    print(f"  raw_dir: {raw_path}")
    print(f"{'='*60}\n")

    results: dict[str, int] = {}
    for table in ALL_SCHEMAS:
        try:
            results[table] = ingest_table(spark, table, raw_path, use_s3=use_s3)
        except Exception as exc:
            print(f"  [{table}] ERRO: {exc}")
            results[table] = -1

    total = sum(v for v in results.values() if v > 0)
    print(f"\n  Total ingerido: {total:,} registros")
    print(f"{'='*60}\n")
    return results


if __name__ == "__main__":
    run_bronze()
