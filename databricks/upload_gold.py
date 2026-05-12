from __future__ import annotations

import os
import tempfile
from pathlib import Path

from config.settings import (
    DATABRICKS_HOST,
    DATABRICKS_TOKEN,
    UC_CATALOG,
    UC_SCHEMA_GOLD,
    get_path,
)
from databricks.client import DatabricksClient

# Volume UC onde os arquivos serao depositados antes de criar as tabelas
_UC_VOLUME_BASE = f"/Volumes/{UC_CATALOG}/{UC_SCHEMA_GOLD}/upload"

GOLD_TABLES = [
    "fraud_metrics",
    "risk_scoring",
    "merchant_health",
    "customer_risk",
    "portfolio_overview",
    "collection_performance",
]


def upload_gold_tables(
    warehouse_id: str,
    use_s3: bool = False,
) -> None:
    """
    Le cada tabela Gold (Delta local ou S3), converte para Parquet
    e registra em Unity Catalog via Files API + Statement Execution.
    """
    from pipeline.delta_utils import get_spark_session

    client = DatabricksClient()
    spark  = get_spark_session()

    print(f"\n{'='*60}")
    print(f"  UPLOAD GOLD → DATABRICKS  [{UC_CATALOG}.{UC_SCHEMA_GOLD}]")
    print(f"{'='*60}\n")

    # ── Garante que catalog e schema existem ──────────────────────────────────
    print("  Criando catalog e schema no Unity Catalog...")
    client.create_catalog(UC_CATALOG)
    client.create_schema(UC_CATALOG, UC_SCHEMA_GOLD)

    for table in GOLD_TABLES:
        gold_path = get_path(table, "gold", use_s3=use_s3)
        print(f"  [{table}] lendo de {gold_path}...")

        df = spark.read.format("delta").load(gold_path)
        count = df.count()

        # ── Converte para Parquet em temp dir e faz upload ────────────────────
        with tempfile.TemporaryDirectory() as tmp:
            parquet_path = Path(tmp) / f"{table}.parquet"
            df.coalesce(1).write.mode("overwrite").parquet(str(parquet_path))

            # pega o arquivo .parquet gerado (coalesce(1) = 1 arquivo)
            parquet_files = list(parquet_path.glob("part-*.parquet"))
            if not parquet_files:
                print(f"  [{table}] AVISO: nenhum arquivo parquet gerado — skip")
                continue

            remote_path = f"{_UC_VOLUME_BASE}/{table}.parquet"
            print(f"  [{table}] enviando para {remote_path}...")
            client.upload_file(parquet_files[0], remote_path)

        # ── Registra tabela no Unity Catalog ─────────────────────────────────
        fq_table = f"`{UC_CATALOG}`.`{UC_SCHEMA_GOLD}`.`{table}`"
        sql = f"""
            CREATE OR REPLACE TABLE {fq_table}
            USING PARQUET
            LOCATION '{_UC_VOLUME_BASE}/{table}.parquet'
        """
        client.run_sql(sql.strip(), warehouse_id=warehouse_id)
        print(f"  [{table:30s}] {count:>8,} registros → UC registrado")

    print(f"\n  Gold upload concluido.\n{'='*60}\n")


if __name__ == "__main__":
    wh_id = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
    if not wh_id:
        raise SystemExit("Defina DATABRICKS_WAREHOUSE_ID no .env.databricks")
    upload_gold_tables(warehouse_id=wh_id)
