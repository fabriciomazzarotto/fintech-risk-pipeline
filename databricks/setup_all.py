#!/usr/bin/env python3
"""
Setup completo do workspace Databricks + monitoramento CloudWatch.
Executar uma vez por ambiente (dev / prod).

Ordem:
  1. Catalog + schemas no Unity Catalog
  2. Upload dos scripts de pipeline
  3. Upload das tabelas Gold
  4. Criacao da camada Diamond
  5. Criacao do job diario agendado
  6. Configuracao dos alarmes CloudWatch
"""
from __future__ import annotations

import os
import sys

from config.settings import UC_CATALOG, UC_SCHEMA_BRONZE, UC_SCHEMA_DIAMOND, UC_SCHEMA_GOLD, UC_SCHEMA_SILVER
from databricks.client import DatabricksClient
from databricks.create_diamond_layer import create_diamond_layer
from databricks.jobs import (
    create_pipeline_job,
    print_job_url,
    trigger_now,
    upload_pipeline_scripts,
)
from databricks.setup_monitoring import setup_cloudwatch_alarms
from databricks.upload_gold import upload_gold_tables


def _step(n: int, title: str) -> None:
    print(f"\n[{n}/6] {title}")
    print("─" * 50)


def setup_all(warehouse_id: str, trigger_run: bool = False) -> None:
    client = DatabricksClient()

    print(f"\n{'═'*60}")
    print(f"  FINTECH RISK PIPELINE — SETUP COMPLETO")
    print(f"  Catalog : {UC_CATALOG}")
    print(f"  Warehouse: {warehouse_id}")
    print(f"{'═'*60}")

    # ── 1. Unity Catalog: catalog + 4 schemas ─────────────────────────────────
    _step(1, "Criando catalog e schemas no Unity Catalog")
    client.create_catalog(UC_CATALOG)
    for schema in (UC_SCHEMA_BRONZE, UC_SCHEMA_SILVER, UC_SCHEMA_GOLD, UC_SCHEMA_DIAMOND):
        result = client.create_schema(UC_CATALOG, schema)
        status = "ja existe" if result.get("already_exists") else "criado"
        print(f"  {UC_CATALOG}.{schema} — {status}")

    # ── 2. Upload dos scripts de entrypoint ───────────────────────────────────
    _step(2, "Fazendo upload dos scripts para o workspace")
    upload_pipeline_scripts(client)

    # ── 3. Upload das tabelas Gold ─────────────────────────────────────────────
    _step(3, "Subindo tabelas Gold para o Unity Catalog")
    upload_gold_tables(warehouse_id=warehouse_id)

    # ── 4. Diamond layer ──────────────────────────────────────────────────────
    _step(4, "Criando camada Diamond (4 data marts)")
    create_diamond_layer(warehouse_id=warehouse_id)

    # ── 5. Job agendado ───────────────────────────────────────────────────────
    _step(5, "Criando job diario (06:00 BRT)")
    job_id = create_pipeline_job(client, warehouse_id)
    print_job_url(job_id)

    if trigger_run:
        print("\n  Disparando run imediato para validacao...")
        run_id = trigger_now(client, job_id)
        print(f"  run_id={run_id} — acompanhe no Databricks UI")

    # ── 6. CloudWatch alarms ──────────────────────────────────────────────────
    _step(6, "Configurando alarmes CloudWatch")
    try:
        setup_cloudwatch_alarms()
    except Exception as exc:
        print(f"  AVISO: CloudWatch setup falhou — {exc}")
        print("  Configure SNS_TOPIC_ARN no .env.aws e execute novamente.")

    # ── Resumo ────────────────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  SETUP CONCLUIDO")
    print(f"  Catalog   : {UC_CATALOG}")
    print(f"  Schemas   : bronze / silver / gold / diamond")
    print(f"  Job       : fintech-pipeline-daily (job_id={job_id})")
    print(f"  Schedule  : daily 06:00 BRT (09:00 UTC)")
    print(f"  Alarmes   : 6 configurados no CloudWatch")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    wh_id = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
    if not wh_id:
        raise SystemExit(
            "Defina DATABRICKS_WAREHOUSE_ID no .env.databricks\n"
            "Exemplo: export DATABRICKS_WAREHOUSE_ID=abc123ef"
        )
    trigger = "--trigger" in sys.argv
    setup_all(warehouse_id=wh_id, trigger_run=trigger)
