from __future__ import annotations

import os

from config.settings import UC_CATALOG, UC_SCHEMA_DIAMOND, UC_SCHEMA_GOLD
from databricks.client import DatabricksClient

# ─── SQL das 4 tabelas Diamond ────────────────────────────────────────────────
# Diamond lê da Gold (ja registrada no UC pelo upload_gold.py).
# CREATE OR REPLACE TABLE ... AS SELECT ... → idempotente, sem MERGE.

def _fq(schema: str, table: str) -> str:
    """Retorna fully-qualified table name: `catalog`.`schema`.`table`"""
    return f"`{UC_CATALOG}`.`{schema}`.`{table}`"


_DIAMOND_SQLS: dict[str, str] = {

    # ── dm_fraud_dashboard — visao executiva C-level ──────────────────────────
    "dm_fraud_dashboard": f"""
        CREATE OR REPLACE TABLE {_fq(UC_SCHEMA_DIAMOND, 'dm_fraud_dashboard')} AS
        SELECT
            fm.data,
            fm.channel,
            fm.country,
            fm.total_transactions,
            fm.fraud_count,
            fm.fraud_rate,
            fm.chargeback_rate,
            fm.avg_detection_lag_hours,
            fm.fraud_amount_brl,
            fm.total_amount_brl,
            ROUND(fm.fraud_amount_brl / NULLIF(fm.total_amount_brl, 0) * 100, 2) AS fraud_amount_pct,
            CASE
                WHEN fm.fraud_rate > 0.05  THEN 'CRITICO'
                WHEN fm.fraud_rate > 0.02  THEN 'ALERTA'
                WHEN fm.fraud_rate > 0.01  THEN 'ATENCAO'
                ELSE                            'NORMAL'
            END AS fraud_status
        FROM {_fq(UC_SCHEMA_GOLD, 'fraud_metrics')} fm
        ORDER BY fm.data DESC, fm.fraud_rate DESC
    """,

    # ── dm_credit_portfolio — saude da carteira (diretoria financeira) ─────────
    "dm_credit_portfolio": f"""
        CREATE OR REPLACE TABLE {_fq(UC_SCHEMA_DIAMOND, 'dm_credit_portfolio')} AS
        SELECT
            po.data,
            po.total_transactions,
            po.approval_rate,
            po.decline_rate,
            po.chargeback_rate,
            po.gmv_brl,
            po.active_customers,
            po.total_customers,
            po.defaulted_customers,
            po.default_rate,
            ROUND(po.default_rate * po.gmv_brl, 2)                     AS estimated_loss_brl,
            ROUND(po.gmv_brl / NULLIF(po.active_customers, 0), 2)       AS arpu_brl,
            CASE
                WHEN po.default_rate > 0.10 THEN 'ALTO_RISCO'
                WHEN po.default_rate > 0.05 THEN 'ATENCAO'
                ELSE                             'SAUDAVEL'
            END AS portfolio_status
        FROM {_fq(UC_SCHEMA_GOLD, 'portfolio_overview')} po
        ORDER BY po.data DESC
    """,

    # ── dm_merchant_risk — scorecard de merchants (risco operacional) ─────────
    "dm_merchant_risk": f"""
        CREATE OR REPLACE TABLE {_fq(UC_SCHEMA_DIAMOND, 'dm_merchant_risk')} AS
        SELECT
            mh.merchant_id,
            mh.name,
            mh.category,
            mh.risk_tier                  AS risk_tier_cadastro,
            mh.chargeback_rate            AS chargeback_rate_historico,
            mh.chargeback_rate_actual     AS chargeback_rate_atual,
            mh.fraud_tx_count,
            mh.fraud_exposure_brl,
            mh.total_volume_brl,
            mh.avg_ticket_actual,
            mh.total_transactions,
            ROUND(
                mh.fraud_exposure_brl / NULLIF(mh.total_volume_brl, 0) * 100, 2
            )                             AS fraud_exposure_pct,
            CASE
                WHEN mh.chargeback_rate_actual > 0.15 THEN 'SUSPENDER'
                WHEN mh.chargeback_rate_actual > 0.08 THEN 'MONITORAR'
                WHEN mh.risk_tier = 'blacklisted'     THEN 'BLOQUEADO'
                ELSE                                       'OK'
            END                           AS recomendacao,
            mh.snapshot_date
        FROM {_fq(UC_SCHEMA_GOLD, 'merchant_health')} mh
        ORDER BY mh.fraud_exposure_brl DESC NULLS LAST
    """,

    # ── dm_regulatory_report — metricas BACEN / compliance ───────────────────
    # NPL = Non-Performing Loans (inadimplência)
    # Provisioning calculado pela tabela de risco do BACEN (Res. CMN 2682/1999):
    #   AA (0%): cohort_default_rate = 0
    #   A  (0.5%): < 2%
    #   B  (1%):   < 5%
    #   C  (3%):   < 8%
    #   D  (10%):  >= 8%
    "dm_regulatory_report": f"""
        CREATE OR REPLACE TABLE {_fq(UC_SCHEMA_DIAMOND, 'dm_regulatory_report')} AS
        SELECT
            cp.income_bracket,
            cp.cohort_size,
            cp.cohort_default_rate,
            cp.total_default_amount,
            cp.total_recovered_amount,
            cp.recovery_rate,
            cp.days_to_recovery,
            ROUND(
                cp.total_default_amount - COALESCE(cp.total_recovered_amount, 0), 2
            )                                       AS net_loss_brl,
            CASE
                WHEN cp.cohort_default_rate = 0     THEN 'AA'
                WHEN cp.cohort_default_rate < 0.02  THEN 'A'
                WHEN cp.cohort_default_rate < 0.05  THEN 'B'
                WHEN cp.cohort_default_rate < 0.08  THEN 'C'
                ELSE                                     'D'
            END                                     AS bacen_risk_class,
            ROUND(
                CASE
                    WHEN cp.cohort_default_rate = 0    THEN 0.000
                    WHEN cp.cohort_default_rate < 0.02 THEN 0.005
                    WHEN cp.cohort_default_rate < 0.05 THEN 0.010
                    WHEN cp.cohort_default_rate < 0.08 THEN 0.030
                    ELSE                                    0.100
                END * cp.total_default_amount, 2
            )                                       AS provisioning_brl,
            cp.snapshot_date
        FROM {_fq(UC_SCHEMA_GOLD, 'collection_performance')} cp
        ORDER BY cp.cohort_default_rate DESC
    """,
}


# ─── Orquestrador ─────────────────────────────────────────────────────────────

def create_diamond_layer(warehouse_id: str) -> None:
    client = DatabricksClient()

    print(f"\n{'='*60}")
    print(f"  DIAMOND LAYER  [{UC_CATALOG}.{UC_SCHEMA_DIAMOND}]")
    print(f"{'='*60}\n")

    # ── Garante schema Diamond ────────────────────────────────────────────────
    print("  Criando schema diamond no Unity Catalog...")
    client.create_schema(UC_CATALOG, UC_SCHEMA_DIAMOND)

    # ── Cria cada data mart ───────────────────────────────────────────────────
    for table, sql in _DIAMOND_SQLS.items():
        print(f"  [{table}] criando...")
        client.run_sql(sql.strip(), warehouse_id=warehouse_id)
        print(f"  [{table}] OK")

    print(f"\n  Diamond concluido: 4 data marts criados.\n{'='*60}\n")


if __name__ == "__main__":
    wh_id = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
    if not wh_id:
        raise SystemExit("Defina DATABRICKS_WAREHOUSE_ID no .env.databricks")
    create_diamond_layer(warehouse_id=wh_id)
