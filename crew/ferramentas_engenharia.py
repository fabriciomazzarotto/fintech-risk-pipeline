from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from crewai.tools import tool

from config.settings import (
    BASE_DIR,
    DATA_DIR,
    ML_EXPERIMENT_NAME,
    ML_TRACKING_URI,
    MAX_REJECTION_RATE,
)

WATERMARK_DIR = DATA_DIR / "watermarks"

# ─── Leitor de tabelas (reutiliza padrao da Fase 11) ─────────────────────────

def _read(layer: str, table: str, nrows: int = 2000) -> pd.DataFrame:
    path = DATA_DIR / layer / table
    if not path.exists():
        return pd.DataFrame()
    try:
        from deltalake import DeltaTable
        df = DeltaTable(str(path)).to_pandas()
    except Exception:
        files = sorted(path.rglob("*.parquet"))
        if not files:
            return pd.DataFrame()
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.head(nrows)


# ─── 1. DLQ — registros rejeitados ────────────────────────────────────────────

@tool("Ler Rejeicoes DLQ")
def ler_dlq_rejeicoes() -> str:
    """
    Le a Dead Letter Queue (DLQ) da Silver e resume os motivos de rejeicao.
    Use para identificar problemas de qualidade sistematicos e calcular a taxa de rejeicao.
    """
    df = _read("silver", "dlq_transactions", nrows=5000)
    if df.empty:
        return "DLQ vazia — nenhum registro rejeitado. Qualidade de dados: OK."

    n_total_bronze = max(len(_read("bronze", "transactions", nrows=999999)), 1)
    n_rejected = len(df)
    rejection_rate = n_rejected / n_total_bronze

    reasons = df["_rejection_reason"].value_counts()
    alert = "CRITICO" if rejection_rate > MAX_REJECTION_RATE else ("ATENCAO" if rejection_rate > 0.15 else "OK")

    stats = f"""
**DLQ — Status: {alert}**
- Total rejeitado: {n_rejected:,} registros
- Total Bronze: {n_total_bronze:,} registros
- Taxa de rejeicao: {rejection_rate:.2%} (limite: {MAX_REJECTION_RATE:.0%})

**Distribuicao dos motivos de rejeicao:**
{reasons.to_markdown()}

**Exemplos de registros rejeitados (top 5 por motivo):**
"""
    for reason in reasons.index[:3]:
        sample = df[df["_rejection_reason"] == reason].head(3)
        cols = [c for c in ["transaction_id", "amount", "status", "channel", "_rejected_at"] if c in sample.columns]
        stats += f"\n*{reason}:*\n{sample[cols].to_markdown(index=False)}\n"

    return stats


# ─── 2. Estatisticas de features (Silver) ────────────────────────────────────

@tool("Ler Estatisticas de Features")
def ler_feature_statistics(amostra: int = 2000) -> str:
    """
    Calcula estatisticas descritivas (mean, std, min, max, null_rate) das velocity features
    na tabela Silver de transacoes. Use para detectar anomalias de distribuicao.
    """
    df = _read("silver", "transactions", nrows=amostra)
    if df.empty:
        return "Tabela Silver/transactions nao encontrada. Execute o pipeline primeiro."

    feature_cols = [c for c in [
        "amount", "tx_count_1h", "tx_count_24h", "tx_count_7d",
        "amount_sum_1h", "amount_sum_24h", "merchant_tx_count_24h",
        "merchant_chargeback_rate", "geo_distance_km",
    ] if c in df.columns]

    stats = df[feature_cols].describe().round(4)
    null_rates = df[feature_cols].isnull().mean().round(4).rename("null_rate")

    zero_rates = (df[feature_cols] == 0).mean().round(4).rename("zero_rate")

    result = f"""
**Feature Statistics (amostra: {len(df):,} registros)**

{stats.to_markdown()}

**Null rates e Zero rates por feature:**
{pd.concat([null_rates, zero_rates], axis=1).to_markdown()}

**Alertas:**
"""
    for col in feature_cols:
        if col in df.columns:
            nr = df[col].isnull().mean()
            if nr > 0.30:
                result += f"- ALERTA: {col} tem {nr:.1%} de nulls (acima de 30%)\n"
    if "geo_distance_km" in df.columns:
        geo_null = df["geo_distance_km"].isnull().mean()
        result += f"- INFO: geo_distance_km null rate = {geo_null:.1%} (esperado ~10-20% — primeiras transacoes dos clientes)\n"

    return result


# ─── 3. MLflow — metricas do modelo ──────────────────────────────────────────

@tool("Ler Metricas MLflow")
def ler_mlflow_metricas() -> str:
    """
    Le os ultimos runs do experimento MLflow e retorna metricas do modelo de fraude.
    Use para verificar recall, precision, AUC-PR e threshold em producao.
    Detecta degradacao de performance ao comparar runs.
    """
    try:
        import mlflow
        mlflow.set_tracking_uri(str(BASE_DIR / "mlruns"))
        client = mlflow.tracking.MlflowClient()

        experiment = client.get_experiment_by_name(ML_EXPERIMENT_NAME)
        if experiment is None:
            return f"Experimento '{ML_EXPERIMENT_NAME}' nao encontrado. Execute: python ml/train.py"

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=5,
        )
        if not runs:
            return "Nenhum run encontrado. Execute: python ml/train.py"

        rows = []
        for r in runs:
            m = r.data.metrics
            rows.append({
                "run_id":       r.info.run_id[:8],
                "data":         datetime.fromtimestamp(r.info.start_time / 1000).strftime("%Y-%m-%d %H:%M"),
                "recall":       round(m.get("recall", 0), 4),
                "precision":    round(m.get("precision", 0), 4),
                "f1":           round(m.get("f1", 0), 4),
                "auc_roc":      round(m.get("auc_roc", 0), 4),
                "auc_pr":       round(m.get("auc_pr", 0), 4),
                "threshold":    round(m.get("threshold", 0.30), 4),
                "pred_fraud_rate": round(m.get("pred_fraud_rate", 0), 4),
            })

        df_runs = pd.DataFrame(rows)
        latest = rows[0]

        recall_status = "OK" if latest["recall"] >= 0.70 else "DEGRADADO"
        auc_status    = "OK" if latest["auc_pr"] >= 0.50 else "DEGRADADO"

        return f"""
**MLflow — Experimento: {ML_EXPERIMENT_NAME}**

**Ultimo run ({latest['data']}):**
- Recall:           {latest['recall']:.4f} — Status: {recall_status} (meta: >= 0.70)
- Precision:        {latest['precision']:.4f}
- F1:               {latest['f1']:.4f}
- AUC-ROC:          {latest['auc_roc']:.4f}
- AUC-PR:           {latest['auc_pr']:.4f} — Status: {auc_status} (meta: >= 0.50)
- Threshold:        {latest['threshold']:.4f}
- Pred fraud rate:  {latest['pred_fraud_rate']:.4f} (esperado: ~0.02)

**Historico de runs:**
{df_runs.to_markdown(index=False)}
"""

    except ImportError:
        return "MLflow nao instalado. Execute: pip install mlflow"
    except Exception as e:
        return f"Erro ao ler MLflow: {e}"


# ─── 4. Feature drift ─────────────────────────────────────────────────────────

@tool("Detectar Feature Drift")
def detectar_feature_drift() -> str:
    """
    Compara a distribuicao atual das features da Silver com o baseline de treinamento.
    Detecta drift estatistico que pode indicar degradacao do modelo.
    Usa Z-score para detectar mudancas significativas (|z| > 2 = drift moderado, > 3 = severo).
    """
    df_silver = _read("silver", "transactions", nrows=5000)
    if df_silver.empty:
        return "Silver nao disponivel para analise de drift."

    contract_path = DATA_DIR / "models" / "feature_contract.json"
    if not contract_path.exists():
        return "feature_contract.json nao encontrado. Execute ml/train.py primeiro."

    # Simula baseline com estatisticas esperadas baseadas no gerador
    # Em producao, o baseline viria do snapshot do dataset de treino no MLflow
    BASELINE = {
        "amount":                  {"mean": 450.0,  "std": 800.0},
        "tx_count_1h":             {"mean": 0.3,    "std": 0.8},
        "tx_count_24h":            {"mean": 1.5,    "std": 3.0},
        "tx_count_7d":             {"mean": 5.0,    "std": 8.0},
        "amount_sum_1h":           {"mean": 180.0,  "std": 500.0},
        "amount_sum_24h":          {"mean": 700.0,  "std": 1500.0},
        "merchant_tx_count_24h":   {"mean": 8.0,    "std": 15.0},
        "merchant_chargeback_rate": {"mean": 0.025,  "std": 0.05},
        "geo_distance_km":         {"mean": 500.0,  "std": 2500.0},
    }

    drift_results = []
    for feat, baseline in BASELINE.items():
        if feat not in df_silver.columns:
            continue
        current = df_silver[feat].dropna()
        if len(current) == 0:
            continue
        curr_mean = current.mean()
        curr_std  = current.std()
        z_mean    = abs((curr_mean - baseline["mean"]) / max(baseline["std"], 1e-9))

        severity = "OK"
        if z_mean > 3: severity = "SEVERO"
        elif z_mean > 2: severity = "MODERADO"

        drift_results.append({
            "feature":       feat,
            "baseline_mean": round(baseline["mean"], 4),
            "current_mean":  round(curr_mean, 4),
            "delta_pct":     round((curr_mean - baseline["mean"]) / max(abs(baseline["mean"]), 1e-9) * 100, 1),
            "z_score":       round(z_mean, 2),
            "drift_status":  severity,
        })

    df_drift = pd.DataFrame(drift_results)
    n_severo   = (df_drift["drift_status"] == "SEVERO").sum()
    n_moderado = (df_drift["drift_status"] == "MODERADO").sum()
    status = "CRITICO" if n_severo > 2 else ("ATENCAO" if n_severo > 0 or n_moderado > 3 else "OK")

    return f"""
**Feature Drift Analysis — Status: {status}**
- Features com drift SEVERO:   {n_severo}
- Features com drift MODERADO: {n_moderado}
- Features OK: {len(df_drift) - n_severo - n_moderado}

{df_drift.sort_values('z_score', ascending=False).to_markdown(index=False)}

**Interpretacao do Z-score:**
- |z| <= 2: OK (variacao dentro do esperado)
- |z| > 2: MODERADO (monitorar)
- |z| > 3: SEVERO (retrainamento recomendado)
"""


# ─── 5. Watermarks — frescor dos dados ───────────────────────────────────────

@tool("Ler Watermarks do Pipeline")
def ler_watermarks() -> str:
    """
    Le os watermarks de cada tabela para verificar quando foi a ultima ingestao.
    Use para detectar dados obsoletos (staleness) e gaps no pipeline.
    SLA esperado: dados com menos de 25h de atraso.
    """
    if not WATERMARK_DIR.exists() or not list(WATERMARK_DIR.glob("*.json")):
        return "Nenhum watermark encontrado. O pipeline ainda nao foi executado localmente."

    now = datetime.now(tz=timezone.utc)
    rows = []
    for wm_file in sorted(WATERMARK_DIR.glob("*.json")):
        data = json.loads(wm_file.read_text())
        last = datetime.fromisoformat(data["last_ingested_at"])
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        lag_h = (now - last).total_seconds() / 3600
        status = "CRITICO" if lag_h > 48 else ("ATENCAO" if lag_h > 25 else "OK")
        rows.append({
            "tabela":             data["table"],
            "ultima_ingestao":    last.strftime("%Y-%m-%d %H:%M UTC"),
            "lag_horas":          round(lag_h, 1),
            "status_sla":         status,
        })

    df = pd.DataFrame(rows)
    n_critico = (df["status_sla"] == "CRITICO").sum()
    overall   = "CRITICO" if n_critico > 0 else ("ATENCAO" if (df["status_sla"] == "ATENCAO").sum() > 0 else "OK")

    return f"""
**Pipeline Watermarks — Status geral: {overall}**
SLA: dados com menos de 25h de atraso | Critico: > 48h

{df.to_markdown(index=False)}
"""


# ─── 6. Metricas de contagem por camada ──────────────────────────────────────

@tool("Ler Metricas do Pipeline")
def ler_pipeline_metricas() -> str:
    """
    Conta registros em cada camada (Bronze, Silver, Gold) para verificar
    reducao de volume inesperada entre camadas (pode indicar bug ou problema de qualidade).
    """
    layers = {
        "Bronze": ("bronze", "transactions"),
        "Silver": ("silver", "transactions"),
        "DLQ":    ("silver", "dlq_transactions"),
        "Gold/fraud_metrics":    ("gold", "fraud_metrics"),
        "Gold/risk_scoring":     ("gold", "risk_scoring"),
        "Gold/merchant_health":  ("gold", "merchant_health"),
    }

    rows = []
    for label, (layer, table) in layers.items():
        df = _read(layer, table, nrows=999999)
        rows.append({"camada": label, "registros": len(df), "disponivel": not df.empty})

    df_metrics = pd.DataFrame(rows)

    bronze_count = df_metrics.loc[df_metrics["camada"] == "Bronze", "registros"].values
    silver_count = df_metrics.loc[df_metrics["camada"] == "Silver", "registros"].values
    dlq_count    = df_metrics.loc[df_metrics["camada"] == "DLQ",    "registros"].values

    result = f"""
**Pipeline Volume Metrics:**
{df_metrics.to_markdown(index=False)}
"""
    if len(bronze_count) > 0 and len(silver_count) > 0 and bronze_count[0] > 0:
        rejection = (dlq_count[0] if len(dlq_count) > 0 else 0) / bronze_count[0]
        passthrough = silver_count[0] / bronze_count[0]
        result += f"""
**Bronze → Silver:**
- Pass-through rate: {passthrough:.2%}
- Rejection rate: {rejection:.2%} (limite: {MAX_REJECTION_RATE:.0%})
- Status: {'OK' if rejection <= MAX_REJECTION_RATE else 'ALERTA'}
"""
    return result
