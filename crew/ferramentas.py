from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from crewai.tools import tool

from config.settings import BASE_DIR, DATA_DIR

# ─── Leitor universal de tabelas Gold / Diamond ───────────────────────────────
# Tenta Delta primeiro (deltalake Python lib — sem Spark).
# Fallback para arquivos .parquet se Delta nao disponivel.

def _read(layer: str, table: str, nrows: int = 1000) -> pd.DataFrame:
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


def _fmt(df: pd.DataFrame, title: str) -> str:
    if df.empty:
        return f"**{title}**: Dados nao disponiveis — execute o pipeline primeiro."
    return f"**{title}** ({len(df)} registros)\n\n{df.to_markdown(index=False)}"


# ─── Tools ────────────────────────────────────────────────────────────────────

@tool("Ler Metricas de Fraude")
def ler_fraud_metrics(top_n: int = 20) -> str:
    """
    Le a tabela fraud_metrics da camada Gold.
    Retorna: fraud_rate, chargeback_rate, detection_lag, fraud_amount por dia/channel/country.
    Use para identificar padroes temporais, canais de alto risco e tendencias de fraude.
    """
    df = _read("gold", "fraud_metrics", nrows=top_n)
    if df.empty:
        return "Dados de fraud_metrics nao encontrados."
    summary = (
        df.sort_values("fraud_rate", ascending=False)
        [["data", "channel", "country", "total_transactions", "fraud_count",
          "fraud_rate", "chargeback_rate", "avg_detection_lag_hours", "fraud_amount_brl"]]
    )
    stats = f"""
**Resumo executivo fraud_metrics:**
- Periodo: {df['data'].min()} a {df['data'].max()}
- Fraudes totais: {df['fraud_count'].sum():,.0f}
- Fraud rate media: {df['fraud_rate'].mean():.4%}
- Maior fraud rate: {df['fraud_rate'].max():.4%} ({df.loc[df['fraud_rate'].idxmax(), 'channel']} / {df.loc[df['fraud_rate'].idxmax(), 'country']})
- Total exposto em fraude: R$ {df['fraud_amount_brl'].sum():,.2f}
- Lag medio de deteccao: {df['avg_detection_lag_hours'].mean():.1f}h
"""
    return stats + "\n\n" + summary.to_markdown(index=False)


@tool("Ler Risk Scoring de Clientes")
def ler_risk_scoring(top_n: int = 50) -> str:
    """
    Le a tabela risk_scoring da camada Gold.
    Retorna: risk_score (0-100), risk_tier, credit_score, is_defaulted por customer.
    Use para avaliar concentracao de risco e clientes criticos.
    """
    df = _read("gold", "risk_scoring", nrows=top_n)
    if df.empty:
        return "Dados de risk_scoring nao encontrados."

    dist = df["risk_tier"].value_counts().to_dict()
    stats = f"""
**Distribuicao de Risk Tiers:**
- low:      {dist.get('low', 0):,} clientes ({dist.get('low', 0)/len(df):.1%})
- medium:   {dist.get('medium', 0):,} clientes ({dist.get('medium', 0)/len(df):.1%})
- high:     {dist.get('high', 0):,} clientes ({dist.get('high', 0)/len(df):.1%})
- critical: {dist.get('critical', 0):,} clientes ({dist.get('critical', 0)/len(df):.1%})

**Score medio:** {df['risk_score'].mean():.1f} | **Score maximo:** {df['risk_score'].max():.1f}
**Clientes inadimplentes:** {df['is_defaulted'].sum():,} ({df['is_defaulted'].mean():.1%})
**Credit score medio:** {df['credit_score'].mean():.0f}
"""
    top_risk = df.nlargest(10, "risk_score")[["customer_id", "risk_score", "risk_tier", "credit_score", "is_defaulted", "tx_count_24h"]]
    return stats + "\n\n**Top 10 clientes de maior risco:**\n" + top_risk.to_markdown(index=False)


@tool("Ler Saude dos Merchants")
def ler_merchant_health(top_n: int = 30) -> str:
    """
    Le a tabela merchant_health da camada Gold.
    Retorna: chargeback_rate_actual, fraud_exposure_brl, risk_tier por merchant.
    Use para identificar merchants a suspender ou monitorar.
    """
    df = _read("gold", "merchant_health", nrows=top_n)
    if df.empty:
        return "Dados de merchant_health nao encontrados."

    tier_dist = df["risk_tier"].value_counts().to_dict()
    stats = f"""
**Resumo executivo merchant_health:**
- Merchants analisados: {len(df):,}
- Distribuicao por tier: {tier_dist}
- Chargeback rate media: {df['chargeback_rate_actual'].mean():.3%}
- Merchants com chargeback > 15%: {(df['chargeback_rate_actual'] > 0.15).sum():,} → candidatos a SUSPENSAO
- Merchants com chargeback > 8%:  {(df['chargeback_rate_actual'] > 0.08).sum():,} → em MONITORAMENTO
- Exposicao total a fraude: R$ {df['fraud_exposure_brl'].sum():,.2f}
"""
    top_risk = (
        df[df["chargeback_rate_actual"].notna()]
        .nlargest(10, "fraud_exposure_brl")
        [["merchant_id", "name", "risk_tier", "chargeback_rate_actual",
          "fraud_exposure_brl", "total_transactions"]]
    )
    return stats + "\n\n**Top 10 merchants por exposicao a fraude:**\n" + top_risk.to_markdown(index=False)


@tool("Ler Portfolio Overview")
def ler_portfolio_overview(top_n: int = 30) -> str:
    """
    Le a tabela portfolio_overview da camada Gold.
    Retorna: GMV, approval_rate, default_rate, active_customers por dia.
    Use para avaliar saude geral da carteira de credito.
    """
    df = _read("gold", "portfolio_overview", nrows=top_n)
    if df.empty:
        return "Dados de portfolio_overview nao encontrados."

    stats = f"""
**Resumo executivo portfolio_overview:**
- GMV total: R$ {df['gmv_brl'].sum():,.2f}
- Approval rate media: {df['approval_rate'].mean():.2%}
- Decline rate media:  {df['decline_rate'].mean():.2%}
- Chargeback rate media: {df['chargeback_rate'].mean():.3%}
- Default rate atual: {df['default_rate'].iloc[-1]:.3%} (snapshot mais recente)
- Clientes ativos: {df['active_customers'].max():,}
- Total de clientes: {df['total_customers'].max():,}
"""
    return stats + "\n\n" + df.sort_values("data", ascending=False).head(10).to_markdown(index=False)


@tool("Ler Performance de Cobranca")
def ler_collection_performance(top_n: int = 20) -> str:
    """
    Le a tabela collection_performance da camada Gold.
    Retorna: recovery_rate, days_to_recovery, cohort_default_rate por income_bracket.
    Use para avaliar eficiencia de cobranca e risco por faixa de renda.
    """
    df = _read("gold", "collection_performance", nrows=top_n)
    if df.empty:
        return "Dados de collection_performance nao encontrados."

    stats = f"""
**Resumo executivo collection_performance:**
- Recovery rate media: {df['recovery_rate'].mean():.2%}
- Dias medios para recuperacao: {df['days_to_recovery'].mean():.0f} dias
- Total em default: R$ {df['total_default_amount'].sum():,.2f}
- Total recuperado: R$ {df['total_recovered_amount'].sum():,.2f}
- Perda liquida estimada: R$ {(df['total_default_amount'].sum() - df['total_recovered_amount'].sum()):,.2f}
"""
    cohort = df[["income_bracket", "cohort_size", "cohort_default_rate", "recovery_rate", "days_to_recovery"]].drop_duplicates("income_bracket")
    return stats + "\n\n**Default rate por faixa de renda:**\n" + cohort.sort_values("cohort_default_rate", ascending=False).to_markdown(index=False)


@tool("Ler Relatorio Regulatorio BACEN")
def ler_relatorio_regulatorio(top_n: int = 10) -> str:
    """
    Le o data mart dm_regulatory_report da camada Diamond.
    Retorna: bacen_risk_class, provisioning_brl, net_loss_brl por income_bracket.
    Use para reportar metricas de compliance BACEN (Resolucao CMN 2682/1999).
    """
    df = _read("diamond", "dm_regulatory_report", nrows=top_n)
    if df.empty:
        # fallback para Gold
        df = _read("gold", "collection_performance", nrows=top_n)
        if df.empty:
            return "Dados regulatorios nao encontrados."

    prov_col = "provisioning_brl" if "provisioning_brl" in df.columns else None
    class_col = "bacen_risk_class"  if "bacen_risk_class"  in df.columns else None

    stats = f"""
**Relatorio BACEN — Resolucao CMN 2682/1999:**
- Total de default: R$ {df.get('total_default_amount', pd.Series([0])).sum():,.2f}
- Total recuperado: R$ {df.get('total_recovered_amount', pd.Series([0])).sum():,.2f}
"""
    if prov_col and prov_col in df.columns:
        stats += f"- Provisioning total recomendado: R$ {df[prov_col].sum():,.2f}\n"
    if class_col and class_col in df.columns:
        stats += f"- Classes de risco: {df[class_col].value_counts().to_dict()}\n"

    return stats + "\n\n" + df.to_markdown(index=False)


@tool("Consultar Dicionario de Dados")
def consultar_dicionario(entidade: str = "transactions") -> str:
    """
    Consulta o dicionario de dados do projeto para obter schema, valores validos e distribuicoes.
    Previne alucinacoes sobre nomes de colunas, tipos e ranges.
    entidade: transactions | customers | merchants | fraud_labels | credit_events | risk_alerts
    """
    dict_path = DATA_DIR / "dicionario_dados.json"
    if not dict_path.exists():
        return "Dicionario de dados nao encontrado."
    data = json.loads(dict_path.read_text(encoding="utf-8"))
    entidades = data.get("entidades", {})
    if entidade in entidades:
        return f"**{entidade}:**\n```json\n{json.dumps(entidades[entidade], indent=2, ensure_ascii=False)}\n```"
    return f"Entidade '{entidade}' nao encontrada. Disponíveis: {list(entidades.keys())}"
