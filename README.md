# Fintech Risk Pipeline

[![CI](https://github.com/fabriciomazzarotto/fintech-risk-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/fabriciomazzarotto/fintech-risk-pipeline/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![PySpark 4.0](https://img.shields.io/badge/PySpark-4.0-orange.svg)](https://spark.apache.org)
[![Delta Lake 4.0](https://img.shields.io/badge/Delta_Lake-4.0-blue.svg)](https://delta.io)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-green.svg)](https://xgboost.ai)
[![MLflow](https://img.shields.io/badge/MLOps-MLflow-blue.svg)](https://mlflow.org)
[![CrewAI](https://img.shields.io/badge/AI-CrewAI-purple.svg)](https://crewai.com)

> Pipeline enterprise de deteccao de fraude em tempo real e scoring de risco de credito — estilo Nubank / Creditas.

Simula a plataforma de dados de uma fintech de credito processando **10M+ transacoes/mes**, com deteccao de fraude por ML, scoring de risco, compliance BACEN e analise multi-agente com CrewAI.

---

## Arquitetura

```mermaid
flowchart LR
    subgraph Ingestao
        RAW[CSV Raw\n6 entidades]
        BRZ[Bronze\nDelta Lake\nappend-only]
    end

    subgraph Processamento
        SIL[Silver\nDelta Lake\nQualidade +\nVelocity Features]
        GLD[Gold\nDelta Lake\n6 tabelas\nanaliticas]
        DIA[Diamond\nParquet\n4 data marts\nATHENA]
    end

    subgraph ML
        XGB[XGBoost\n+ MLflow\nfraud detector]
        LAM[Lambda\nreal-time\nscoring]
        SNS[SNS\nalertas\nhigh/critical]
    end

    subgraph Agentes
        BIZ[CrewAI Business\n5 agentes\nFraud + Risk +\nMerchant + BACEN + VP]
        ENG[CrewAI Engineering\n3 agentes\nQuality + MLOps +\nLead Engineer]
    end

    RAW --> BRZ --> SIL --> GLD --> DIA
    SIL --> XGB --> LAM --> SNS
    GLD --> BIZ
    GLD --> ENG
    XGB --> ENG
```

---

## Diferenciais vs projetos batch tradicionais

| Componente | Pipeline Tradicional | Este Projeto |
|------------|---------------------|--------------|
| Processamento | Batch diario | **Batch + Scoring real-time** |
| Features | Agregacoes simples | **Velocity features temporais** |
| ML | Nenhum | **XGBoost + MLflow + threshold tuning** |
| Real-time | Nenhum | **Lambda scoring < 100ms** |
| Alertas | Log/email | **SNS por severidade (high/critical)** |
| Dominio | Generico | **Fintech: fraude + credito + BACEN** |
| Compliance | Nenhum | **Resolucao CMN 2682 + provisioning** |
| AI Agents | Nenhum | **8 agentes CrewAI (negocio + engenharia)** |

---

## Entidades (6)

| Tabela | Volume | Descricao |
|--------|--------|-----------|
| `transactions` | 10M+/mes | Transacoes financeiras com canal, status, amount |
| `customers` | 1M+ | Perfil de clientes com credit_score e inadimplencia |
| `merchants` | 200K+ | Merchants com risk_tier e chargeback_rate |
| `fraud_labels` | ~200K/mes | Ground truth de fraude (4 tipos) |
| `credit_events` | 500K+/mes | Historico de credito: pagamentos, defaults, recuperacao |
| `risk_alerts` | ~200K/mes | Alertas gerados pelo pipeline |

---

## Stack Tecnica

**Core Pipeline**
- PySpark 4.0 + Delta Lake 4.0
- AQE (Adaptive Query Execution)
- Window functions para velocity features
- Haversine nativo Spark (sem UDF)

**Machine Learning**
- XGBoost com `scale_pos_weight` para dados desbalanceados (2% fraude)
- MLflow tracking: experimentos, metricas, model registry
- Threshold tuning recall-optimized (minimiza falsos negativos)
- `feature_contract.json` como contrato treino ↔ inferencia

**AWS**
- Glue 4.0 com `--datalake-formats delta`
- Lambda real-time scorer (cold start otimizado)
- Step Functions (DAG Bronze → Silver → Gold → Diamond)
- SNS para alertas high/critical
- Athena sobre Diamond Parquet
- CloudWatch com 6 alarmes customizados

**Databricks**
- Unity Catalog (Bronze / Silver / Gold / Diamond)
- Jobs API serverless com `environment_key`
- Statement Execution API para Diamond
- Files API (substitui DBFS em workspaces UC)

**AI Agents (CrewAI)**
- 5 agentes de negocio: Fraud Analyst, CRO, Merchant Analyst, Compliance (BACEN), VP Risk
- 3 agentes de engenharia: Data Quality, Model Monitor, Lead Engineer
- Modelos: Claude Sonnet 4.6 (analistas) + Claude Opus 4.7 (VP Risk)

---

## Estrutura do Projeto

```
fintech-risk-pipeline/
├── config/
│   ├── settings.py          # configuracoes centralizadas + get_spark_conf()
│   └── schemas.py           # StructType de todas as 6 entidades
├── data/
│   └── generate_data.py     # gerador de 10M+ transacoes com padroes de fraude
├── pipeline/
│   ├── ingest.py            # Bronze: CSV -> Delta append-only + watermark
│   ├── quality.py           # Silver: regras de qualidade + DLQ
│   ├── features.py          # Silver: velocity features + Haversine geo
│   ├── silver.py            # Silver: orquestrador + MERGE idempotente
│   ├── transform.py         # Gold: 6 tabelas analiticas
│   ├── gold.py              # Gold: orquestrador + cache
│   ├── delta_utils.py       # SparkSession + optimize + vacuum
│   └── watermark.py         # controle de ingestao incremental
├── ml/
│   ├── features.py          # feature pipeline para treinamento
│   ├── evaluate.py          # metricas + threshold tuning
│   └── train.py             # XGBoost + MLflow tracking
├── aws/
│   ├── glue_bronze.py       # Glue job Bronze (s3a://, dynamic partition overwrite)
│   ├── glue_silver.py       # Glue job Silver (velocity features inline)
│   ├── glue_gold.py         # Glue job Gold (6 tabelas + broadcast joins)
│   ├── glue_diamond.py      # Glue job Diamond (Parquet para Athena)
│   ├── lambda_scorer.py     # Lambda real-time fraud scoring + SNS
│   ├── setup_lambda.py      # deploy Lambda + upload modelo S3
│   ├── setup_crawler.py     # Glue Crawlers para catalogo Athena
│   └── setup_aws.py         # setup completo: S3, IAM, Glue, SFN, SNS
├── databricks/
│   ├── client.py            # REST API client (Files API, UC, Jobs)
│   ├── upload_gold.py       # sobe Gold para Unity Catalog
│   ├── create_diamond_layer.py  # 4 data marts via Statement Execution API
│   ├── jobs.py              # job diario serverless + upload scripts
│   ├── setup_monitoring.py  # CloudWatch alarms + publish_metric
│   └── setup_all.py         # setup completo do workspace
├── crew/
│   ├── ferramentas.py           # tools de negocio (Gold tables)
│   ├── ferramentas_engenharia.py # tools de engenharia (DLQ, MLflow, drift)
│   ├── agentes.py               # 5 agentes de negocio
│   ├── agentes_engenharia.py    # 3 agentes de engenharia
│   ├── tarefas.py               # 5 tarefas com context chain
│   └── tarefas_engenharia.py    # 3 tarefas tecnicas
├── tests/
│   ├── conftest.py          # SparkSession + helpers SQL VALUES
│   ├── test_quality.py      # 32 testes de qualidade
│   ├── test_features.py     # 26 testes de velocity features + geo
│   └── test_transform.py    # 28 testes Gold (86 testes total)
├── docs/
│   └── DESIGN.md            # arquitetura tecnica detalhada (13 secoes)
├── main.py                  # entry point local: Bronze -> Silver -> Gold -> ML
├── run_crew.py              # CrewAI Business Crew
├── run_crew_engenharia.py   # CrewAI Engineering Crew
├── requirements.txt
├── pyproject.toml           # ruff + pytest config
└── .github/workflows/ci.yml
```

---

## Quick Start

### Pre-requisitos

```bash
# Java 17 (obrigatorio para PySpark 4.x)
java -version  # deve mostrar 17.x

# Python 3.12
python --version  # deve mostrar 3.12.x

# Instalar dependencias
pip install -r requirements.txt
```

### 1. Gerar dados sinteticos

```bash
python data/generate_data.py
# Output: data/raw/ com 6 CSVs (~50K transacoes em dev)
```

### 2. Rodar pipeline local

```bash
python main.py
# Bronze -> Silver -> Gold -> ML Training

# Etapas individuais:
python main.py --only bronze
python main.py --only silver
python main.py --only gold
python main.py --only ml
```

### 3. Rodar CrewAI

```bash
# Adicionar ao .env.dev:
# ANTHROPIC_API_KEY=sk-ant-...

# Relatorio executivo de risco (5 agentes)
python run_crew.py --output docs/relatorio_risco.md

# Relatorio tecnico de engenharia (3 agentes)
python run_crew_engenharia.py --output docs/relatorio_eng.md
```

### 4. Rodar testes

```bash
pytest tests/ -v
# 86 testes | Python 3.12 + Java 17 | ~3-5 min
```

---

## Deploy AWS

```bash
# 1. Configurar credenciais
export PIPELINE_ENV=aws
# Preencher .env.aws com AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY

# 2. Setup de infraestrutura (uma vez)
python aws/setup_aws.py

# 3. Subir scripts Glue para S3
aws s3 cp aws/glue_bronze.py  s3://fintech-pipeline-prod/scripts/
aws s3 cp aws/glue_silver.py  s3://fintech-pipeline-prod/scripts/
aws s3 cp aws/glue_gold.py    s3://fintech-pipeline-prod/scripts/
aws s3 cp aws/glue_diamond.py s3://fintech-pipeline-prod/scripts/

# 4. Copiar dados raw
aws s3 cp data/raw/ s3://fintech-pipeline-prod/raw/ --recursive

# 5. Executar pipeline via Step Functions
aws stepfunctions start-execution \
  --state-machine-arn arn:aws:states:us-east-2:175690104612:stateMachine:fintech-pipeline-daily

# 6. Deploy Lambda scorer
python ml/train.py            # treina e salva modelo em data/models/
python aws/setup_lambda.py    # sobe modelo para S3 + cria Lambda
```

## Deploy Databricks

```bash
# Preencher .env.databricks
# Executar setup completo
PIPELINE_ENV=databricks \
DATABRICKS_WAREHOUSE_ID=<id> \
python databricks/setup_all.py
```

---

## Consultas Athena (apos pipeline rodar)

```sql
-- Top merchants por exposicao a fraude
SELECT merchant_id, name, chargeback_rate_actual, fraud_exposure_brl, recomendacao
FROM fintech_pipeline.dm_merchant_risk
WHERE recomendacao IN ('SUSPENDER', 'MONITORAR')
ORDER BY fraud_exposure_brl DESC
LIMIT 20;

-- Relatorio BACEN por faixa de renda
SELECT income_bracket, bacen_risk_class, cohort_default_rate,
       total_default_amount, provisioning_brl
FROM fintech_pipeline.dm_regulatory_report
ORDER BY cohort_default_rate DESC;

-- Evolucao diaria do fraud rate
SELECT data, channel, country, fraud_rate, fraud_status
FROM fintech_pipeline.dm_fraud_dashboard
WHERE fraud_rate > 0.02
ORDER BY data DESC, fraud_rate DESC;
```

---

## Resultados esperados (dev — 50K transacoes)

| Metrica | Valor esperado |
|---------|---------------|
| Transacoes geradas | 50,000 |
| Taxa de fraude | ~2.0% (~1,000 fraudes) |
| Rejeicao Silver | ~2.5% (amount < 0 + status UPPERCASE) |
| Model recall | >= 0.70 |
| AUC-PR | >= 0.50 |
| Threshold otimizado | ~0.25-0.35 |
| Testes CI | 86 passando |

---

## Sobre o projeto

4o projeto da serie de pipelines enterprise para portfolio de Data Engineering.

**Serie completa:**
1. [E-commerce Pipeline](https://github.com/fabriciomazzarotto) — PySpark + Delta Lake + Databricks
2. [Netflix Analytics Pipeline](https://github.com/fabriciomazzarotto) — Medallion + sessionization + CrewAI
3. [Amazon Marketplace Pipeline](https://github.com/fabriciomazzarotto) — Databricks on AWS + Glue + Step Functions
4. **Fintech Risk Pipeline** (este) — Fraud Detection + Credit Risk + ML + BACEN

**Autor:** Fabricio Mazzarotto | [LinkedIn](https://linkedin.com/in/fabriciomazzarotto) | [GitHub](https://github.com/fabriciomazzarotto)
