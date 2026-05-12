# Fintech Risk Pipeline — Playbook Operacional

Guia day-to-day para rodar, monitorar e evoluir o pipeline.

---

## Indice

1. [Variaveis de ambiente](#1-variaveis-de-ambiente)
2. [Pipeline local (dev)](#2-pipeline-local-dev)
3. [Pipeline AWS (prod)](#3-pipeline-aws-prod)
4. [Pipeline Databricks](#4-pipeline-databricks)
5. [CrewAI — Relatorios AI](#5-crewai--relatorios-ai)
6. [Testes](#6-testes)
7. [Troubleshooting](#7-troubleshooting)
8. [Template — Post LinkedIn](#8-template--post-linkedin)

---

## 1. Variaveis de ambiente

O projeto usa tres arquivos `.env` (nunca versionados):

| Arquivo | Quando usar |
|---------|-------------|
| `.env.dev` | Pipeline local, testes, CrewAI |
| `.env.aws` | Glue jobs, Lambda, Step Functions |
| `.env.databricks` | Databricks Jobs, Unity Catalog |

**`.env.dev` minimo para rodar localmente:**
```
PIPELINE_ENV=dev
SHUFFLE_PARTITIONS=4
S3_BUCKET=fintech-pipeline-prod
AWS_DEFAULT_REGION=us-east-2
MLFLOW_TRACKING_URI=mlruns
ANTHROPIC_API_KEY=sk-ant-...   # necessario para CrewAI
```

**`.env.aws` — preencher antes do deploy:**
```
PIPELINE_ENV=aws
SHUFFLE_PARTITIONS=200
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
SNS_TOPIC_ARN=arn:aws:sns:us-east-2:175690104612:fintech-alerts
```

---

## 2. Pipeline local (dev)

### Geracao de dados

```bash
python data/generate_data.py
# Saida: data/raw/*.csv (50K transacoes, ~2% fraude)

# Para escala completa (10M), editar generate_data.py:
# N_TRANSACTIONS = 10_000_000
# N_CUSTOMERS    = 1_000_000
# N_MERCHANTS    = 200_000
```

### Execucao completa

```bash
python main.py
```

### Etapas individuais

```bash
python main.py --only bronze   # CSV -> Bronze Delta
python main.py --only silver   # Bronze -> Silver + velocity features
python main.py --only gold     # Silver -> Gold (6 tabelas)
python main.py --only ml       # Silver + fraud_labels -> XGBoost + MLflow
python main.py --skip-ml       # Bronze -> Silver -> Gold (sem ML)
```

### Verificar resultado

```python
# Inspecionar qualquer camada com pandas
from deltalake import DeltaTable
import pandas as pd

df = DeltaTable("data/silver/transactions").to_pandas()
print(df[["transaction_id", "tx_count_1h", "geo_distance_km", "merchant_risk_tier"]].head(10))

# Ver DLQ
dlq = DeltaTable("data/silver/dlq_transactions").to_pandas()
print(dlq["_rejection_reason"].value_counts())

# Ver MLflow runs
import mlflow
mlflow.set_tracking_uri("mlruns")
runs = mlflow.search_runs(experiment_names=["fintech-fraud-detection"])
print(runs[["run_id", "metrics.recall", "metrics.auc_pr", "params.threshold"]].head())
```

---

## 3. Pipeline AWS (prod)

### Setup inicial (uma vez por conta/regiao)

```bash
PIPELINE_ENV=aws python aws/setup_aws.py
```

Isso cria: S3 bucket, IAM roles, Glue jobs, Step Functions, SNS topic, Crawlers, Lambda.

### Subir scripts Glue

```bash
for script in bronze silver gold diamond; do
  aws s3 cp aws/glue_${script}.py s3://fintech-pipeline-prod/scripts/glue_${script}.py
done
```

### Subir dados raw

```bash
aws s3 cp data/raw/ s3://fintech-pipeline-prod/raw/ --recursive
```

### Treinar modelo e fazer deploy do Lambda

```bash
PIPELINE_ENV=dev python main.py --only ml        # treina localmente
python aws/setup_lambda.py                       # sobe modelo para S3 + cria Lambda
```

### Executar pipeline

```bash
# Via Step Functions (recomendado — tem retry e alertas SNS)
aws stepfunctions start-execution \
  --state-machine-arn arn:aws:states:us-east-2:175690104612:stateMachine:fintech-pipeline-daily

# Via Glue (execucao individual para debug)
aws glue start-job-run --job-name fintech-bronze-job --arguments '{"--S3_BUCKET":"fintech-pipeline-prod"}'
```

### Executar Crawlers (catalogo Athena)

```bash
# Apos o pipeline rodar
aws glue start-crawler --name fintech-diamond-crawler
# Aguardar (2-5 min) e consultar no Athena:
# SELECT * FROM fintech_pipeline.dm_fraud_dashboard LIMIT 10;
```

### Testar Lambda scorer

```bash
aws lambda invoke \
  --function-name fintech-fraud-scorer \
  --payload '{"transaction_id":"tx-test","customer_id":"c-001","merchant_id":"m-001","amount":3500.0,"channel":"mobile","payment_method":"credit","country":"US","velocity":{"tx_count_1h":5,"tx_count_24h":12,"amount_sum_1h":8000.0,"geo_distance_km":8500.0},"customer":{"credit_score":400,"account_age_days":30,"is_defaulted":true},"merchant":{"risk_tier":"high"}}' \
  response.json && cat response.json
```

---

## 4. Pipeline Databricks

### Setup inicial

```bash
# Preencher .env.databricks com DATABRICKS_HOST, DATABRICKS_TOKEN, DATABRICKS_WAREHOUSE_ID
PIPELINE_ENV=databricks \
DATABRICKS_WAREHOUSE_ID=<id> \
python databricks/setup_all.py

# Com execucao imediata de validacao:
python databricks/setup_all.py --trigger
```

### Componentes individuais

```bash
# Apenas subir Gold para Unity Catalog
DATABRICKS_WAREHOUSE_ID=<id> python databricks/upload_gold.py

# Apenas criar Diamond layer
DATABRICKS_WAREHOUSE_ID=<id> python databricks/create_diamond_layer.py

# Criar/atualizar job agendado
DATABRICKS_WAREHOUSE_ID=<id> python databricks/jobs.py
```

---

## 5. CrewAI — Relatorios AI

### Pre-requisito

```bash
# .env.dev deve ter:
ANTHROPIC_API_KEY=sk-ant-...
```

### Business Crew (5 agentes)

```bash
# Relatorio executivo de risco para o board
python run_crew.py

# Salvar em arquivo
python run_crew.py --output docs/relatorio_risco_$(date +%Y%m%d).md
```

**Agentes:** Fraud Analyst → CRO → Merchant Analyst → Compliance (BACEN) → VP Risk (Opus 4.7)

### Engineering Crew (3 agentes)

```bash
# Relatorio tecnico de observabilidade do pipeline
python run_crew_engenharia.py

# Salvar em arquivo
python run_crew_engenharia.py --output docs/relatorio_eng_$(date +%Y%m%d).md
```

**Agentes:** Data Quality Analyst → Model Monitor → Lead Engineer

### Custo estimado por execucao

| Crew | Tokens estimados | Custo USD |
|------|-----------------|-----------|
| Business (4x Sonnet + 1x Opus) | ~50K tokens | ~$0.50-1.00 |
| Engineering (3x Sonnet) | ~30K tokens | ~$0.15-0.30 |

---

## 6. Testes

### Rodar todos

```bash
pytest tests/ -v
# 86 testes | ~3-5 min com SparkSession
```

### Modulos individuais

```bash
pytest tests/test_quality.py   -v  # 32 testes — qualidade de dados
pytest tests/test_features.py  -v  # 26 testes — velocity features + geo
pytest tests/test_transform.py -v  # 28 testes — Gold transformations
```

### Com coverage

```bash
pytest tests/ --cov=pipeline --cov=ml --cov-report=html
open htmlcov/index.html
```

### Smoke test rapido

```bash
# Verifica imports e config sem SparkSession
python -c "from config.settings import get_spark_conf; print(get_spark_conf())"
python -c "from config.schemas import ALL_SCHEMAS; print(list(ALL_SCHEMAS.keys()))"
```

---

## 7. Troubleshooting

### PySpark nao inicia

```
Error: Java gateway process exited before sending its port number
```
**Causa:** Java nao encontrado ou versao errada.
```bash
java -version           # deve ser 17.x
export JAVA_HOME=$(java -XshowSettings:property -version 2>&1 | grep java.home | awk '{print $3}')
```

### Delta Lake nao reconhecido

```
AnalysisException: Unable to infer schema for Delta
```
**Causa:** `--datalake-formats delta` nao configurado (Glue) ou extensions ausentes (local).
```bash
# Verificar settings.py
python -c "from config.settings import get_spark_conf; print(get_spark_conf())"
# Deve mostrar DeltaSparkSessionExtension e DeltaCatalog
```

### MLflow run nao encontrado

```
MlflowException: Could not find experiment with name 'fintech-fraud-detection'
```
**Solucao:** Executar o treino primeiro.
```bash
python main.py --only ml
```

### CrewAI falha com authentication error

```
anthropic.AuthenticationError: 401
```
**Solucao:** Verificar `ANTHROPIC_API_KEY` no `.env.dev`.
```bash
python -c "import os; from dotenv import load_dotenv; load_dotenv('.env.dev'); print(os.getenv('ANTHROPIC_API_KEY', 'NAO ENCONTRADA')[:10])"
```

### Taxa de rejeicao > 30% na Silver

```
ValueError: Taxa de rejeicao 45.0% excede limite de 30%
```
**Causa mais comum:** Schema do CSV gerado nao bate com o schema esperado.
```bash
# Inspecionar o CSV antes de rodar Silver
import pandas as pd
df = pd.read_csv("data/raw/transactions.csv")
print(df["status"].value_counts())  # verificar se ha valores invalidos
print(df["amount"].describe())       # verificar valores negativos
```

### Lambda timeout

```
Task timed out after 10.00 seconds
```
**Causa:** Modelo ou feature_contract nao carregados do S3 (primeiro cold start).
```bash
# Verificar se os artefatos estao no S3
aws s3 ls s3://fintech-pipeline-prod/models/
# Deve mostrar: fraud_detector.json e feature_contract.json
```

---

## 8. Template — Post LinkedIn

```
Acabo de publicar meu 4o projeto enterprise de Data Engineering: Fintech Risk Pipeline.

Um pipeline completo de deteccao de fraude e risco de credito para uma plataforma estilo Nubank.

O que foi construido:

Pipeline de dados
- PySpark 4.0 + Delta Lake 4.0 processando 10M+ transacoes/mes
- Bronze (ingestao append-only) -> Silver (qualidade + velocity features) -> Gold (6 tabelas analiticas) -> Diamond (4 data marts Parquet para Athena)
- Velocity features com window functions: tx_count_1h/24h/7d, geo_distance_km
- DLQ com motivo de rejeicao por registro

Machine Learning
- XGBoost com scale_pos_weight para dados desbalanceados (2% fraude)
- MLflow: tracking de experimentos, model registry, threshold tuning recall-optimized
- Lambda real-time scorer (<100ms) com SNS para alertas high/critical

AWS Infrastructure
- AWS Glue 4.0, Step Functions, Lambda, SNS, Athena, CloudWatch
- 6 alarmes customizados no namespace FintechPipeline

Databricks
- Unity Catalog com 4 schemas (bronze/silver/gold/diamond)
- Jobs API serverless + Statement Execution API
- dm_regulatory_report: metricas BACEN (Resolucao CMN 2682/1999)

CrewAI Multi-Agent
- 5 agentes de negocio: Fraud Analyst, CRO, Merchant Analyst, Compliance BACEN, VP Risk (Opus 4.7)
- 3 agentes de engenharia: Data Quality, Model Monitor, Lead Engineer
- Feature drift detection com Z-score, MLflow monitoring

CI/CD
- GitHub Actions: Python 3.12 + Java 17 + ruff + pytest + MLflow smoke test
- 86 testes com SQL VALUES (compativel com PySpark 4.x no Windows/CI)

O diferencial deste projeto: dominio fintech real. O compliance_analyst reporta metricas do BACEN, o dm_regulatory_report implementa a Resolucao CMN 2682 para classificacao de risco de credito e calculo de provisioning (PCLD). Esse e o tipo de detalhe que diferencia um pipeline generico de um portfolio que conta uma historia de negocio.

GitHub: github.com/fabriciomazzarotto/fintech-risk-pipeline

#DataEngineering #Python #PySpark #DeltaLake #MachineLearning #MLflow #AWS #Databricks #CrewAI #Fintech #Fraud #DataScience #PortfolioProject
```

---

*Ultima atualizacao: 2026-05-09*
