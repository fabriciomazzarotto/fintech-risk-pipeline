# Fintech Risk Pipeline — Design Tecnico

**Versao:** 1.0 | **Data:** 2026-05-09 | **Autor:** Fabricio Mazzarotto

---

## Indice

1. [Visao Geral](#1-visao-geral)
2. [Arquitetura](#2-arquitetura)
3. [Modelo de Dados](#3-modelo-de-dados)
4. [Bronze Layer](#4-bronze-layer)
5. [Silver Layer + Feature Engineering](#5-silver-layer--feature-engineering)
6. [Gold Layer](#6-gold-layer)
7. [Diamond Layer](#7-diamond-layer)
8. [ML Layer](#8-ml-layer)
9. [Real-time Scoring (Lambda)](#9-real-time-scoring-lambda)
10. [AWS Infrastructure](#10-aws-infrastructure)
11. [Databricks Infrastructure](#11-databricks-infrastructure)
12. [CrewAI Multi-Agent System](#12-crewai-multi-agent-system)
13. [CI/CD e Estrategia de Testes](#13-cicd-e-estrategia-de-testes)

---

## 1. Visao Geral

### Problema

Uma fintech de credito (estilo Nubank/Creditas) precisa:
1. Detectar fraudes em tempo real antes do chargeback
2. Calcular o risco de credito por cliente para limitar exposicao
3. Monitorar a saude dos merchants no ecossistema
4. Reportar metricas regulatorias para o BACEN
5. Gerar relatorios executivos automatizados para o board

### Escala

| Entidade | Volume | Frequencia |
|----------|--------|-----------|
| Transactions | 10M+/mes | Tempo real |
| Customers | 1M+ | Dim (semanal) |
| Merchants | 200K+ | Dim (semanal) |
| Fraud labels | ~200K/mes | Batch diario |
| Credit events | 500K+/mes | Batch diario |
| Risk alerts | ~200K/mes | Near real-time |

### Principais decisoes de design

| Decisao | Escolha | Alternativa descartada | Motivo |
|---------|---------|----------------------|--------|
| Formato de armazenamento | Delta Lake 4.0 | Parquet puro | ACID, time travel, schema evolution |
| ML | XGBoost + scikit-learn | Spark MLlib | Mais maduro para tabular, ecossistema mlflow |
| Real-time | Lambda | Spark Streaming | Latencia < 100ms, custo menor para scoring |
| AI Agents | CrewAI | LangChain | API mais limpa para multi-agent orchestration |
| Batch engine | PySpark 4.0 | Flink/Kafka | Equipe familiar, menor overhead operacional |

---

## 2. Arquitetura

### Fluxo de dados

```
[Fontes Raw — CSV/API]
        |
        v
[Bronze — Delta Lake]     append-only, lineage (_ingested_at, _source_file, _batch_id)
        |
        v
[Silver — Delta Lake]     qualidade validada + velocity features + DLQ
        |
        +-----------> [ML Layer] XGBoost training + MLflow tracking
        |                   |
        v                   v
[Gold — Delta Lake]    [Lambda] real-time scoring via API
   6 tabelas               |
        |                  v
        v              [SNS] alertas high/critical
[Diamond — Parquet]
   4 data marts
        |
        v
   [Athena]  +  [CrewAI Business + Engineering Crews]
```

### Ambientes

| Ambiente | Storage | Engine | Orquestracao |
|----------|---------|--------|-------------|
| Dev local | `data/` (filesystem) | PySpark local[*] | `main.py` |
| AWS | S3 `s3a://` | Glue 4.0 | Step Functions |
| Databricks | Unity Catalog | Databricks Runtime | Jobs API serverless |

---

## 3. Modelo de Dados

### transactions (tabela central — 10M+/mes)

```
transaction_id   STRING  NOT NULL  -- PK
customer_id      STRING  NOT NULL  -- FK -> customers
merchant_id      STRING  NOT NULL  -- FK -> merchants
amount           DECIMAL(12,2) NOT NULL  -- positivo; negativo = erro qualidade
timestamp        TIMESTAMP NOT NULL
channel          STRING  NOT NULL  -- {mobile, web, atm, pos}
payment_method   STRING  NOT NULL  -- {credit, debit, pix}
status           STRING  NOT NULL  -- {approved, declined, reversed, chargeback}
country          STRING            -- codigo ISO2
-- Bronze lineage:
_ingested_at     TIMESTAMP
_source_file     STRING
_batch_id        STRING
-- Particionamento:
data_transacao   DATE    -- derivada de timestamp
```

### customers (dimensao — 1M+)

```
customer_id      STRING  NOT NULL  -- PK
age              INT
credit_score     INT               -- 300-850 (FICO-like)
income_bracket   STRING            -- {A, B, C, D, E}
account_age_days INT
country          STRING
state            STRING
is_defaulted     BOOLEAN NOT NULL
```

### merchants (dimensao — 200K+)

```
merchant_id      STRING  NOT NULL  -- PK
name             STRING
category         STRING            -- MCC code (5411=Supermercado, etc.)
country          STRING
risk_tier        STRING  NOT NULL  -- {low, medium, high, blacklisted}
avg_ticket       DOUBLE
chargeback_rate  DOUBLE            -- historico; Silver adiciona chargeback_rate_actual
```

### fraud_labels

```
transaction_id   STRING   NOT NULL  -- FK -> transactions
is_fraud         BOOLEAN  NOT NULL
fraud_type       STRING             -- {card_not_present, account_takeover, synthetic_identity, friendly_fraud}
detected_at      TIMESTAMP         -- 0.5-48h apos timestamp da transacao
confirmed_at     TIMESTAMP         -- NULL = ainda em investigacao (30% dos casos)
-- Particao:
data_deteccao    DATE               -- derivada de detected_at
```

### Padroes de fraude simulados

| Tipo | Sinal nos dados |
|------|----------------|
| card_not_present | amount > 800 BRL + channel=mobile |
| account_takeover | country diferente do perfil (geo jump) |
| synthetic_identity | merchant blacklisted |
| friendly_fraud | status=chargeback + is_fraud=true |

---

## 4. Bronze Layer

### Design

- **Padrao:** append-only — nunca modifica ou deleta registros
- **Particionamento:** transactions por `data_transacao`, fraud_labels por `data_deteccao`
- **Ingestao incremental:** watermark por tabela (JSON em `data/watermarks/`)
- **Dimensoes:** customers e merchants sao full load (sem timestamp natural)

### Lineage obrigatoria

Cada registro Bronze recebe 3 colunas adicionais:

| Coluna | Proposito |
|--------|-----------|
| `_ingested_at` | Quando o registro entrou no pipeline (UTC) |
| `_source_file` | Caminho do arquivo CSV de origem |
| `_batch_id` | UUID do job — permite reverter um batch especifico |

### Estrategia de escrita

- **Local/Python:** `mode("append")` + incrementalidade por watermark
- **Glue 4.0:** `mode("overwrite")` com `partitionOverwriteMode=dynamic`
  - Sobrescreve apenas as particoes do batch atual
  - Particoes de dias anteriores sao preservadas
  - Razao: MERGE falha com duplicatas em S3 + Glue + Delta (licao Amazon Pipeline)

---

## 5. Silver Layer + Feature Engineering

### Regras de qualidade

| Campo | Regra | Acao |
|-------|-------|------|
| transaction_id, customer_id, merchant_id | NOT NULL | DLQ: null_*_id |
| amount | > 0 | DLQ: invalid_amount |
| status | in {approved, declined, reversed, chargeback} (lowercase) | DLQ: invalid_status |
| channel | in {mobile, web, atm, pos} | DLQ: invalid_channel |
| credit_score | 300-850 | DLQ: invalid_credit_score |
| chargeback_rate | 0.0-1.0 | DLQ: invalid_chargeback_rate |

**MAX_REJECTION_RATE = 0.30** — threshold de seguranca. Se superado, o job falha com ValueError.

### Velocity features (diferencial do projeto)

Calculadas com `Window.rangeBetween` em unix timestamps:

```python
# Window specs (rangeBetween usa segundos)
w_c1h  = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-3600, -1)
w_c24h = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-86400, -1)
w_c7d  = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-604800, -1)
w_m24h = Window.partitionBy("merchant_id").orderBy(ts).rangeBetween(-86400, -1)
```

O `-1` (em vez de `0`) exclui a transacao atual da janela — o modelo precisa do historico ANTES desta transacao.

| Feature | Descricao | Sinal de fraude |
|---------|-----------|----------------|
| tx_count_1h | Transacoes do cliente na ultima hora | > 3 = velocity anomaly |
| tx_count_24h | Transacoes nas ultimas 24h | > 15 = alta atividade |
| tx_count_7d | Transacoes nos ultimos 7 dias | Baseline comportamental |
| amount_sum_1h | Soma dos valores na ultima hora | > R$ 5000 = alto risco |
| amount_sum_24h | Soma dos valores nas ultimas 24h | Baseline financeiro |
| merchant_tx_count_24h | Atividade do merchant em 24h | Merchants anormais |
| merchant_chargeback_rate | Taxa de chargeback cadastrada | > 15% = alto risco |
| geo_distance_km | Distancia entre transacoes consecutivas | > 5000 km = geo anomaly |

### Geo distance — Haversine nativo Spark

```python
# Implementado com F.sin, F.cos, F.asin, F.radians — sem UDF Python
# UDF teria overhead 10-20x por serialization JVM <-> Python
a = F.pow(F.sin(dlat / 2), 2) + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(dlon / 2), 2)
dist = F.lit(6371.0) * 2 * F.asin(F.sqrt(F.least(F.lit(1.0), a)))
```

### MERGE idempotente

Silver usa MERGE (nao overwrite) com deduplicacao previa:

```
1. Dedup por transaction_id (mantém mais recente por _ingested_at)
2. DeltaTable.merge(condition="existing.id = new.id")
   .whenMatchedUpdateAll()   # atualiza status (approved -> chargeback)
   .whenNotMatchedInsertAll() # insere novos
```

Razao: fraud_labels podem chegar com `confirmed_at = NULL` e ser atualizadas depois.

---

## 6. Gold Layer

6 tabelas analiticas recomputadas diariamente (overwrite — Gold nao tem MERGE):

| Tabela | Fonte | Metrica chave |
|--------|-------|--------------|
| `fraud_metrics` | transactions + fraud_labels | fraud_rate por dia/channel/country |
| `risk_scoring` | customers + transactions + credit_events | risk_score (0-100) + risk_tier |
| `merchant_health` | merchants + transactions + fraud_labels | chargeback_rate_actual + fraud_exposure_brl |
| `customer_risk` | customers + transactions + credit_events | RFM adaptado para fintech |
| `portfolio_overview` | transactions + customers | GMV + approval_rate + default_rate |
| `collection_performance` | credit_events + customers | recovery_rate + cohort_default_rate por faixa de renda |

### Risk Score (0-100)

```
risk_score = risk_credit + risk_default + risk_velocity + risk_geo

risk_credit   = (850 - credit_score) / 550 * 40   (0-40 pts)
risk_default  = is_defaulted ? 30 : 0              (0 ou 30 pts)
risk_velocity = min(20, tx_count_24h / 10 * 20)    (0-20 pts)
risk_geo      = geo_distance_km > 5000 ? 10 : 0    (0 ou 10 pts)

risk_tier: low (0-25) | medium (26-50) | high (51-75) | critical (76-100)
```

---

## 7. Diamond Layer

4 data marts Parquet (nao Delta) para consumo direto no Athena:

| Mart | Audiencia | Diferencial |
|------|-----------|-------------|
| `dm_fraud_dashboard` | C-level, time antifraude | fraud_status (NORMAL/ATENCAO/ALERTA/CRITICO) |
| `dm_credit_portfolio` | CFO, diretoria financeira | estimated_loss_brl + portfolio_status |
| `dm_merchant_risk` | Risco operacional | recomendacao (OK/MONITORAR/SUSPENDER/BLOQUEADO) |
| `dm_regulatory_report` | Compliance, auditoria | BACEN risk_class + provisioning_brl (Res. CMN 2682) |

### Por que Parquet no Diamond?

Delta Lake em S3 requer configuracao especial para Athena (manifest files ou Lake Formation). Parquet e reconhecido nativamente pelo Athena — o Glue Crawler cria a tabela, o Athena consulta imediatamente. Para a camada de consumo final, simplicidade > features do Delta.

### Provisioning BACEN (Res. CMN 2682/1999)

```sql
bacen_risk_class = CASE
    WHEN cohort_default_rate = 0    THEN 'AA'  -- 0.0%  provisioning
    WHEN cohort_default_rate < 0.02 THEN 'A'   -- 0.5%
    WHEN cohort_default_rate < 0.05 THEN 'B'   -- 1.0%
    WHEN cohort_default_rate < 0.08 THEN 'C'   -- 3.0%
    ELSE                                 'D'   -- 10.0%
END

provisioning_brl = taxa_bacen * total_default_amount
```

---

## 8. ML Layer

### Problema de ML

Classificacao binaria desbalanceada: 2% fraude vs 98% nao-fraude.

### XGBoost com scale_pos_weight

```python
scale_pos_weight = n_negative / n_positive  # ~49 para 2% de fraude
```

Equivalente ao SMOTE em resultado, mas sem gerar dados sinteticos. Amplifica o gradiente de exemplos de fraude 49x, forcando o modelo a aprender padroes de fraude mesmo com poucos exemplos.

### Threshold tuning — recall-first

Threshold padrao 0.5 e conservador demais para fraude. Estrategia:
1. Computar curva Precision-Recall para todos os thresholds
2. Filtrar: precision >= 0.35 (aceita ate 65% de falsos positivos)
3. Maximizar recall dentro dos thresholds validos

**Razao:** custo de falso negativo (fraude nao detectada) >> custo de falso positivo (transacao legitima bloqueada). Uma fraude de R$ 5000 custa muito mais do que incomodar um cliente com uma transacao bloqueada.

### Feature contract

`data/models/feature_contract.json` e o contrato entre treino e inferencia:
```json
{
  "feature_names": ["amount", "tx_count_1h", ...],
  "n_features": 25,
  "optimal_threshold": 0.2847,
  "label": "is_fraud"
}
```

O Lambda scorer carrega esse arquivo no cold start e garante que as features estao na mesma ordem que o modelo foi treinado.

### MLflow Tracking

Cada run loga:
- **Params:** n_estimators, max_depth, scale_pos_weight, learning_rate
- **Metrics:** recall, precision, F1, AUC-ROC, AUC-PR, threshold, pred_fraud_rate
- **Artifacts:** feature_importance.csv, feature_contract.json, threshold.json
- **Model:** registrado no MLflow Model Registry como `fraud_detector`

---

## 9. Real-time Scoring (Lambda)

### Event format

```json
{
  "transaction_id": "tx-123",
  "amount": 3500.0,
  "channel": "mobile",
  "velocity": {
    "tx_count_1h": 5,
    "geo_distance_km": 8500.0
  },
  "customer": {"credit_score": 400, "is_defaulted": true},
  "merchant": {"risk_tier": "high"}
}
```

A velocity e enviada pelo sistema upstream (pre-calculada na Silver) — a Lambda nao acessa o Spark.

### Response

```json
{
  "fraud_score": 0.8734,
  "is_fraud": true,
  "risk_level": "critical",
  "threshold_used": 0.2847,
  "reasons": ["high_amount", "velocity_1h", "geo_anomaly", "customer_defaulted"]
}
```

### Otimizacao de cold start

- Modelo carregado do S3 apenas no primeiro cold start (variavel global `_model`)
- `MemorySize = 512MB`: suficiente para XGBoost + numpy
- `Timeout = 10s`: velocity features pre-calculadas eliminam queries ao banco
- Para `high` e `critical`: SNS publish apos a resposta (nao bloqueia)

---

## 10. AWS Infrastructure

### Componentes

| Servico | Funcao | Config |
|---------|--------|--------|
| S3 | Storage de todas as camadas + modelos | Versionamento habilitado |
| Glue 4.0 | ETL jobs Bronze/Silver/Gold/Diamond | `--datalake-formats delta`, sem `--conf` |
| Step Functions | Orquestracao diaria | `Bronze -> Silver -> Gold -> Diamond`, retry + SNS |
| Lambda | Real-time scoring | Python 3.12, 512MB, 10s timeout |
| SNS | Alertas de fraude | Topico unico com filtro por `risk_level` |
| CloudWatch | Monitoramento | 6 alarmes no namespace `FintechPipeline` |
| Athena | Queries ad-hoc | Diamond Parquet via Glue Crawler |

### Licoes do Amazon Pipeline aplicadas

1. `s3a://` obrigatorio (nao `s3://`) para Delta Lake no Glue
2. Sem `--conf` nos DefaultArguments — `--datalake-formats delta` e suficiente
3. Crawlers para catalogo, nao `CREATE TABLE` via SQL
4. Diamond em Parquet para Athena nativa
5. `overwrite` com `partitionOverwriteMode=dynamic` no Bronze (nao MERGE)
6. IAM roles com nomes diferentes das roles do Amazon Pipeline

---

## 11. Databricks Infrastructure

### Unity Catalog

```
fintech_catalog
├── bronze/      (tabelas Delta — raw + lineage)
├── silver/      (tabelas Delta — qualidade + features)
├── gold/        (tabelas Parquet — subidas via Files API)
└── diamond/     (tabelas SQL — criadas via Statement Execution API)
```

### Databricks Jobs API — serverless

```json
{
  "tasks": [
    {"task_key": "bronze", "environment_key": "fintech_env"},
    {"task_key": "silver", "depends_on": [{"task_key": "bronze"}]},
    {"task_key": "gold",   "depends_on": [{"task_key": "silver"}]},
    {"task_key": "ml_train",  "depends_on": [{"task_key": "gold"}]},
    {"task_key": "diamond",   "depends_on": [{"task_key": "gold"}]}
  ],
  "environments": [{"environment_key": "fintech_env", "spec": {"dependencies": [...]}}]
}
```

`ml_train` e `diamond` rodam em paralelo (ambos dependem de `gold`).

### APIs utilizadas

| API | Finalidade |
|-----|-----------|
| `/api/2.0/fs/files` | Upload de dados (Files API — substitui DBFS) |
| `/api/2.0/workspace/import` | Upload de scripts Python para o workspace |
| `/api/2.1/unity-catalog/schemas` | Criar schemas (CREATE SCHEMA via SQL pode falhar) |
| `/api/2.0/sql/statements` | Executar SQL (sem `catalog` no payload) |
| `/api/2.1/jobs/create` + `/reset` | Criar ou atualizar job |

---

## 12. CrewAI Multi-Agent System

### Business Crew (5 agentes)

```
fraud_analyst  ──────────────────────────────────────────────┐
risk_officer   ──────────────────────────────────────────────┤
merchant_analyst ────────────────────────────────────────────┤──> vp_risk (Opus 4.7)
compliance_analyst ──────────────────────────────────────────┘
                                                              ↓
                                                    Relatorio Executivo (board)
```

| Agente | Modelo | Foco |
|--------|--------|------|
| fraud_analyst | Sonnet 4.6 | Padroes de fraude, vetores de ataque |
| risk_officer | Sonnet 4.6 | NPL, credit score distribution, provisioning |
| merchant_analyst | Sonnet 4.6 | Chargeback rates, suspensoes, fraud exposure |
| compliance_analyst | Sonnet 4.6 | BACEN CMN 2682, PCLD, classes de risco |
| vp_risk | Opus 4.7 | Sintese executiva para board |

### Engineering Crew (3 agentes)

```
data_quality_analyst ────────────────────────────────────────┐
model_monitor ───────────────────────────────────────────────┤──> lead_engineer
                                                              ↓
                                                  Relatorio Tecnico (sprint review)
```

| Agente | Ferramentas | Monitora |
|--------|-------------|---------|
| data_quality_analyst | DLQ, feature stats, pipeline metrics | Taxa de rejeicao, null rates, volume |
| model_monitor | MLflow metrics, feature drift, watermarks | Recall, AUC-PR, Z-score drift |
| lead_engineer | todas | SLA, latencia, incidentes P1/P2/P3 |

---

## 13. CI/CD e Estrategia de Testes

### Pipelines CI (GitHub Actions)

```
Push/PR
   |
   v
[lint] ruff check + ruff format (Python 3.12)
   |
   v
[test] pytest (86 testes) + coverage 70%+
   |   ├── test_quality.py   (32 testes — DLQ rules, rejection rate)
   |   ├── test_features.py  (26 testes — velocity windows, haversine)
   |   └── test_transform.py (28 testes — Gold aggregations)
   |
   v
[smoke tests]
   ├── MLflow: log_param + log_metric
   └── Data generator: 1000 registros
   |
   v
[summary] markdown table no GitHub Actions UI
```

### SQL VALUES — compatibilidade PySpark 4.x Windows

```python
# Lição aprendida: createDataFrame() requer Python workers
# SQL VALUES roda inteiramente na JVM/Catalyst — sem workers Python

df = spark.sql("""
    SELECT CAST('tx1' AS STRING) AS transaction_id, ...
    FROM VALUES ('tx1', 100.0, ...) AS t(transaction_id, amount, ...)
""")
```

### Coverage por modulo

| Modulo | Coverage meta | Excluido |
|--------|--------------|---------|
| `pipeline/` | >= 70% | nao |
| `ml/` | >= 70% | nao |
| `config/` | >= 70% | nao |
| `aws/` | — | sim (requer AWS) |
| `databricks/` | — | sim (requer conexao) |
| `crew/` | — | sim (requer API key) |

### Java 17 + PySpark 4.x

```yaml
_JAVA_OPTIONS: >-
  --add-opens=java.base/java.lang=ALL-UNNAMED
  --add-opens=java.base/sun.nio.ch=ALL-UNNAMED
  ...
```

Spark usa reflexao para acessar classes internas da JVM. O Java 9+ (module system) restringe esse acesso. Os `--add-opens` concedem permissao explicitamente.

---

*Este documento e mantido junto ao codigo. Qualquer mudanca arquitetural deve ser refletida aqui.*
