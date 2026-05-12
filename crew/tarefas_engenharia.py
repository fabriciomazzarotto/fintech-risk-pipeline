from __future__ import annotations

from crewai import Task

from crew.agentes_engenharia import data_quality_analyst, lead_engineer, model_monitor

# ─── Tarefa 1: Data Quality Analyst ──────────────────────────────────────────

tarefa_qualidade_dados = Task(
    description="""
Analise a qualidade dos dados em todas as camadas do pipeline e produza um relatorio tecnico.

**Dados a analisar:**
- Use 'Ler Rejeicoes DLQ' para ver registros rejeitados e motivos
- Use 'Ler Metricas do Pipeline' para ver volumes por camada (Bronze → Silver → Gold)
- Use 'Ler Estatisticas de Features' para verificar null rates e distribuicoes anormais
- Use 'Consultar Dicionario de Dados' para referencia de valores validos

**Foco da analise:**
1. Qual a taxa de rejeicao atual na Silver? Supera o limite de 30%?
2. Quais sao os 3 motivos de rejeicao mais frequentes na DLQ?
3. Existe evidencia de schema drift? (ex: novos valores de status nao previstos)
4. As features de velocidade (tx_count_1h/24h/7d) tem null rates aceitaveis?
5. A geo_distance_km tem null rate esperado (~10-20% para primeiras transacoes)?
6. O volume de registros entre Bronze → Silver → Gold esta consistente?
   (queda > 30% entre camadas pode indicar bug ou problema de qualidade silencioso)
7. Existem features com 100% de nulls? (indica que a feature nao foi calculada)

**Formato do relatorio:**
- Status geral: OK / ATENCAO / CRITICO
- Tabela de metricas de qualidade por camada
- Top 3 problemas identificados com evidencias
- Recomendacoes tecnicas priorizadas (P1/P2/P3)
- Estimativa de impacto no modelo de ML
""",
    expected_output="""
Relatorio de Qualidade de Dados com:
- Status geral (OK / ATENCAO / CRITICO) com justificativa
- Tabela de metricas: taxa de rejeicao, volume por camada, null rates por feature
- Top 3 problemas identificados com exemplos concretos da DLQ
- Impacto estimado na performance do modelo de ML
- Lista de acoes corretivas priorizadas (P1/P2/P3) com responsavel tecnico
""",
    agent=data_quality_analyst,
)


# ─── Tarefa 2: Model Monitor ──────────────────────────────────────────────────

tarefa_modelo_monitor = Task(
    description="""
Monitore a saude do modelo de deteccao de fraude e detecte sinais de degradacao.

**Dados a analisar:**
- Use 'Ler Metricas MLflow' para ver recall, precision, AUC-PR do ultimo treino
- Use 'Detectar Feature Drift' para identificar mudancas de distribuicao nas features
- Use 'Ler Estatisticas de Features' para corroborar o drift detectado
- Use 'Ler Watermarks do Pipeline' para verificar quando os dados foram atualizados

**Foco da analise:**
1. O recall do modelo esta acima de 70%? (meta minima — recall < 70% significa fraudes passando)
2. O AUC-PR esta acima de 0.50? (baseline para dados desbalanceados 2% fraude)
3. Existe feature drift severo (z-score > 3) em alguma feature critica?
   - Features criticas: tx_count_1h, tx_count_24h, geo_distance_km, merchant_chargeback_rate
4. O pred_fraud_rate (taxa de predicao de fraude) esta proximo de 2%?
   - Se muito maior (> 10%): possivel threshold errado ou drift
   - Se muito menor (< 0.5%): possivel dados enviesados ou modelo degradado
5. Ha quanto tempo o modelo nao e retreinado? (verificar data do ultimo run MLflow)
6. O threshold otimizado ainda e adequado para os dados atuais?
7. Existe necessidade de retreinamento imediato?

**Criterios de alerta:**
- CRITICO: recall < 0.60 OU feature drift severo em > 2 features criticas
- ATENCAO: recall < 0.70 OU drift moderado em > 3 features
- OK: todas metricas dentro dos thresholds

**Formato do relatorio:**
- Status do modelo: OK / ATENCAO / CRITICO
- Dashboard de metricas ML (recall, precision, AUC-PR, threshold)
- Relatorio de feature drift com z-scores
- Recomendacao: manter / monitorar / retreinar imediatamente
""",
    expected_output="""
Relatorio de Monitoramento do Modelo com:
- Status do modelo (OK / ATENCAO / CRITICO) com justificativa
- Dashboard de metricas: recall, precision, F1, AUC-ROC, AUC-PR, threshold atual
- Tabela de feature drift com z-scores e classificacao de severidade
- Analise: o modelo esta em producao segura?
- Recomendacao clara: MANTER / MONITORAR (retreinar em N dias) / RETREINAR AGORA
- Acoes tecnicas priorizadas para o time de MLOps
""",
    agent=model_monitor,
)


# ─── Tarefa 3: Lead Engineer — Relatorio Tecnico Consolidado ─────────────────
# context recebe automaticamente os relatorios de qualidade e modelo

tarefa_relatorio_tecnico = Task(
    description="""
Consolide os relatorios do Data Quality Analyst e do Model Monitor em um
Relatorio Tecnico de Engenharia para o time de lideranca tecnica.

**Contexto disponivel:**
Voce tem acesso aos relatorios completos de:
- Data Quality Analyst: qualidade dos dados, DLQ, null rates, volumes por camada
- Model Monitor: performance do modelo, feature drift, recomendacoes de retreinamento

**Dados adicionais a verificar:**
- Use 'Ler Watermarks do Pipeline' para verificar SLA de frescor dos dados
- Use 'Ler Metricas do Pipeline' para confirmar volumes finais

**Estrutura do Relatorio Tecnico:**
1. **Pipeline Health Dashboard** — semaforo por componente:
   - Bronze Ingestion: OK / ATENCAO / CRITICO
   - Silver Quality Gate: OK / ATENCAO / CRITICO
   - Gold Transformations: OK / ATENCAO / CRITICO
   - ML Model: OK / ATENCAO / CRITICO
   - Data Freshness (SLA): OK / ATENCAO / CRITICO

2. **KPIs Tecnicos** — tabela com:
   - Taxa de rejeicao Silver (meta: < 30%)
   - Volume Bronze → Silver (pass-through %)
   - Model recall (meta: >= 70%)
   - Data freshness lag (meta: < 25h)
   - Feature drift status

3. **Incidentes e Alertas** — lista priorizada:
   - P1: Requer atencao imediata (hoje)
   - P2: Requer atencao esta semana
   - P3: Melhorias para o proximo sprint

4. **Acoes Tecnicas** — tabela:
   | Acao | Responsavel | Prazo | Prioridade |

5. **Metricas de SLA do Pipeline**
   - Latencia estimada da ingestao
   - Disponibilidade dos dados por camada

6. **Conclusao do Lead Engineer** — declaracao tecnica resumida
""",
    expected_output="""
Relatorio Tecnico de Engenharia (formato sprint review) com:
- Pipeline Health Dashboard com semaforo por componente
- Tabela de KPIs tecnicos com status vs meta
- Lista de incidentes P1/P2/P3 com evidencias
- Tabela de acoes priorizadas com responsaveis e prazos
- Metricas de SLA: latencia, frescor, disponibilidade
- Conclusao tecnica do Lead Engineer
""",
    agent=lead_engineer,
    context=[tarefa_qualidade_dados, tarefa_modelo_monitor],
)
