from __future__ import annotations

from crewai import Task

from crew.agentes import (
    compliance_analyst,
    fraud_analyst,
    merchant_analyst,
    risk_officer,
    vp_risk,
)

# ─── Tarefa 1: Fraud Analyst ──────────────────────────────────────────────────

tarefa_fraude = Task(
    description="""
Analise os dados de fraude da plataforma fintech e produza um relatorio detalhado.

**Dados a analisar:**
- Utilize a ferramenta 'Ler Metricas de Fraude' para obter fraud_rate, chargeback_rate e detection_lag
- Utilize 'Ler Risk Scoring de Clientes' para identificar clientes de maior risco
- Consulte o dicionario de dados para referencia sobre os tipos de fraude

**Foco da analise:**
1. Qual o fraud rate atual e como compara com a meta de 2%?
2. Quais canais (mobile/web/atm/pos) concentram mais fraudes?
3. Quais paises apresentam maior exposicao a fraudes (especialmente geo jumps)?
4. Qual o fraud type mais frequente (card_not_present, account_takeover, synthetic_identity, friendly_fraud)?
5. O tempo medio de deteccao (detection_lag) esta dentro do SLA de 48h?
6. Quais clientes criticos (risk tier = critical) merecem bloqueio preventivo?

**Formato do relatorio:**
- Headline com o status geral (NORMAL / ATENCAO / ALERTA / CRITICO)
- KPIs principais em tabela
- Top 3 vetores de ataque identificados
- Recomendacoes priorizadas (P1/P2/P3)
""",
    expected_output="""
Relatorio de Fraude com:
- Status geral e headline
- Tabela de KPIs (fraud_rate, chargeback_rate, detection_lag, fraud_amount_brl)
- Analise por canal e pais
- Top 3 vetores de ataque com evidencias dos dados
- Lista priorizada de acoes recomendadas (P1/P2/P3)
- Clientes criticos para revisao imediata
""",
    agent=fraud_analyst,
)


# ─── Tarefa 2: Risk Officer ───────────────────────────────────────────────────

tarefa_risco = Task(
    description="""
Avalie a saude da carteira de credito e produza o relatorio de risco do portfolio.

**Dados a analisar:**
- Utilize 'Ler Risk Scoring de Clientes' para distribuicao de risk tiers
- Utilize 'Ler Portfolio Overview' para GMV, approval_rate e default_rate
- Utilize 'Ler Performance de Cobranca' para recovery_rate e cohort_default_rate
- Consulte o dicionario para referencia sobre credit_score e is_defaulted

**Foco da analise:**
1. Qual a distribuicao atual de clientes por risk_tier (low/medium/high/critical)?
2. O default_rate esta dentro do limite de 5%? Qual a tendencia?
3. Qual o GMV e qual a taxa de aprovacao de transacoes?
4. A recovery_rate esta acima de 60%? Quais faixas de renda tem pior performance?
5. Qual o NLP (Non-Performing Loans) estimado e a perda esperada?
6. Existem concentracoes de risco que excedem o risk appetite?

**Formato do relatorio:**
- Dashboard de KPIs de credito
- Analise de concentracao de risco por segmento
- Estimativa de NLP e loss provision
- Recomendacoes de ajuste na politica de credito
""",
    expected_output="""
Relatorio de Risco de Credito com:
- Dashboard de KPIs (GMV, approval_rate, default_rate, recovery_rate)
- Distribuicao de clientes por risk_tier com analise de concentracao
- Estimativa de NLP e perda esperada (loss provision)
- Analise de cohort por faixa de renda
- Recomendacoes de politica de credito priorizadas
""",
    agent=risk_officer,
)


# ─── Tarefa 3: Merchant Analyst ───────────────────────────────────────────────

tarefa_merchants = Task(
    description="""
Avalie a saude dos merchants e identifique riscos operacionais no ecossistema.

**Dados a analisar:**
- Utilize 'Ler Saude dos Merchants' para chargeback_rate_actual, fraud_exposure e risk_tier
- Utilize 'Ler Metricas de Fraude' para correlacionar fraudes com categorias de merchants (MCC)
- Consulte o dicionario para referencia sobre risk_tiers e chargeback_rate

**Foco da analise:**
1. Quantos merchants tem chargeback_rate_actual > 15% (threshold de suspensao)?
2. Quantos merchants tem chargeback_rate_actual > 8% (threshold de monitoramento)?
3. Quais merchants blacklisted ainda estao processando transacoes?
4. Qual a exposicao total a fraude (fraud_exposure_brl) nos top 10 merchants?
5. Existe discrepancia entre o risk_tier cadastrado e o chargeback_rate_actual?
   (ex: merchant cadastrado como 'low' com chargeback alto = possivel fraude de credenciamento)
6. Quais categorias MCC concentram maior risco?

**Formato do relatorio:**
- Lista de merchants para SUSPENSAO IMEDIATA (chargeback > 15%)
- Lista de merchants para MONITORAMENTO INTENSIVO (chargeback > 8%)
- Alertas de discrepancia entre tier cadastrado e comportamento real
- Recomendacoes de acao por merchant
""",
    expected_output="""
Relatorio de Saude de Merchants com:
- Lista prioritizada de merchants para suspensao (com justificativa e evidencias)
- Lista de merchants em monitoramento
- Analise de discrepancias de risk_tier (fraude de credenciamento)
- Exposicao financeira total por categoria de risco
- Recomendacoes operacionais para equipe de Merchant Risk
""",
    agent=merchant_analyst,
)


# ─── Tarefa 4: Compliance Analyst ────────────────────────────────────────────

tarefa_compliance = Task(
    description="""
Gere o relatorio de conformidade regulatoria com metricas do BACEN.

**Dados a analisar:**
- Utilize 'Ler Relatorio Regulatorio BACEN' para bacen_risk_class e provisioning_brl
- Utilize 'Ler Performance de Cobranca' para recovery_rate e cohort_default_rate por faixa
- Utilize 'Ler Portfolio Overview' para default_rate geral
- Consulte o dicionario para entender a estrutura dos dados de credito

**Foco da analise:**
1. Qual a classificacao de risco por faixa de renda (AA / A / B / C / D) conforme CMN 2682?
2. Qual o provisionamento total recomendado (provisioning_brl)?
3. O NPL (default_rate) esta dentro dos limites recomendados pelo BACEN?
4. Existem concentracoes de risco em faixas D que possam gerar exigencia de capital adicional?
5. Qual a perda liquida (net_loss_brl) atual e projecao de recuperacao?
6. Ha necessidade de constituicao adicional de provisao (PCLD - Provisao para Creditos de Liquidacao Duvidosa)?

**Formato do relatorio:**
- Classificacao de carteira por Resolucao CMN 2682/1999
- Calculo de PCLD por faixa de risco
- Status de conformidade BACEN (CONFORME / EM MONITORAMENTO / PENDENTE DE ACAO)
- Alertas regulatorios e prazo para adequacao
""",
    expected_output="""
Relatorio de Compliance BACEN com:
- Tabela de classificacao por Resolucao CMN 2682 (classes AA ate D)
- Calculo de PCLD (provisioning) por classe de risco
- Status geral de conformidade regulatoria
- Alertas de risco regulatorio com prazo de adequacao
- Recomendacoes para a diretoria de compliance
""",
    agent=compliance_analyst,
)


# ─── Tarefa 5: VP de Risco — Relatorio Executivo ──────────────────────────────
# context recebe automaticamente as saidas de todas as tarefas anteriores

tarefa_executiva = Task(
    description="""
Sintetize as analises dos especialistas e produza o Relatorio Executivo de Risco para o board.

**Contexto disponivel:**
Voce tem acesso aos relatorios completos de:
- Fraud Analyst: padroes de fraude e vetores de ataque
- CRO: saude da carteira e risco de credito
- Merchant Analyst: saude dos merchants e riscos operacionais
- Compliance Analyst: conformidade BACEN e provisioning

**Estrutura do Relatorio Executivo:**
1. **Headline Executivo** — status geral em 2 linhas (VERDE/AMARELO/LARANJA/VERMELHO)
2. **Scorecard de KPIs** — 8 metricas criticas com status (On Track / At Risk / Off Track)
3. **Top 3 Riscos** — os 3 maiores riscos identificados com:
   - Descricao do risco
   - Impacto financeiro estimado
   - Probabilidade (Alta/Media/Baixa)
   - Acao recomendada
4. **Plano de Acao** — tabela com acoes priorizadas (P1 urgente, P2 importante, P3 estrategico)
5. **Projecao** — outlook para os proximos 30 dias
6. **Assinatura do VP** — declaracao de responsabilidade

**Tom:** Executivo, direto, orientado a decisoes. Evite jargoes tecnicos excessivos.
O board quer saber: 'Qual o risco? Quanto custa? O que estamos fazendo?'
""",
    expected_output="""
Relatorio Executivo de Risco (formato board-ready) com:
- Headline de status (1 paragrafo)
- Scorecard de 8 KPIs criticos com indicador de status
- Top 3 riscos com impacto financeiro e plano de mitigacao
- Tabela de plano de acao priorizado (P1/P2/P3) com responsaveis e prazos
- Outlook dos proximos 30 dias
- Conclusao executiva e declaracao do VP
""",
    agent=vp_risk,
    context=[tarefa_fraude, tarefa_risco, tarefa_merchants, tarefa_compliance],
)
