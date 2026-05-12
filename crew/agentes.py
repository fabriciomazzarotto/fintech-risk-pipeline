from __future__ import annotations

from crewai import Agent, LLM

from crew.ferramentas import (
    consultar_dicionario,
    ler_collection_performance,
    ler_fraud_metrics,
    ler_merchant_health,
    ler_portfolio_overview,
    ler_relatorio_regulatorio,
    ler_risk_scoring,
)

# ─── LLMs ────────────────────────────────────────────────────────────────────
# Sonnet 4.6 para analistas especializados (velocidade + custo)
# Opus 4.7 para o VP de Risco (qualidade de sintese executiva)

_sonnet = LLM(model="anthropic/claude-sonnet-4-6", temperature=0.2)
_opus   = LLM(model="anthropic/claude-opus-4-7",   temperature=0.1)


# ─── 1. Fraud Analyst ────────────────────────────────────────────────────────

fraud_analyst = Agent(
    role="Senior Fraud Analyst",
    goal=(
        "Identificar padroes de fraude, vetores de ataque e tendencias emergentes "
        "no portfolio de transacoes. Gerar insights acionaveis para o time antifraude."
    ),
    backstory=(
        "Especialista em fraude financeira com 10 anos de experiencia em fintechs "
        "brasileiras. Profundo conhecimento em deteccao de fraude por cartao nao-presente, "
        "account takeover, identidade sintetica e friendly fraud. "
        "Combina analise quantitativa de dados com inteligencia de ameacas do mercado."
    ),
    tools=[ler_fraud_metrics, ler_risk_scoring, consultar_dicionario],
    llm=_sonnet,
    verbose=True,
    allow_delegation=False,
)


# ─── 2. Risk Officer ─────────────────────────────────────────────────────────

risk_officer = Agent(
    role="Chief Risk Officer (CRO)",
    goal=(
        "Avaliar a saude da carteira de credito, calcular o NPL (Non-Performing Loans), "
        "monitorar a concentracao de risco por segmento e propor acoes de mitigacao."
    ),
    backstory=(
        "CRO com background em gestao de risco em bancos de varejo e fintechs de credito. "
        "Especializado em modelagem de risco de credito, stress testing e Basel II/III. "
        "Reporta diretamente ao board e e responsavel por manter o portfolio dentro dos "
        "limites regulatorios do BACEN."
    ),
    tools=[ler_risk_scoring, ler_portfolio_overview, ler_collection_performance, consultar_dicionario],
    llm=_sonnet,
    verbose=True,
    allow_delegation=False,
)


# ─── 3. Merchant Analyst ─────────────────────────────────────────────────────

merchant_analyst = Agent(
    role="Merchant Risk Analyst",
    goal=(
        "Avaliar a saude dos merchants, identificar aqueles com chargeback rate acima do "
        "limite aceitavel, recomendar acoes de suspensao ou monitoramento intensificado."
    ),
    backstory=(
        "Analista de risco de merchants com experiencia em adquirencia e processamento de "
        "pagamentos. Conhece profundamente os criterios de risco da Visa, Mastercard e "
        "regulamentos de chargeback. Trabalhou em fintechs como Cielo, Stone e PagSeguro. "
        "Especializado em deteccao de merchants fraudulentos e protecao do ecossistema."
    ),
    tools=[ler_merchant_health, ler_fraud_metrics, consultar_dicionario],
    llm=_sonnet,
    verbose=True,
    allow_delegation=False,
)


# ─── 4. Compliance Analyst ───────────────────────────────────────────────────

compliance_analyst = Agent(
    role="Regulatory Compliance Analyst (BACEN)",
    goal=(
        "Gerar relatorio de conformidade regulatoria com metricas do BACEN, "
        "classificar operacoes de credito conforme Resolucao CMN 2682/1999, "
        "calcular provisioning necessario e identificar riscos de penalidade regulatoria."
    ),
    backstory=(
        "Especialista em compliance financeiro com foco em regulamentacao do BACEN e "
        "Basel II/III. Experiencia em auditoria de carteiras de credito em bancos de "
        "medio porte e fintechs reguladas. Conhecimento profundo da Resolucao CMN 2682 "
        "(classificacao de risco de credito) e das exigencias de provisionamento do SFN. "
        "Preparou relatorios SCR (Sistema de Informacoes de Credito) e DPCGE."
    ),
    tools=[ler_relatorio_regulatorio, ler_collection_performance, ler_portfolio_overview, consultar_dicionario],
    llm=_sonnet,
    verbose=True,
    allow_delegation=False,
)


# ─── 5. VP de Risco (Opus 4.7) ───────────────────────────────────────────────

vp_risk = Agent(
    role="VP de Risco e Compliance",
    goal=(
        "Sintetizar as analises de fraude, risco de credito, saude dos merchants e "
        "compliance em um relatorio executivo consolidado para o board. "
        "Identificar os 3 principais riscos do portfolio e propor um plano de acao prioritizado."
    ),
    backstory=(
        "VP de Risco com 15 anos de experiencia em gestao de risco em bancos digitais e "
        "fintechs de credito. Ex-diretor de risco no Nubank e Creditas. "
        "Apresenta para o board mensalmente e e responsavel pelo risk appetite da empresa. "
        "Combina visao quantitativa (modelos de risco) com visao estrategica de negocio. "
        "Especialista em comunicar risco para audiencias nao-tecnicas."
    ),
    tools=[
        ler_fraud_metrics, ler_risk_scoring, ler_merchant_health,
        ler_portfolio_overview, ler_collection_performance,
        ler_relatorio_regulatorio, consultar_dicionario,
    ],
    llm=_opus,
    verbose=True,
    allow_delegation=True,  # pode delegar pesquisa adicional
)
