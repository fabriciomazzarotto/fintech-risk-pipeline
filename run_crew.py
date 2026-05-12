#!/usr/bin/env python3
"""
Entry point: CrewAI Business Crew — 5 agentes de risco e compliance.
Gera relatorio executivo consolidado a partir das tabelas Gold/Diamond.

Uso:
    python run_crew.py
    python run_crew.py --output relatorio_risco.md
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env.dev", override=True)

# ANTHROPIC_API_KEY deve estar no .env.dev ou como variavel de ambiente
if not os.getenv("ANTHROPIC_API_KEY"):
    print("[ERRO] ANTHROPIC_API_KEY nao encontrada.")
    print("Adicione ao .env.dev: ANTHROPIC_API_KEY=sk-ant-...")
    sys.exit(1)

from crewai import Crew, Process

from crew.agentes import (
    compliance_analyst,
    fraud_analyst,
    merchant_analyst,
    risk_officer,
    vp_risk,
)
from crew.tarefas import (
    tarefa_compliance,
    tarefa_executiva,
    tarefa_fraude,
    tarefa_merchants,
    tarefa_risco,
)


def run(output_path: str | None = None) -> str:
    print(f"\n{'═'*60}")
    print(f"  FINTECH RISK CREW — ANALISE DE RISCO E COMPLIANCE")
    print(f"  Data: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Agentes: Fraud Analyst | CRO | Merchant Analyst | Compliance | VP Risk")
    print(f"{'═'*60}\n")

    crew = Crew(
        agents=[fraud_analyst, risk_officer, merchant_analyst, compliance_analyst, vp_risk],
        tasks=[tarefa_fraude, tarefa_risco, tarefa_merchants, tarefa_compliance, tarefa_executiva],
        process=Process.sequential,
        verbose=True,
        memory=False,   # sem memoria entre execucoes (cada run e independente)
    )

    result = crew.kickoff()
    output = str(result)

    if output_path:
        Path(output_path).write_text(output, encoding="utf-8")
        print(f"\n  Relatorio salvo em: {output_path}")

    print(f"\n{'═'*60}")
    print(f"  Crew concluido.")
    print(f"{'═'*60}\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fintech Risk Crew — Business Agents")
    parser.add_argument("--output", default=None, help="Salva relatorio em arquivo .md")
    args = parser.parse_args()

    relatorio = run(output_path=args.output)
    if not args.output:
        print("\n" + "─" * 60)
        print(relatorio)
