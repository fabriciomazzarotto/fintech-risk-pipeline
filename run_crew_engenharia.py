#!/usr/bin/env python3
"""
Entry point: CrewAI Engineering Crew — 3 agentes de observabilidade do pipeline.
Monitora qualidade de dados, performance do modelo e saude tecnica geral.

Uso:
    python run_crew_engenharia.py
    python run_crew_engenharia.py --output relatorio_eng.md
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env.dev", override=True)

if not os.getenv("ANTHROPIC_API_KEY"):
    print("[ERRO] ANTHROPIC_API_KEY nao encontrada.")
    print("Adicione ao .env.dev: ANTHROPIC_API_KEY=sk-ant-...")
    sys.exit(1)

from crewai import Crew, Process

from crew.agentes_engenharia import data_quality_analyst, lead_engineer, model_monitor
from crew.tarefas_engenharia import (
    tarefa_modelo_monitor,
    tarefa_qualidade_dados,
    tarefa_relatorio_tecnico,
)


def run(output_path: str | None = None) -> str:
    print(f"\n{'═'*60}")
    print(f"  FINTECH ENGINEERING CREW — OBSERVABILIDADE DO PIPELINE")
    print(f"  Data: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Agentes: Data Quality Analyst | Model Monitor | Lead Engineer")
    print(f"{'═'*60}\n")

    crew = Crew(
        agents=[data_quality_analyst, model_monitor, lead_engineer],
        tasks=[tarefa_qualidade_dados, tarefa_modelo_monitor, tarefa_relatorio_tecnico],
        process=Process.sequential,
        verbose=True,
        memory=False,
    )

    result = crew.kickoff()
    output = str(result)

    if output_path:
        Path(output_path).write_text(output, encoding="utf-8")
        print(f"\n  Relatorio salvo em: {output_path}")

    print(f"\n{'═'*60}")
    print(f"  Engineering Crew concluido.")
    print(f"{'═'*60}\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fintech Engineering Crew — Pipeline Observability")
    parser.add_argument("--output", default=None, help="Salva relatorio em arquivo .md")
    args = parser.parse_args()

    relatorio = run(output_path=args.output)
    if not args.output:
        print("\n" + "─" * 60)
        print(relatorio)
