#!/usr/bin/env python3
"""Entry point local: Bronze -> Silver -> Gold -> ML."""
from __future__ import annotations

import argparse
import sys
from datetime import datetime


def _section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fintech Risk Pipeline — execucao local")
    parser.add_argument("--use-s3",  action="store_true", help="Usa S3 em vez de paths locais")
    parser.add_argument("--skip-ml", action="store_true", help="Pula treinamento ML")
    parser.add_argument("--raw-dir", default=None,        help="Dir com CSVs raw (default: data/raw)")
    parser.add_argument(
        "--only",
        choices=["bronze", "silver", "gold", "ml"],
        default=None,
        help="Executa apenas a etapa informada",
    )
    args = parser.parse_args()

    start = datetime.now()
    print(f"\nFintech Risk Pipeline  [{start.strftime('%Y-%m-%d %H:%M:%S')}]")
    print(f"  use_s3={args.use_s3} | skip_ml={args.skip_ml} | only={args.only or 'all'}")

    run_all = args.only is None

    try:
        if run_all or args.only == "bronze":
            _section("BRONZE - ingestao raw -> Delta append-only")
            from pipeline.ingest import run_bronze
            run_bronze(raw_dir=args.raw_dir, use_s3=args.use_s3)

        if run_all or args.only == "silver":
            _section("SILVER - qualidade + velocity features + MERGE")
            from pipeline.silver import run_silver
            run_silver(use_s3=args.use_s3)

        if run_all or args.only == "gold":
            _section("GOLD - 6 tabelas analiticas")
            from pipeline.gold import run_gold
            run_gold(use_s3=args.use_s3)

        if (run_all or args.only == "ml") and not args.skip_ml:
            _section("ML - treino XGBoost + MLflow")
            from ml.train import run_training
            run_training(use_s3=args.use_s3)

    except KeyboardInterrupt:
        print("\n  Interrompido pelo usuario.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\n  [ERRO] {exc}", file=sys.stderr)
        raise

    elapsed = (datetime.now() - start).total_seconds()
    print(f"\n  Concluido em {elapsed:.1f}s\n")


if __name__ == "__main__":
    main()
