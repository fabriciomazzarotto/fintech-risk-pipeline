"""
Cria Glue Crawlers para catalogar as tabelas no Glue Data Catalog.
Licao aplicada: usar Crawlers (nao CREATE TABLE via SQL no job).
CREATE TABLE USING DELTA LOCATION falha com --enable-glue-datacatalog.
Crawlers criam as tabelas automaticamente apos rodar.
Licao: usar apenas Diamond Parquet para queries Athena — Bronze/Silver/Gold
       ficam no Catalog mas Athena consulta preferencialmente o Diamond Parquet.
"""
from __future__ import annotations

import boto3

from config.settings import AWS_REGION, GLUE_DATABASE, GLUE_ROLE, S3_BUCKET

_BUCKET = S3_BUCKET.replace("s3a://", "").replace("s3://", "")
_ROLE   = f"arn:aws:iam::175690104612:role/{GLUE_ROLE}"

_CRAWLERS = [
    {
        "Name":        "fintech-bronze-crawler",
        "Path":        f"s3://{_BUCKET}/bronze/",
        "TablePrefix": "bronze_",
        "Description": "Bronze Delta tables — append-only raw data",
    },
    {
        "Name":        "fintech-silver-crawler",
        "Path":        f"s3://{_BUCKET}/silver/",
        "TablePrefix": "silver_",
        "Description": "Silver Delta tables — quality validated + velocity features",
    },
    {
        "Name":        "fintech-gold-crawler",
        "Path":        f"s3://{_BUCKET}/gold/",
        "TablePrefix": "gold_",
        "Description": "Gold Delta tables — analytical aggregations",
    },
    {
        # Diamond Parquet: principal alvo de queries Athena
        "Name":        "fintech-diamond-crawler",
        "Path":        f"s3://{_BUCKET}/diamond/",
        "TablePrefix": "dm_",
        "Description": "Diamond Parquet — data marts diretos para Athena (sem configuracao extra)",
    },
]


def create_glue_database(glue) -> None:
    try:
        glue.create_database(DatabaseInput={"Name": GLUE_DATABASE, "Description": "Fintech Risk Pipeline"})
        print(f"  Database criado: {GLUE_DATABASE}")
    except glue.exceptions.AlreadyExistsException:
        print(f"  Database ja existe: {GLUE_DATABASE}")


def create_crawlers() -> None:
    glue = boto3.client("glue", region_name=AWS_REGION)
    create_glue_database(glue)

    print(f"\n{'='*60}")
    print(f"  GLUE CRAWLERS  [database={GLUE_DATABASE}]")
    print(f"{'='*60}\n")

    for cfg in _CRAWLERS:
        try:
            glue.create_crawler(
                Name=        cfg["Name"],
                Role=        _ROLE,
                DatabaseName=GLUE_DATABASE,
                Description= cfg["Description"],
                Targets=     {"S3Targets": [{"Path": cfg["Path"]}]},
                TablePrefix= cfg["TablePrefix"],
                RecrawlPolicy=   {"RecrawlBehavior": "CRAWL_EVERYTHING"},
                SchemaChangePolicy={
                    "UpdateBehavior": "UPDATE_IN_DATABASE",
                    "DeleteBehavior": "LOG",
                },
            )
            print(f"  [OK] {cfg['Name']} → {cfg['Path']}")
        except glue.exceptions.AlreadyExistsException:
            print(f"  [--] {cfg['Name']} ja existe")

    print(f"\n  Para executar os crawlers apos cada pipeline run:")
    for cfg in _CRAWLERS:
        print(f"    aws glue start-crawler --name {cfg['Name']}")
    print()


if __name__ == "__main__":
    create_crawlers()
