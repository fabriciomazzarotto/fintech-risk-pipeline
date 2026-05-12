from __future__ import annotations

import pytest
from pyspark.sql import SparkSession

from config.settings import SPARK_APP_NAME, get_spark_conf


@pytest.fixture(scope="session")
def spark():
    """
    SparkSession compartilhada por toda a suite de testes.
    scope="session" garante criacao unica — startup Spark custa ~10s.
    local[1]: 1 core suficiente para dados de teste pequenos.
    shuffle.partitions=1: elimina overhead de 200 particoes vazias em dev.
    """
    conf = get_spark_conf()
    conf["spark.sql.shuffle.partitions"] = "1"

    builder = SparkSession.builder.appName(f"{SPARK_APP_NAME}_test").master("local[1]")
    for k, v in conf.items():
        builder = builder.config(k, v)

    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


# ─── Helpers SQL VALUES ───────────────────────────────────────────────────────
# PySpark 4.x Windows: createDataFrame() Python pode falhar por workers Python.
# SQL VALUES roda inteiramente na JVM/Catalyst — sem workers Python.

def q(spark, sql: str):
    """Atalho: executa SQL e retorna DataFrame."""
    return spark.sql(sql)


def make_transactions(spark, rows: str, extra_cols: str = "") -> object:
    """
    Cria DataFrame de transacoes a partir de VALUES SQL.
    rows: string com linhas VALUES, ex: "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')"
    """
    return spark.sql(f"""
        SELECT
            CAST(transaction_id AS STRING)   AS transaction_id,
            CAST(customer_id    AS STRING)   AS customer_id,
            CAST(merchant_id    AS STRING)   AS merchant_id,
            CAST(amount         AS DOUBLE)   AS amount,
            CAST(ts             AS TIMESTAMP) AS timestamp,
            CAST(channel        AS STRING)   AS channel,
            CAST(payment_method AS STRING)   AS payment_method,
            CAST(status         AS STRING)   AS status,
            CAST(country        AS STRING)   AS country,
            CAST(ts             AS TIMESTAMP) AS _ingested_at
            {extra_cols}
        FROM VALUES {rows}
        AS t(transaction_id, customer_id, merchant_id, amount, ts,
             channel, payment_method, status, country)
    """)


def make_customers(spark, rows: str) -> object:
    return spark.sql(f"""
        SELECT
            CAST(customer_id      AS STRING)  AS customer_id,
            CAST(age              AS INT)      AS age,
            CAST(credit_score     AS INT)      AS credit_score,
            CAST(income_bracket   AS STRING)   AS income_bracket,
            CAST(account_age_days AS INT)      AS account_age_days,
            CAST(country          AS STRING)   AS country,
            CAST(state            AS STRING)   AS state,
            CAST(is_defaulted     AS BOOLEAN)  AS is_defaulted
        FROM VALUES {rows}
        AS t(customer_id, age, credit_score, income_bracket,
             account_age_days, country, state, is_defaulted)
    """)


def make_merchants(spark, rows: str) -> object:
    return spark.sql(f"""
        SELECT
            CAST(merchant_id     AS STRING) AS merchant_id,
            CAST(name            AS STRING) AS name,
            CAST(category        AS STRING) AS category,
            CAST(country         AS STRING) AS country,
            CAST(risk_tier       AS STRING) AS risk_tier,
            CAST(avg_ticket      AS DOUBLE) AS avg_ticket,
            CAST(chargeback_rate AS DOUBLE) AS chargeback_rate
        FROM VALUES {rows}
        AS t(merchant_id, name, category, country, risk_tier, avg_ticket, chargeback_rate)
    """)
