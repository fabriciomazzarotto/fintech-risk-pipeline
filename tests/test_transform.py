from __future__ import annotations

import pytest
from pyspark.sql import functions as F

from pipeline.transform import (
    build_collection_performance,
    build_customer_risk,
    build_fraud_metrics,
    build_merchant_health,
    build_portfolio_overview,
    build_risk_scoring,
)
from tests.conftest import make_customers, make_merchants, make_transactions

# ─── helpers ──────────────────────────────────────────────────────────────────

def _first(df) -> dict:
    rows = df.collect()
    assert rows, "DataFrame vazio"
    return rows[0].asDict()


def _val(df, col: str):
    return _first(df)[col]


def _make_credit_events(spark, rows: str):
    return spark.sql(f"""
        SELECT
            CAST(event_id    AS STRING)    AS event_id,
            CAST(customer_id AS STRING)    AS customer_id,
            CAST(event_type  AS STRING)    AS event_type,
            CAST(amount      AS DOUBLE)    AS amount,
            CAST(days_late   AS INT)       AS days_late,
            CAST(ts          AS TIMESTAMP) AS timestamp
        FROM VALUES {rows}
        AS t(event_id, customer_id, event_type, amount, days_late, ts)
    """)


def _make_fraud_labels(spark, rows: str):
    return spark.sql(f"""
        SELECT
            CAST(transaction_id AS STRING)    AS transaction_id,
            CAST(is_fraud       AS BOOLEAN)   AS is_fraud,
            CAST(fraud_type     AS STRING)    AS fraud_type,
            CAST(detected_ts    AS TIMESTAMP) AS detected_at,
            CAST(confirmed_ts   AS TIMESTAMP) AS confirmed_at
        FROM VALUES {rows}
        AS t(transaction_id, is_fraud, fraud_type, detected_ts, confirmed_ts)
    """)


def _make_silver_tx(spark, rows: str):
    """Transacoes com colunas extras de Silver (velocity + geo)."""
    return spark.sql(f"""
        SELECT
            CAST(transaction_id        AS STRING)    AS transaction_id,
            CAST(customer_id           AS STRING)    AS customer_id,
            CAST(merchant_id           AS STRING)    AS merchant_id,
            CAST(amount                AS DOUBLE)    AS amount,
            CAST(ts                    AS TIMESTAMP) AS timestamp,
            CAST(channel               AS STRING)    AS channel,
            CAST(payment_method        AS STRING)    AS payment_method,
            CAST(status                AS STRING)    AS status,
            CAST(country               AS STRING)    AS country,
            CAST(tx_count_24h          AS INT)       AS tx_count_24h,
            CAST(tx_count_7d           AS INT)       AS tx_count_7d,
            CAST(geo_distance_km       AS DOUBLE)    AS geo_distance_km,
            CAST(ts                    AS TIMESTAMP) AS _ingested_at
        FROM VALUES {rows}
        AS t(transaction_id, customer_id, merchant_id, amount, ts,
             channel, payment_method, status, country,
             tx_count_24h, tx_count_7d, geo_distance_km)
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# fraud_metrics
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildFraudMetrics:

    def test_fraud_rate_correct(self, spark):
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',200.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')
        """)
        df_labels = _make_fraud_labels(spark, """
            ('tx1', true,  'card_not_present', '2024-01-01 11:00:00', NULL),
            ('tx2', false, NULL,               NULL,                  NULL)
        """)
        result = build_fraud_metrics(df_tx, df_labels)
        row = result.filter(F.col("channel") == "mobile").collect()[0].asDict()
        assert abs(row["fraud_rate"] - 0.5) < 0.001

    def test_zero_fraud_rate(self, spark):
        df_tx = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_labels = _make_fraud_labels(spark, "('tx1', false, NULL, NULL, NULL)")
        result = build_fraud_metrics(df_tx, df_labels)
        assert _val(result, "fraud_rate") == 0.0

    def test_chargeback_rate_uses_status(self, spark):
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','chargeback','BR'),
            ('tx2','c2','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')
        """)
        df_labels = _make_fraud_labels(spark, """
            ('tx1', true,  'friendly_fraud', NULL, NULL),
            ('tx2', false, NULL,             NULL, NULL)
        """)
        result = build_fraud_metrics(df_tx, df_labels)
        row = result.collect()[0].asDict()
        assert abs(row["chargeback_rate"] - 0.5) < 0.001

    def test_detection_lag_computed(self, spark):
        df_tx = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_labels = _make_fraud_labels(spark, "('tx1', true, 'card_not_present', '2024-01-01 12:00:00', NULL)")
        result = build_fraud_metrics(df_tx, df_labels)
        row = result.collect()[0].asDict()
        assert abs(row["avg_detection_lag_hours"] - 2.0) < 0.01

    def test_groups_by_channel(self, spark):
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',100.0,'2024-01-01 10:00:00','web','credit','approved','BR')
        """)
        df_labels = _make_fraud_labels(spark, """
            ('tx1', false, NULL, NULL, NULL),
            ('tx2', false, NULL, NULL, NULL)
        """)
        result = build_fraud_metrics(df_tx, df_labels)
        assert result.count() == 2

    def test_no_labels_treated_as_no_fraud(self, spark):
        df_tx = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_labels = spark.sql("""
            SELECT
                CAST(NULL AS STRING) AS transaction_id,
                CAST(NULL AS BOOLEAN) AS is_fraud,
                CAST(NULL AS STRING) AS fraud_type,
                CAST(NULL AS TIMESTAMP) AS detected_at,
                CAST(NULL AS TIMESTAMP) AS confirmed_at
            WHERE 1=0
        """)
        result = build_fraud_metrics(df_tx, df_labels)
        assert _val(result, "fraud_rate") == 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# risk_scoring
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildRiskScoring:

    def _customers(self, spark, cid, credit_score, is_defaulted):
        return make_customers(spark, f"('{cid}',35,{credit_score},'B',365,'BR','SP',{str(is_defaulted).lower()})")

    def _tx(self, spark, cid, tx_count_24h=0, geo=0.0):
        return _make_silver_tx(spark, f"('tx1','{cid}','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR',{tx_count_24h},1,{geo})")

    def _events(self, spark, cid, event_type="payment_on_time"):
        return _make_credit_events(spark, f"('ev1','{cid}','{event_type}',500.0,0,'2024-01-01 10:00:00')")

    def test_low_risk_customer(self, spark):
        cust = self._customers(spark, "c1", 800, False)
        tx   = self._tx(spark, "c1", tx_count_24h=1, geo=0.0)
        ev   = self._events(spark, "c1")
        result = build_risk_scoring(cust, tx, ev)
        row = result.collect()[0].asDict()
        assert row["risk_tier"] == "low"
        assert row["risk_score"] <= 25.0

    def test_defaulted_customer_has_high_score(self, spark):
        cust = self._customers(spark, "c1", 400, True)
        tx   = self._tx(spark, "c1", tx_count_24h=0)
        ev   = self._events(spark, "c1", "default")
        result = build_risk_scoring(cust, tx, ev)
        row = result.collect()[0].asDict()
        assert row["risk_score"] > 50.0

    def test_geo_jump_adds_points(self, spark):
        cust_no_geo  = self._customers(spark, "c1", 700, False)
        cust_geo     = make_customers(spark, "('c1',35,700,'B',365,'BR','SP',false)")
        tx_no_geo = _make_silver_tx(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR',1,1,0.0)")
        tx_geo    = _make_silver_tx(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR',1,1,8000.0)")
        ev = self._events(spark, "c1")
        score_no_geo = build_risk_scoring(cust_no_geo, tx_no_geo, ev).collect()[0]["risk_score"]
        score_geo    = build_risk_scoring(cust_geo,    tx_geo,    ev).collect()[0]["risk_score"]
        assert score_geo > score_no_geo

    def test_risk_tiers_map_correctly(self, spark):
        # credit_score 850, nao inadimplente, sem velocidade → score minimo → low
        cust = make_customers(spark, "('c1',35,850,'A',365,'BR','SP',false)")
        tx   = self._tx(spark, "c1", tx_count_24h=0)
        ev   = self._events(spark, "c1")
        result = build_risk_scoring(cust, tx, ev)
        assert result.collect()[0]["risk_tier"] == "low"

    def test_snapshot_date_is_today(self, spark):
        from datetime import date
        cust = self._customers(spark, "c1", 700, False)
        tx   = self._tx(spark, "c1")
        ev   = self._events(spark, "c1")
        result = build_risk_scoring(cust, tx, ev)
        assert result.collect()[0]["snapshot_date"] == date.today()


# ═══════════════════════════════════════════════════════════════════════════════
# merchant_health
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildMerchantHealth:

    def test_chargeback_rate_actual_computed(self, spark):
        df_merch = make_merchants(spark, "('m1','Shop','5411','BR','high',100.0,0.10)")
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','chargeback','BR'),
            ('tx2','c2','m1',100.0,'2024-01-01 11:00:00','mobile','credit','approved','BR')
        """)
        df_labels = _make_fraud_labels(spark, """
            ('tx1', true,  'friendly_fraud', NULL, NULL),
            ('tx2', false, NULL,             NULL, NULL)
        """)
        result = build_merchant_health(df_merch, df_tx, df_labels)
        row = result.filter(F.col("merchant_id") == "m1").collect()[0].asDict()
        assert abs(row["chargeback_rate_actual"] - 0.5) < 0.001

    def test_fraud_exposure_sums_fraud_amounts(self, spark):
        df_merch = make_merchants(spark, "('m1','Shop','5411','BR','high',100.0,0.10)")
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',300.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',200.0,'2024-01-01 11:00:00','mobile','credit','approved','BR')
        """)
        df_labels = _make_fraud_labels(spark, """
            ('tx1', true,  'card_not_present', NULL, NULL),
            ('tx2', false, NULL,               NULL, NULL)
        """)
        result = build_merchant_health(df_merch, df_tx, df_labels)
        row = result.collect()[0].asDict()
        assert abs(row["fraud_exposure_brl"] - 300.0) < 0.01

    def test_merchant_with_no_transactions_still_appears(self, spark):
        df_merch = make_merchants(spark, "('m_new','NewShop','5411','BR','low',50.0,0.01)")
        df_tx = make_transactions(spark, "('tx1','c1','m_other',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_labels = _make_fraud_labels(spark, "('tx1', false, NULL, NULL, NULL)")
        result = build_merchant_health(df_merch, df_tx, df_labels)
        assert result.filter(F.col("merchant_id") == "m_new").count() == 1


# ═══════════════════════════════════════════════════════════════════════════════
# customer_risk
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildCustomerRisk:

    def test_recency_days_computed(self, spark):
        from datetime import date
        df_cust = make_customers(spark, "('c1',30,700,'B',365,'BR','SP',false)")
        df_tx = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_ev = _make_credit_events(spark, "('ev1','c1','payment_on_time',500.0,0,'2024-01-01 10:00:00')")
        result = build_customer_risk(df_cust, df_tx, df_ev)
        row = result.collect()[0].asDict()
        assert row["recency_days"] >= 0

    def test_frequency_counts_transactions(self, spark):
        df_cust = make_customers(spark, "('c1',30,700,'B',365,'BR','SP',false)")
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c1','m1',200.0,'2024-01-02 10:00:00','mobile','credit','approved','BR')
        """)
        df_ev = _make_credit_events(spark, "('ev1','c1','payment_on_time',500.0,0,'2024-01-01 10:00:00')")
        result = build_customer_risk(df_cust, df_tx, df_ev)
        assert result.collect()[0]["frequency_tx"] == 2

    def test_total_spend_sums_amounts(self, spark):
        df_cust = make_customers(spark, "('c1',30,700,'B',365,'BR','SP',false)")
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c1','m1',200.0,'2024-01-02 10:00:00','mobile','credit','approved','BR')
        """)
        df_ev = _make_credit_events(spark, "('ev1','c1','payment_on_time',500.0,0,'2024-01-01 10:00:00')")
        result = build_customer_risk(df_cust, df_tx, df_ev)
        assert abs(result.collect()[0]["total_spend_brl"] - 300.0) < 0.01


# ═══════════════════════════════════════════════════════════════════════════════
# portfolio_overview
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildPortfolioOverview:

    def test_approval_rate_correct(self, spark):
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',100.0,'2024-01-01 10:00:00','mobile','credit','declined','BR')
        """)
        df_cust = make_customers(spark, """
            ('c1',30,700,'B',365,'BR','SP',false),
            ('c2',35,600,'C',200,'BR','RJ',false)
        """)
        result = build_portfolio_overview(df_tx, df_cust)
        row = result.collect()[0].asDict()
        assert abs(row["approval_rate"] - 0.5) < 0.001

    def test_gmv_only_approved(self, spark):
        df_tx = make_transactions(spark, """
            ('tx1','c1','m1',300.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',200.0,'2024-01-01 10:00:00','mobile','credit','declined','BR')
        """)
        df_cust = make_customers(spark, """
            ('c1',30,700,'B',365,'BR','SP',false),
            ('c2',35,600,'C',200,'BR','RJ',false)
        """)
        result = build_portfolio_overview(df_tx, df_cust)
        row = result.collect()[0].asDict()
        assert abs(row["gmv_brl"] - 300.0) < 0.01

    def test_default_rate_from_customers(self, spark):
        df_tx = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_cust = make_customers(spark, """
            ('c1',30,700,'B',365,'BR','SP',false),
            ('c2',35,400,'D',100,'BR','RJ',true)
        """)
        result = build_portfolio_overview(df_tx, df_cust)
        row = result.collect()[0].asDict()
        assert abs(row["default_rate"] - 0.5) < 0.001


# ═══════════════════════════════════════════════════════════════════════════════
# collection_performance
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildCollectionPerformance:

    def test_recovery_rate_correct(self, spark):
        df_ev = _make_credit_events(spark, """
            ('ev1','c1','default',  1000.0, 90, '2024-01-01 10:00:00'),
            ('ev2','c1','recovery', 500.0,  0,  '2024-02-01 10:00:00')
        """)
        df_cust = make_customers(spark, "('c1',35,400,'D',365,'BR','SP',true)")
        result = build_collection_performance(df_ev, df_cust)
        row = result.collect()[0].asDict()
        assert row["recovery_count"] == 1
        assert row["default_count"] == 1
        assert abs(row["recovery_rate"] - 1.0) < 0.001

    def test_no_recovery_rate_zero(self, spark):
        df_ev = _make_credit_events(spark, "('ev1','c1','default',1000.0,90,'2024-01-01 10:00:00')")
        df_cust = make_customers(spark, "('c1',35,400,'D',365,'BR','SP',true)")
        result = build_collection_performance(df_ev, df_cust)
        row = result.collect()[0].asDict()
        assert row["recovery_count"] == 0
        assert abs(row["recovery_rate"] - 0.0) < 0.001

    def test_days_to_recovery_computed(self, spark):
        df_ev = _make_credit_events(spark, """
            ('ev1','c1','default',  1000.0, 90, '2024-01-01 10:00:00'),
            ('ev2','c1','recovery', 500.0,  0,  '2024-03-01 10:00:00')
        """)
        df_cust = make_customers(spark, "('c1',35,400,'D',365,'BR','SP',true)")
        result = build_collection_performance(df_ev, df_cust)
        row = result.collect()[0].asDict()
        # de 2024-01-01 ate 2024-03-01 = 60 dias
        assert 55 <= row["days_to_recovery"] <= 65

    def test_cohort_default_rate_by_income_bracket(self, spark):
        df_ev = _make_credit_events(spark, """
            ('ev1','c1','default',1000.0,90,'2024-01-01 10:00:00'),
            ('ev2','c2','default',500.0, 60,'2024-01-15 10:00:00')
        """)
        df_cust = make_customers(spark, """
            ('c1',35,400,'D',365,'BR','SP',true),
            ('c2',40,380,'D',200,'BR','RJ',true),
            ('c3',28,700,'B',500,'BR','MG',false)
        """)
        result = build_collection_performance(df_ev, df_cust)
        row_d = result.filter(F.col("income_bracket") == "D").collect()[0].asDict()
        # 2 de 2 clientes D sao inadimplentes → 100%
        assert abs(row_d["cohort_default_rate"] - 1.0) < 0.001
