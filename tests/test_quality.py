from __future__ import annotations

import pytest
from pyspark.sql import functions as F

from pipeline.quality import check_rejection_rate, validate_table
from tests.conftest import make_customers, make_merchants, make_transactions

# ─── helpers locais ───────────────────────────────────────────────────────────

def _reason(df):
    """Extrai o _rejection_reason da primeira linha."""
    from pipeline.quality import _RULE_FNS
    return None  # nao usado diretamente — ver abaixo


def _apply(spark, table, df):
    clean, rejected = validate_table(df, table)
    return clean, rejected


def _rejected_reasons(rejected_df):
    return [r["_rejection_reason"] for r in rejected_df.collect()]


# ═══════════════════════════════════════════════════════════════════════════════
# transactions
# ═══════════════════════════════════════════════════════════════════════════════

class TestTransactionsQuality:

    def test_valid_transaction_passes(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        clean, rejected = _apply(spark, "transactions", df)
        assert clean.count() == 1
        assert rejected.count() == 0

    def test_negative_amount_rejected(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',-50.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        _, rejected = _apply(spark, "transactions", df)
        assert rejected.count() == 1
        assert _rejected_reasons(rejected) == ["invalid_amount"]

    def test_zero_amount_rejected(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',0.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        _, rejected = _apply(spark, "transactions", df)
        assert rejected.count() == 1
        assert _rejected_reasons(rejected) == ["invalid_amount"]

    def test_uppercase_status_rejected(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','APPROVED','BR')")
        _, rejected = _apply(spark, "transactions", df)
        assert rejected.count() == 1
        assert _rejected_reasons(rejected) == ["invalid_status"]

    def test_unknown_status_rejected(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','pending','BR')")
        _, rejected = _apply(spark, "transactions", df)
        assert _rejected_reasons(rejected) == ["invalid_status"]

    def test_invalid_channel_rejected(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','branch','credit','approved','BR')")
        _, rejected = _apply(spark, "transactions", df)
        assert _rejected_reasons(rejected) == ["invalid_channel"]

    def test_invalid_payment_method_rejected(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','crypto','approved','BR')")
        _, rejected = _apply(spark, "transactions", df)
        assert _rejected_reasons(rejected) == ["invalid_payment_method"]

    def test_all_valid_statuses_pass(self, spark):
        for status in ("approved", "declined", "reversed", "chargeback"):
            df = make_transactions(spark, f"('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','{status}','BR')")
            clean, rejected = _apply(spark, "transactions", df)
            assert clean.count() == 1, f"status '{status}' deveria ser valido"

    def test_all_valid_channels_pass(self, spark):
        for channel in ("mobile", "web", "atm", "pos"):
            df = make_transactions(spark, f"('tx1','c1','m1',100.0,'2024-01-01 10:00:00','{channel}','credit','approved','BR')")
            clean, rejected = _apply(spark, "transactions", df)
            assert clean.count() == 1, f"channel '{channel}' deveria ser valido"

    def test_multiple_errors_first_reason_wins(self, spark):
        # amount negativo E status invalido — deve retornar invalid_amount (primeiro na cadeia)
        df = make_transactions(spark, "('tx1','c1','m1',-100.0,'2024-01-01 10:00:00','mobile','credit','APPROVED','BR')")
        _, rejected = _apply(spark, "transactions", df)
        assert _rejected_reasons(rejected) == ["invalid_amount"]

    def test_clean_df_has_no_rejection_column(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        clean, _ = _apply(spark, "transactions", df)
        assert "_rejection_reason" not in clean.columns

    def test_mixed_batch_splits_correctly(self, spark):
        df = make_transactions(spark, """
            ('tx1','c1','m1', 100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',-50.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx3','c3','m1', 200.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')
        """)
        clean, rejected = _apply(spark, "transactions", df)
        assert clean.count() == 2
        assert rejected.count() == 1


# ═══════════════════════════════════════════════════════════════════════════════
# customers
# ═══════════════════════════════════════════════════════════════════════════════

class TestCustomersQuality:

    def test_valid_customer_passes(self, spark):
        df = make_customers(spark, "('c1',30,700,'B',365,'BR','SP',false)")
        clean, rejected = _apply(spark, "customers", df)
        assert clean.count() == 1
        assert rejected.count() == 0

    def test_credit_score_below_300_rejected(self, spark):
        df = make_customers(spark, "('c1',30,299,'B',365,'BR','SP',false)")
        _, rejected = _apply(spark, "customers", df)
        assert _rejected_reasons(rejected) == ["invalid_credit_score"]

    def test_credit_score_above_850_rejected(self, spark):
        df = make_customers(spark, "('c1',30,851,'B',365,'BR','SP',false)")
        _, rejected = _apply(spark, "customers", df)
        assert _rejected_reasons(rejected) == ["invalid_credit_score"]

    def test_credit_score_boundary_300_passes(self, spark):
        df = make_customers(spark, "('c1',30,300,'B',365,'BR','SP',false)")
        clean, _ = _apply(spark, "customers", df)
        assert clean.count() == 1

    def test_credit_score_boundary_850_passes(self, spark):
        df = make_customers(spark, "('c1',30,850,'B',365,'BR','SP',false)")
        clean, _ = _apply(spark, "customers", df)
        assert clean.count() == 1

    def test_invalid_age_rejected(self, spark):
        df = make_customers(spark, "('c1',15,700,'B',365,'BR','SP',false)")
        _, rejected = _apply(spark, "customers", df)
        assert _rejected_reasons(rejected) == ["invalid_age"]


# ═══════════════════════════════════════════════════════════════════════════════
# merchants
# ═══════════════════════════════════════════════════════════════════════════════

class TestMerchantsQuality:

    def test_valid_merchant_passes(self, spark):
        df = make_merchants(spark, "('m1','Shop','5411','BR','low',100.0,0.01)")
        clean, rejected = _apply(spark, "merchants", df)
        assert clean.count() == 1

    def test_invalid_risk_tier_rejected(self, spark):
        df = make_merchants(spark, "('m1','Shop','5411','BR','unknown',100.0,0.01)")
        _, rejected = _apply(spark, "merchants", df)
        assert _rejected_reasons(rejected) == ["invalid_risk_tier"]

    def test_blacklisted_tier_passes(self, spark):
        df = make_merchants(spark, "('m1','Shop','5411','BR','blacklisted',100.0,0.40)")
        clean, _ = _apply(spark, "merchants", df)
        assert clean.count() == 1

    def test_chargeback_rate_above_1_rejected(self, spark):
        df = make_merchants(spark, "('m1','Shop','5411','BR','high',100.0,1.50)")
        _, rejected = _apply(spark, "merchants", df)
        assert _rejected_reasons(rejected) == ["invalid_chargeback_rate"]

    def test_chargeback_rate_negative_rejected(self, spark):
        df = make_merchants(spark, "('m1','Shop','5411','BR','low',100.0,-0.01)")
        _, rejected = _apply(spark, "merchants", df)
        assert _rejected_reasons(rejected) == ["invalid_chargeback_rate"]


# ═══════════════════════════════════════════════════════════════════════════════
# fraud_labels
# ═══════════════════════════════════════════════════════════════════════════════

class TestFraudLabelsQuality:

    def test_valid_fraud_label_passes(self, spark):
        df = spark.sql("""
            SELECT
                CAST('tx1' AS STRING) AS transaction_id,
                CAST(true  AS BOOLEAN) AS is_fraud,
                CAST('card_not_present' AS STRING) AS fraud_type,
                CAST('2024-01-01 11:00:00' AS TIMESTAMP) AS detected_at,
                CAST(NULL AS TIMESTAMP) AS confirmed_at
        """)
        clean, rejected = _apply(spark, "fraud_labels", df)
        assert clean.count() == 1

    def test_null_is_fraud_rejected(self, spark):
        df = spark.sql("""
            SELECT
                CAST('tx1' AS STRING) AS transaction_id,
                CAST(NULL AS BOOLEAN) AS is_fraud,
                CAST(NULL AS STRING) AS fraud_type,
                CAST(NULL AS TIMESTAMP) AS detected_at,
                CAST(NULL AS TIMESTAMP) AS confirmed_at
        """)
        _, rejected = _apply(spark, "fraud_labels", df)
        assert _rejected_reasons(rejected) == ["null_is_fraud"]


# ═══════════════════════════════════════════════════════════════════════════════
# credit_events
# ═══════════════════════════════════════════════════════════════════════════════

class TestCreditEventsQuality:

    def test_valid_credit_event_passes(self, spark):
        df = spark.sql("""
            SELECT
                CAST('ev1' AS STRING) AS event_id,
                CAST('c1'  AS STRING) AS customer_id,
                CAST('payment_on_time' AS STRING) AS event_type,
                CAST(500.0 AS DOUBLE) AS amount,
                CAST(0 AS INT) AS days_late,
                CAST('2024-01-01 10:00:00' AS TIMESTAMP) AS timestamp
        """)
        clean, rejected = _apply(spark, "credit_events", df)
        assert clean.count() == 1

    def test_invalid_event_type_rejected(self, spark):
        df = spark.sql("""
            SELECT
                CAST('ev1' AS STRING) AS event_id,
                CAST('c1'  AS STRING) AS customer_id,
                CAST('bankruptcy' AS STRING) AS event_type,
                CAST(500.0 AS DOUBLE) AS amount,
                CAST(0 AS INT) AS days_late,
                CAST('2024-01-01 10:00:00' AS TIMESTAMP) AS timestamp
        """)
        _, rejected = _apply(spark, "credit_events", df)
        assert _rejected_reasons(rejected) == ["invalid_event_type"]

    def test_negative_days_late_rejected(self, spark):
        df = spark.sql("""
            SELECT
                CAST('ev1' AS STRING) AS event_id,
                CAST('c1'  AS STRING) AS customer_id,
                CAST('late_payment' AS STRING) AS event_type,
                CAST(500.0 AS DOUBLE) AS amount,
                CAST(-5 AS INT) AS days_late,
                CAST('2024-01-01 10:00:00' AS TIMESTAMP) AS timestamp
        """)
        _, rejected = _apply(spark, "credit_events", df)
        assert _rejected_reasons(rejected) == ["invalid_days_late"]


# ═══════════════════════════════════════════════════════════════════════════════
# risk_alerts
# ═══════════════════════════════════════════════════════════════════════════════

class TestRiskAlertsQuality:

    def test_valid_risk_alert_passes(self, spark):
        df = spark.sql("""
            SELECT
                CAST('al1' AS STRING) AS alert_id,
                CAST('c1'  AS STRING) AS customer_id,
                CAST('tx1' AS STRING) AS transaction_id,
                CAST('velocity' AS STRING) AS alert_type,
                CAST('high'     AS STRING) AS severity,
                CAST('2024-01-01 10:00:00' AS TIMESTAMP) AS timestamp,
                CAST(false AS BOOLEAN) AS resolved
        """)
        clean, rejected = _apply(spark, "risk_alerts", df)
        assert clean.count() == 1

    def test_invalid_alert_type_rejected(self, spark):
        df = spark.sql("""
            SELECT
                CAST('al1' AS STRING) AS alert_id,
                CAST('c1'  AS STRING) AS customer_id,
                CAST('tx1' AS STRING) AS transaction_id,
                CAST('suspicious' AS STRING) AS alert_type,
                CAST('high' AS STRING) AS severity,
                CAST('2024-01-01 10:00:00' AS TIMESTAMP) AS timestamp,
                CAST(false AS BOOLEAN) AS resolved
        """)
        _, rejected = _apply(spark, "risk_alerts", df)
        assert _rejected_reasons(rejected) == ["invalid_alert_type"]

    def test_invalid_severity_rejected(self, spark):
        df = spark.sql("""
            SELECT
                CAST('al1' AS STRING) AS alert_id,
                CAST('c1'  AS STRING) AS customer_id,
                CAST('tx1' AS STRING) AS transaction_id,
                CAST('velocity' AS STRING) AS alert_type,
                CAST('extreme' AS STRING) AS severity,
                CAST('2024-01-01 10:00:00' AS TIMESTAMP) AS timestamp,
                CAST(false AS BOOLEAN) AS resolved
        """)
        _, rejected = _apply(spark, "risk_alerts", df)
        assert _rejected_reasons(rejected) == ["invalid_severity"]


# ═══════════════════════════════════════════════════════════════════════════════
# check_rejection_rate
# ═══════════════════════════════════════════════════════════════════════════════

class TestRejectionRate:

    def test_rate_below_threshold_passes(self):
        check_rejection_rate(n_total=100, n_rejected=10, table="transactions")  # 10% < 30%

    def test_rate_above_threshold_raises(self):
        with pytest.raises(ValueError, match="Taxa de rejeicao"):
            check_rejection_rate(n_total=100, n_rejected=40, table="transactions")  # 40% > 30%

    def test_zero_total_does_not_raise(self):
        check_rejection_rate(n_total=0, n_rejected=0, table="transactions")

    def test_exact_threshold_passes(self):
        # 30/100 = exatamente 0.30 — NAO deve lancar (> 0.30, nao >=)
        check_rejection_rate(n_total=100, n_rejected=30, table="transactions")
