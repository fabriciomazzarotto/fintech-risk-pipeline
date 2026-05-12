from __future__ import annotations

import pytest
from pyspark.sql import functions as F

from pipeline.features import (
    add_geo_features,
    add_merchant_risk_features,
    add_velocity_features,
)
from tests.conftest import make_merchants, make_transactions

# ─── Dataset de referencia: 5 transacoes para customer c1 ────────────────────
# tx1  2024-01-01 10:00  baseline
# tx2  2024-01-01 10:30  +30min  → dentro da janela 1h de tx1
# tx3  2024-01-01 23:00  +13h   → dentro de 24h, fora de 1h
# tx4  2024-01-03 10:00  +2d    → dentro de 7d, fora de 24h
# tx5  2024-01-10 10:00  +9d    → fora de 7d

_SEQ_ROWS = """
    ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
    ('tx2','c1','m1',200.0,'2024-01-01 10:30:00','web','debit','approved','BR'),
    ('tx3','c1','m1',150.0,'2024-01-01 23:00:00','mobile','credit','approved','BR'),
    ('tx4','c1','m1',300.0,'2024-01-03 10:00:00','pos','pix','approved','BR'),
    ('tx5','c1','m1',250.0,'2024-01-10 10:00:00','atm','credit','approved','BR')
"""


def _seq(spark):
    return make_transactions(spark, _SEQ_ROWS)


def _velocity(spark):
    return add_velocity_features(_seq(spark))


def _row(df, tx_id: str) -> dict:
    rows = df.filter(F.col("transaction_id") == tx_id).collect()
    assert rows, f"transaction_id '{tx_id}' nao encontrado"
    return rows[0].asDict()


# ═══════════════════════════════════════════════════════════════════════════════
# tx_count_1h
# ═══════════════════════════════════════════════════════════════════════════════

class TestTxCount1h:

    def test_first_transaction_has_zero(self, spark):
        row = _row(_velocity(spark), "tx1")
        assert row["tx_count_1h"] == 0

    def test_second_tx_within_1h_counts_first(self, spark):
        # tx2 esta 30min depois de tx1 — tx1 deve estar na janela
        row = _row(_velocity(spark), "tx2")
        assert row["tx_count_1h"] == 1

    def test_third_tx_outside_1h_sees_zero(self, spark):
        # tx3 esta 13h depois — nenhuma tx dentro de 1h antes dela
        row = _row(_velocity(spark), "tx3")
        assert row["tx_count_1h"] == 0

    def test_excludes_current_transaction(self, spark):
        # tx_count deve contar transacoes ANTERIORES, nao a si mesma
        # tx1 e a primeira — nao deve contar ela mesma
        row = _row(_velocity(spark), "tx1")
        assert row["tx_count_1h"] == 0


# ═══════════════════════════════════════════════════════════════════════════════
# tx_count_24h
# ═══════════════════════════════════════════════════════════════════════════════

class TestTxCount24h:

    def test_first_tx_has_zero(self, spark):
        assert _row(_velocity(spark), "tx1")["tx_count_24h"] == 0

    def test_third_tx_sees_two_in_24h(self, spark):
        # tx3 a 23h: tx1 e tx2 estao dentro das 24h anteriores
        assert _row(_velocity(spark), "tx3")["tx_count_24h"] == 2

    def test_fourth_tx_sees_zero_from_day1(self, spark):
        # tx4 a +2d: tx1/tx2/tx3 ja passaram das 24h
        assert _row(_velocity(spark), "tx4")["tx_count_24h"] == 0


# ═══════════════════════════════════════════════════════════════════════════════
# tx_count_7d
# ═══════════════════════════════════════════════════════════════════════════════

class TestTxCount7d:

    def test_fifth_tx_outside_7d_sees_zero(self, spark):
        # tx5 a +9d: todas as anteriores passaram dos 7 dias
        assert _row(_velocity(spark), "tx5")["tx_count_7d"] == 0

    def test_fourth_tx_sees_three_in_7d(self, spark):
        # tx4 a +2d: tx1, tx2, tx3 estao dentro de 7d
        assert _row(_velocity(spark), "tx4")["tx_count_7d"] == 3

    def test_different_customers_isolated(self, spark):
        df = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',100.0,'2024-01-01 10:30:00','mobile','credit','approved','BR'),
            ('tx3','c1','m1',100.0,'2024-01-01 10:45:00','mobile','credit','approved','BR')
        """)
        df_v = add_velocity_features(df)
        row_tx3 = _row(df_v, "tx3")
        # tx3 de c1: deve ver apenas tx1 (mesmo customer), nao tx2 (customer diferente)
        assert row_tx3["tx_count_1h"] == 1


# ═══════════════════════════════════════════════════════════════════════════════
# amount_sum
# ═══════════════════════════════════════════════════════════════════════════════

class TestAmountSum:

    def test_amount_sum_1h_correct(self, spark):
        # tx2 vê tx1 (100.0) na janela 1h
        row = _row(_velocity(spark), "tx2")
        assert abs(row["amount_sum_1h"] - 100.0) < 0.01

    def test_amount_sum_1h_zero_when_no_history(self, spark):
        row = _row(_velocity(spark), "tx1")
        assert row["amount_sum_1h"] == 0.0

    def test_amount_sum_24h_cumulative(self, spark):
        # tx3 ve tx1 (100) + tx2 (200) = 300
        row = _row(_velocity(spark), "tx3")
        assert abs(row["amount_sum_24h"] - 300.0) < 0.01

    def test_null_coalesced_to_zero(self, spark):
        # primeira tx: sum sobre janela vazia retorna NULL sem coalesce
        df_v = _velocity(spark)
        nulls = df_v.filter(
            F.col("amount_sum_1h").isNull() | F.col("amount_sum_24h").isNull()
        ).count()
        assert nulls == 0


# ═══════════════════════════════════════════════════════════════════════════════
# merchant_tx_count_24h
# ═══════════════════════════════════════════════════════════════════════════════

class TestMerchantTxCount24h:

    def test_merchant_count_correct(self, spark):
        df = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m1',200.0,'2024-01-01 10:30:00','mobile','credit','approved','BR'),
            ('tx3','c3','m2',300.0,'2024-01-01 11:00:00','mobile','credit','approved','BR')
        """)
        df_v = add_velocity_features(df)
        # tx2 em m1: deve ver tx1 (mesmo merchant)
        row = _row(df_v, "tx2")
        assert row["merchant_tx_count_24h"] == 1

    def test_different_merchants_isolated(self, spark):
        df = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c2','m2',200.0,'2024-01-01 10:30:00','mobile','credit','approved','BR')
        """)
        df_v = add_velocity_features(df)
        # tx2 em m2: nao deve ver tx1 (merchant diferente)
        row = _row(df_v, "tx2")
        assert row["merchant_tx_count_24h"] == 0


# ═══════════════════════════════════════════════════════════════════════════════
# geo_distance_km
# ═══════════════════════════════════════════════════════════════════════════════

class TestGeoDistance:

    def test_null_for_first_transaction(self, spark):
        df = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_g = add_geo_features(df)
        row = df_g.collect()[0]
        assert row["geo_distance_km"] is None

    def test_zero_for_same_country(self, spark):
        df = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c1','m1',200.0,'2024-01-01 11:00:00','mobile','credit','approved','BR')
        """)
        df_g = add_geo_features(df)
        row = _row(df_g, "tx2")
        assert row["geo_distance_km"] == 0.0

    def test_positive_for_different_country(self, spark):
        df = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c1','m1',200.0,'2024-01-01 11:00:00','mobile','credit','approved','US')
        """)
        df_g = add_geo_features(df)
        row = _row(df_g, "tx2")
        assert row["geo_distance_km"] > 0

    def test_br_to_us_approx_8000km(self, spark):
        df = make_transactions(spark, """
            ('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR'),
            ('tx2','c1','m1',200.0,'2024-01-01 11:00:00','mobile','credit','approved','US')
        """)
        df_g = add_geo_features(df)
        row = _row(df_g, "tx2")
        # BR centroide (-14.2, -51.9) → US centroide (37.1, -95.7) ≈ 7500-8500 km
        assert 7000 < row["geo_distance_km"] < 9000

    def test_no_null_geo_distance_for_non_first(self, spark):
        df_g = add_geo_features(_seq(spark))
        # tx1 deve ser NULL; tx2-tx5 nao devem ser NULL
        non_first = df_g.filter(F.col("transaction_id") != "tx1")
        nulls = non_first.filter(F.col("geo_distance_km").isNull()).count()
        assert nulls == 0


# ═══════════════════════════════════════════════════════════════════════════════
# merchant_risk_features (broadcast join)
# ═══════════════════════════════════════════════════════════════════════════════

class TestMerchantRiskFeatures:

    def test_join_adds_risk_columns(self, spark):
        df_tx = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_merch = make_merchants(spark, "('m1','Shop','5411','BR','high',100.0,0.15)")
        df_result = add_merchant_risk_features(df_tx, df_merch)
        assert "merchant_chargeback_rate" in df_result.columns
        assert "merchant_risk_tier" in df_result.columns

    def test_risk_values_correct(self, spark):
        df_tx = make_transactions(spark, "('tx1','c1','m1',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_merch = make_merchants(spark, "('m1','Shop','5411','BR','high',100.0,0.15)")
        df_result = add_merchant_risk_features(df_tx, df_merch)
        row = df_result.collect()[0]
        assert row["merchant_risk_tier"] == "high"
        assert abs(row["merchant_chargeback_rate"] - 0.15) < 0.001

    def test_unknown_merchant_produces_null(self, spark):
        df_tx = make_transactions(spark, "('tx1','c1','m_unknown',100.0,'2024-01-01 10:00:00','mobile','credit','approved','BR')")
        df_merch = make_merchants(spark, "('m1','Shop','5411','BR','low',100.0,0.01)")
        df_result = add_merchant_risk_features(df_tx, df_merch)
        row = df_result.collect()[0]
        assert row["merchant_risk_tier"] is None
