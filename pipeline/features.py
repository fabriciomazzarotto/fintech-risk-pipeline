from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ─── Velocity features ────────────────────────────────────────────────────────
# Janelas temporais em segundos (rangeBetween usa a unidade do orderBy)
# rangeBetween(-3600, -1) = da linha 3600s atras ate a linha ANTES da atual
# O -1 exclui a transacao corrente — queremos o historico ANTES dela.

_1H  = 3_600
_24H = 86_400
_7D  = 604_800


def add_velocity_features(df: DataFrame) -> DataFrame:
    """
    Calcula features de velocidade por customer e por merchant.
    Todas as janelas excluem a transacao atual (rangeBetween end=-1).
    """
    ts = F.col("timestamp").cast("long")  # unix epoch seconds para rangeBetween

    # ── Janelas por customer ──────────────────────────────────────────────────
    w_c1h  = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-_1H,  -1)
    w_c24h = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-_24H, -1)
    w_c7d  = Window.partitionBy("customer_id").orderBy(ts).rangeBetween(-_7D,  -1)

    # ── Janela por merchant ───────────────────────────────────────────────────
    w_m24h = Window.partitionBy("merchant_id").orderBy(ts).rangeBetween(-_24H, -1)

    # amount como double para somas (Bronze usa DecimalType)
    amt = F.col("amount").cast("double")

    return (
        df
        # ── Contagem de transacoes por customer ───────────────────────────────
        .withColumn("tx_count_1h",   F.count("transaction_id").over(w_c1h))
        .withColumn("tx_count_24h",  F.count("transaction_id").over(w_c24h))
        .withColumn("tx_count_7d",   F.count("transaction_id").over(w_c7d))
        # ── Soma de valores por customer ──────────────────────────────────────
        .withColumn("amount_sum_1h",  F.coalesce(F.sum(amt).over(w_c1h),  F.lit(0.0)))
        .withColumn("amount_sum_24h", F.coalesce(F.sum(amt).over(w_c24h), F.lit(0.0)))
        # ── Atividade do merchant ─────────────────────────────────────────────
        .withColumn("merchant_tx_count_24h", F.count("transaction_id").over(w_m24h))
    )


# ─── Geo features ─────────────────────────────────────────────────────────────
# Aproxima lat/lon pelo centroide do pais.
# geo_distance_km mede distancia entre transacoes consecutivas do mesmo customer.
# Salto > 1000 km em poucos minutos = forte sinal de fraude (account takeover).

_COUNTRY_LAT: dict[str, float] = {
    "BR": -14.235, "US":  37.090, "AR": -38.416,
    "CL": -35.675, "MX":  23.634, "CO":   4.571, "PE": -9.190,
}
_COUNTRY_LON: dict[str, float] = {
    "BR": -51.925, "US": -95.710, "AR": -63.616,
    "CL": -71.543, "MX": -102.55, "CO": -74.297, "PE": -75.015,
}

_EARTH_RADIUS_KM = 6_371.0


def _country_to_lat(col: object) -> object:
    expr = F.lit(0.0)
    for code, lat in _COUNTRY_LAT.items():
        expr = F.when(col == code, F.lit(lat)).otherwise(expr)
    return expr


def _country_to_lon(col: object) -> object:
    expr = F.lit(0.0)
    for code, lon in _COUNTRY_LON.items():
        expr = F.when(col == code, F.lit(lon)).otherwise(expr)
    return expr


def _haversine_km(lat1, lon1, lat2, lon2) -> object:
    """Formula de Haversine em colunas Spark — sem UDF, totalmente nativa."""
    dlat = F.radians(lat2 - lat1)
    dlon = F.radians(lon2 - lon1)
    a = (
        F.pow(F.sin(dlat / 2), 2)
        + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.pow(F.sin(dlon / 2), 2)
    )
    # clamp a <= 1.0 para evitar NaN em asin por erro de ponto flutuante
    return F.lit(_EARTH_RADIUS_KM) * 2 * F.asin(F.sqrt(F.least(F.lit(1.0), a)))


def add_geo_features(df: DataFrame) -> DataFrame:
    """
    Adiciona geo_distance_km: distancia em km entre a transacao atual
    e a transacao anterior do mesmo customer (usando centroide do pais).
    NULL para a primeira transacao do customer (sem historico).
    """
    w_geo = Window.partitionBy("customer_id").orderBy("timestamp")

    lat_curr = _country_to_lat(F.col("country"))
    lon_curr = _country_to_lon(F.col("country"))
    lat_prev = _country_to_lat(F.lag("country").over(w_geo))
    lon_prev = _country_to_lon(F.lag("country").over(w_geo))

    return df.withColumn(
        "geo_distance_km",
        F.when(
            F.lag("country").over(w_geo).isNull(),
            F.lit(None).cast("double"),  # primeira transacao do customer
        ).otherwise(
            _haversine_km(lat_prev, lon_prev, lat_curr, lon_curr)
        ),
    )


def add_merchant_risk_features(df: DataFrame, df_merchants: DataFrame) -> DataFrame:
    """
    Enriquece transacoes com atributos de risco do merchant via broadcast join.
    df_merchants deve ser a tabela Silver de merchants (ja validada).
    """
    merchant_features = df_merchants.select(
        "merchant_id",
        F.col("chargeback_rate").alias("merchant_chargeback_rate"),
        F.col("risk_tier").alias("merchant_risk_tier"),
    )

    # broadcast: merchants é pequeno (~20K dev / 200K prod)
    return df.join(F.broadcast(merchant_features), on="merchant_id", how="left")


# ─── Pipeline completo de features para transactions Silver ───────────────────

def build_silver_features(df_transactions: DataFrame, df_merchants: DataFrame) -> DataFrame:
    """Aplica todas as features em sequencia na tabela de transacoes."""
    df = add_velocity_features(df_transactions)
    df = add_geo_features(df)
    df = add_merchant_risk_features(df, df_merchants)
    return df
