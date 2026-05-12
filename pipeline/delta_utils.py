from __future__ import annotations

from pyspark.sql import SparkSession

from config.settings import SPARK_APP_NAME, get_spark_conf


def get_spark_session(app_name: str = SPARK_APP_NAME) -> SparkSession:
    """Cria ou reutiliza SparkSession com Delta Lake e AQE configurados."""
    import os
    import shutil
    import tempfile
    from pathlib import Path

    conf = get_spark_conf()
    builder = SparkSession.builder.appName(app_name)
    for key, value in conf.items():
        builder = builder.config(key, value)

    # Copia JARs para pasta temporaria sem espacos no caminho
    # (Spark nao lida bem com espacos em spark.jars no Windows)
    jars_dir = Path(__file__).resolve().parents[1] / "spark_jars"
    if jars_dir.exists():
        jars = list(jars_dir.glob("*.jar"))
        if jars:
            tmp = Path(tempfile.gettempdir()) / "fintech_spark_jars"
            tmp.mkdir(exist_ok=True)
            copied = []
            for j in jars:
                dest = tmp / j.name
                if not dest.exists():
                    shutil.copy2(j, dest)
                # file:/// necessario no Windows — sem prefixo, Hadoop interpreta
                # "C:" como esquema URI e lanca "No FileSystem for scheme C"
                copied.append("file:///" + dest.as_posix())
            builder = builder.config("spark.jars", ",".join(copied))
            return builder.getOrCreate()

    from delta import configure_spark_with_delta_pip
    return configure_spark_with_delta_pip(builder).getOrCreate()


def table_exists(spark: SparkSession, path: str) -> bool:
    """Retorna True se ja existir uma tabela Delta no caminho informado."""
    try:
        from delta.tables import DeltaTable
        return DeltaTable.isDeltaTable(spark, path)
    except Exception:
        return False


def optimize_table(spark: SparkSession, path: str, z_order_col: str | None = None) -> None:
    """Compacta small files. Z-order opcional para colunas de alta cardinalidade."""
    if z_order_col:
        spark.sql(f"OPTIMIZE delta.`{path}` ZORDER BY ({z_order_col})")
    else:
        spark.sql(f"OPTIMIZE delta.`{path}`")


def vacuum_table(spark: SparkSession, path: str, retention_hours: int = 168) -> None:
    """Remove arquivos antigos fora da janela de retencao (default: 7 dias)."""
    spark.sql(f"SET spark.databricks.delta.retentionDurationCheck.enabled = false")
    spark.sql(f"VACUUM delta.`{path}` RETAIN {retention_hours} HOURS")
