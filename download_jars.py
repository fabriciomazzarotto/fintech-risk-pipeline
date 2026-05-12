"""Baixa os JARs do Delta Lake 4.0.0 do Maven Central para uso local."""
import urllib.request
from pathlib import Path

JARS_DIR = Path("spark_jars")
JARS_DIR.mkdir(exist_ok=True)

JARS = [
    (
        "delta-spark_2.12-3.2.0.jar",
        "https://repo1.maven.org/maven2/io/delta/delta-spark_2.12/3.2.0/delta-spark_2.12-3.2.0.jar",
    ),
    (
        "delta-storage-3.2.0.jar",
        "https://repo1.maven.org/maven2/io/delta/delta-storage/3.2.0/delta-storage-3.2.0.jar",
    ),
]

for filename, url in JARS:
    dest = JARS_DIR / filename
    if dest.exists():
        print(f"  [ja existe] {filename}")
        continue
    print(f"  Baixando {filename} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"  [OK] {filename} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")

print(f"\nJARs em: {JARS_DIR.resolve()}")
