from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

# Watermark salvo em disco (dev) ou S3 (prod via path configurado)
_WATERMARK_DIR = Path(__file__).resolve().parents[1] / "data" / "watermarks"
_WATERMARK_DIR.mkdir(parents=True, exist_ok=True)

_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _watermark_path(table: str) -> Path:
    return _WATERMARK_DIR / f"{table}.json"


def get_last_watermark(table: str) -> datetime:
    """Retorna o ultimo watermark salvo. Retorna epoch se nunca rodou."""
    path = _watermark_path(table)
    if not path.exists():
        return _EPOCH
    data = json.loads(path.read_text())
    return datetime.fromisoformat(data["last_ingested_at"])


def save_watermark(table: str, ts: datetime) -> None:
    """Persiste o watermark da ultima ingestao bem-sucedida."""
    path = _watermark_path(table)
    path.write_text(json.dumps({"table": table, "last_ingested_at": ts.isoformat()}))


def now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)
