from __future__ import annotations

import time
from pathlib import Path

import requests

from config.settings import DATABRICKS_HOST, DATABRICKS_TOKEN, UC_CATALOG

_POLL_INTERVAL = 3   # segundos entre polls de status de statement
_MAX_WAIT      = 300 # segundos maximo de espera por statement


class DatabricksClient:
    """
    Cliente minimo para a API REST do Databricks.
    Lições aplicadas do Amazon Pipeline:
      - DBFS bloqueado em workspaces UC → Files API (/api/2.0/fs/files)
      - CREATE SCHEMA via SQL pode falhar → UC REST API (/api/2.1/unity-catalog/schemas)
      - Statement Execution: nao passar 'catalog' no payload
    """

    def __init__(
        self,
        host: str = DATABRICKS_HOST,
        token: str = DATABRICKS_TOKEN,
    ) -> None:
        if not host or not token:
            raise ValueError("DATABRICKS_HOST e DATABRICKS_TOKEN devem estar configurados no .env.databricks")
        self.host = host.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {token}",
            "Content-Type":  "application/json",
        })

    # ─── SQL (Statement Execution API) ────────────────────────────────────────

    def run_sql(
        self,
        sql: str,
        warehouse_id: str,
        schema: str | None = None,
    ) -> dict:
        """
        Executa SQL via Statement Execution API e aguarda conclusao.
        Nao inclui 'catalog' no payload — lição aprendida (causa erro em alguns workspaces).
        """
        payload: dict = {
            "statement":      sql,
            "warehouse_id":   warehouse_id,
            "wait_timeout":   "30s",
            "on_wait_timeout": "CONTINUE",
        }
        if schema:
            payload["schema"] = schema

        resp = self._post("/api/2.0/sql/statements", payload)
        stmt_id = resp["statement_id"]
        return self._poll_statement(stmt_id)

    def _poll_statement(self, stmt_id: str) -> dict:
        deadline = time.time() + _MAX_WAIT
        while time.time() < deadline:
            resp = self._get(f"/api/2.0/sql/statements/{stmt_id}")
            state = resp["status"]["state"]
            if state == "SUCCEEDED":
                return resp
            if state in ("FAILED", "CANCELED", "CLOSED"):
                msg = resp["status"].get("error", {}).get("message", state)
                raise RuntimeError(f"Statement {stmt_id} falhou: {msg}")
            time.sleep(_POLL_INTERVAL)
        raise TimeoutError(f"Statement {stmt_id} nao concluiu em {_MAX_WAIT}s")

    # ─── Files API (substitui DBFS em workspaces UC) ──────────────────────────

    def upload_file(self, local_path: str | Path, remote_path: str) -> None:
        """
        Faz upload de arquivo para o Files API.
        remote_path deve comecar com / ex: /Volumes/catalog/schema/volume/file.parquet
        """
        with open(local_path, "rb") as fh:
            resp = self._session.put(
                f"{self.host}/api/2.0/fs/files{remote_path}",
                data=fh,
                headers={"Content-Type": "application/octet-stream"},
            )
        resp.raise_for_status()

    def list_files(self, remote_dir: str) -> list[dict]:
        resp = self._get(f"/api/2.0/fs/directories{remote_dir}")
        return resp.get("contents", [])

    # ─── Unity Catalog ────────────────────────────────────────────────────────

    def create_catalog(self, catalog_name: str) -> dict:
        try:
            return self._post("/api/2.1/unity-catalog/catalogs", {"name": catalog_name})
        except requests.HTTPError as e:
            if e.response.status_code == 409:
                return {"name": catalog_name, "already_exists": True}
            raise

    def create_schema(self, catalog_name: str, schema_name: str) -> dict:
        """
        Cria schema via UC REST API.
        CREATE SCHEMA via SQL pode falhar em alguns workspaces → usar esta rota.
        """
        try:
            return self._post(
                "/api/2.1/unity-catalog/schemas",
                {"name": schema_name, "catalog_name": catalog_name},
            )
        except requests.HTTPError as e:
            if e.response.status_code == 409:
                return {"name": schema_name, "already_exists": True}
            raise

    def list_schemas(self, catalog_name: str) -> list[dict]:
        resp = self._get(f"/api/2.1/unity-catalog/schemas?catalog_name={catalog_name}")
        return resp.get("schemas", [])

    # ─── Jobs API (serverless) ────────────────────────────────────────────────

    def submit_job(self, job_config: dict) -> str:
        """
        Submete job e retorna run_id.
        Workspace serverless-only: usar environment_key, nao new_cluster.
        """
        resp = self._post("/api/2.1/jobs/runs/submit", job_config)
        return str(resp["run_id"])

    def get_run_status(self, run_id: str) -> dict:
        return self._get(f"/api/2.1/jobs/runs/get?run_id={run_id}")

    def wait_for_run(self, run_id: str, max_wait: int = 1800) -> dict:
        deadline = time.time() + max_wait
        while time.time() < deadline:
            status = self.get_run_status(run_id)
            life_cycle = status["state"]["life_cycle_state"]
            if life_cycle == "TERMINATED":
                result = status["state"]["result_state"]
                if result != "SUCCESS":
                    raise RuntimeError(f"Run {run_id} terminou com: {result}")
                return status
            if life_cycle in ("SKIPPED", "INTERNAL_ERROR"):
                raise RuntimeError(f"Run {run_id}: {life_cycle}")
            time.sleep(10)
        raise TimeoutError(f"Run {run_id} nao concluiu em {max_wait}s")

    # ─── HTTP helpers ─────────────────────────────────────────────────────────

    def _post(self, path: str, payload: dict) -> dict:
        resp = self._session.post(f"{self.host}{path}", json=payload)
        resp.raise_for_status()
        return resp.json()

    def _get(self, path: str) -> dict:
        resp = self._session.get(f"{self.host}{path}")
        resp.raise_for_status()
        return resp.json()
