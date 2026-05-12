from __future__ import annotations

import base64
from pathlib import Path

from config.settings import DATABRICKS_HOST, DATABRICKS_TOKEN, UC_CATALOG
from databricks.client import DatabricksClient

# ─── Constantes ───────────────────────────────────────────────────────────────

_JOB_NAME          = "fintech-pipeline-daily"
_WORKSPACE_DIR     = "/fintech-risk-pipeline"   # workspace path para os scripts
_SCHEDULE_CRON     = "0 0 9 * * ?"              # 09:00 UTC = 06:00 BRT (Quartz)
_NOTIFICATION_EMAIL = "robson@wisedatatech.com.br"

# Pacotes necessarios para o ambiente serverless do job
_ENVIRONMENT_DEPS = [
    "delta-spark==4.0.0",
    "xgboost>=2.1.0",
    "mlflow>=2.16.0",
    "scikit-learn>=1.5.0",
    "imbalanced-learn>=0.12.0",
    "python-dotenv>=1.0.0",
    "boto3>=1.34.0",
]


# ─── Upload de scripts para o workspace ───────────────────────────────────────

def upload_workspace_script(
    client: DatabricksClient,
    local_path: str | Path,
    workspace_path: str,
) -> None:
    """
    Faz upload de um arquivo Python para o Databricks Workspace.
    Usa /api/2.0/workspace/import com conteudo em base64.
    Workspace files sao acessiveis por spark_python_task (diferente do Files API).
    """
    content_b64 = base64.b64encode(Path(local_path).read_bytes()).decode()
    client._post("/api/2.0/workspace/import", {
        "path":      workspace_path,
        "format":    "SOURCE",
        "language":  "PYTHON",
        "content":   content_b64,
        "overwrite": True,
    })
    print(f"  upload: {local_path} → {workspace_path}")


def upload_pipeline_scripts(client: DatabricksClient) -> None:
    """Sobe todos os scripts de entrypoint para o workspace."""
    project_root = Path(__file__).resolve().parents[1]

    scripts = {
        "main.py":                           f"{_WORKSPACE_DIR}/main.py",
        "databricks/create_diamond_layer.py": f"{_WORKSPACE_DIR}/run_diamond.py",
    }
    for local_rel, ws_path in scripts.items():
        upload_workspace_script(client, project_root / local_rel, ws_path)


# ─── Configuracao do Job ──────────────────────────────────────────────────────

def _build_job_config(warehouse_id: str) -> dict:
    """
    Monta o payload completo do job para a Jobs API v2.1.
    DAG de tasks: bronze -> silver -> gold -> [ml_train, diamond] em paralelo.
    Serverless: environment_key no lugar de new_cluster.
    """

    def _python_task(script_flag: str, extra_params: list[str] | None = None) -> dict:
        params = ["--use-s3", "--only", script_flag] + (extra_params or [])
        return {
            "spark_python_task": {
                "python_file": f"{_WORKSPACE_DIR}/main.py",
                "parameters":  params,
            },
            "environment_key": "fintech_env",
        }

    return {
        "name": _JOB_NAME,

        # ── Schedule: 06:00 BRT diario ────────────────────────────────────────
        "schedule": {
            "quartz_cron_expression": _SCHEDULE_CRON,
            "timezone_id":            "UTC",
            "pause_status":           "UNPAUSED",
        },

        # ── DAG de tasks ──────────────────────────────────────────────────────
        "tasks": [
            {
                "task_key":     "bronze",
                **_python_task("bronze"),
            },
            {
                "task_key":     "silver",
                "depends_on":   [{"task_key": "bronze"}],
                **_python_task("silver"),
            },
            {
                "task_key":     "gold",
                "depends_on":   [{"task_key": "silver"}],
                **_python_task("gold"),
            },
            {
                # ML treina apos Gold ficar pronto
                "task_key":     "ml_train",
                "depends_on":   [{"task_key": "gold"}],
                **_python_task("ml"),
            },
            {
                # Diamond tambem depende de Gold — roda em paralelo com ml_train
                "task_key":     "diamond",
                "depends_on":   [{"task_key": "gold"}],
                "spark_python_task": {
                    "python_file": f"{_WORKSPACE_DIR}/run_diamond.py",
                    "parameters":  [],
                },
                "environment_key": "fintech_env",
            },
        ],

        # ── Ambiente serverless com dependencias ──────────────────────────────
        # environment_key substitui new_cluster em workspaces serverless-only
        "environments": [
            {
                "environment_key": "fintech_env",
                "spec": {
                    "client":       "1",
                    "dependencies": _ENVIRONMENT_DEPS,
                },
            }
        ],

        # ── Notificacoes e retry ──────────────────────────────────────────────
        "email_notifications": {
            "on_failure": [_NOTIFICATION_EMAIL],
            "no_alert_for_skipped_runs": True,
        },
        "max_retries":        1,
        "retry_on_timeout":   True,
        "timeout_seconds":    7200,   # 2h max

        "tags": {
            "project":     "fintech-risk-pipeline",
            "catalog":     UC_CATALOG,
            "environment": "production",
        },
    }


# ─── CRUD de Jobs ─────────────────────────────────────────────────────────────

def get_job_by_name(client: DatabricksClient, name: str) -> dict | None:
    """Busca job pelo nome. Retorna None se nao existir."""
    resp = client._get(f"/api/2.1/jobs/list?name={name}")
    jobs = resp.get("jobs", [])
    return jobs[0] if jobs else None


def create_pipeline_job(client: DatabricksClient, warehouse_id: str) -> str:
    """
    Cria o job se nao existir, ou atualiza (reset) se ja existir.
    Retorna job_id como string.
    """
    config = _build_job_config(warehouse_id)
    existing = get_job_by_name(client, _JOB_NAME)

    if existing:
        job_id = str(existing["job_id"])
        client._post("/api/2.1/jobs/reset", {"job_id": int(job_id), "new_settings": config})
        print(f"  Job atualizado: {_JOB_NAME} (job_id={job_id})")
    else:
        resp = client._post("/api/2.1/jobs/create", config)
        job_id = str(resp["job_id"])
        print(f"  Job criado: {_JOB_NAME} (job_id={job_id})")

    return job_id


def trigger_now(client: DatabricksClient, job_id: str) -> str:
    """Dispara o job imediatamente (fora do schedule). Retorna run_id."""
    resp = client._post("/api/2.1/jobs/run-now", {"job_id": int(job_id)})
    run_id = str(resp["run_id"])
    print(f"  Run iniciado: run_id={run_id}")
    return run_id


def print_job_url(job_id: str) -> None:
    host = DATABRICKS_HOST.rstrip("/")
    print(f"  Job URL: {host}/#job/{job_id}")
