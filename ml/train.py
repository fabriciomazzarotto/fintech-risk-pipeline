from __future__ import annotations

import json
import tempfile
from pathlib import Path

import mlflow
import mlflow.xgboost
import xgboost as xgb

from config.settings import (
    ML_EXPERIMENT_NAME,
    ML_FRAUD_THRESHOLD,
    ML_MAX_DEPTH,
    ML_MODEL_NAME,
    ML_N_ESTIMATORS,
    ML_RANDOM_STATE,
    ML_TRACKING_URI,
    MODELS_LOCAL,
    S3_MODELS,
)
from ml.evaluate import evaluate_model, save_feature_contract, save_feature_importance
from ml.features import build_train_test_split


def _build_xgb_params(scale_pos_weight: float) -> dict:
    return {
        "n_estimators":     ML_N_ESTIMATORS,
        "max_depth":        ML_MAX_DEPTH,
        "learning_rate":    0.05,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(scale_pos_weight, 2),  # corrige desbalanceamento
        "eval_metric":      "aucpr",                     # AUC-PR > AUC-ROC para classes raras
        "random_state":     ML_RANDOM_STATE,
        "tree_method":      "hist",                      # mais rapido que "exact"
        "enable_categorical": False,
    }


def run_training(use_s3: bool = False, sample_fraction: float = 1.0) -> tuple:
    """
    Treina o modelo de deteccao de fraude e registra tudo no MLflow.
    Retorna (model, threshold, feature_names).
    """
    mlflow.set_tracking_uri(ML_TRACKING_URI)
    mlflow.set_experiment(ML_EXPERIMENT_NAME)

    print(f"\n{'='*60}")
    print(f"  ML TRAINING  [use_s3={use_s3}  tracking={ML_TRACKING_URI}]")
    print(f"{'='*60}\n")

    # ── 1. Carrega e prepara features ─────────────────────────────────────────
    X_train, X_test, y_train, y_test, feature_names = build_train_test_split(
        use_s3=use_s3, sample_fraction=sample_fraction
    )

    # ── 2. Calcula scale_pos_weight para desbalanceamento 98/2 ────────────────
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)
    print(f"  Distribuicao treino: {n_neg:,} nao-fraude | {n_pos:,} fraude")
    print(f"  scale_pos_weight: {scale_pos_weight:.1f}")

    params = _build_xgb_params(scale_pos_weight)

    with mlflow.start_run(run_name="xgboost_fraud_detector") as run:

        # ── 3. Loga parametros ────────────────────────────────────────────────
        mlflow.log_params(params)
        mlflow.log_param("n_train", len(y_train))
        mlflow.log_param("n_test",  len(y_test))
        mlflow.log_param("n_features", len(feature_names))
        mlflow.log_param("fraud_rate_train", round(y_train.mean(), 4))

        # ── 4. Treina modelo ──────────────────────────────────────────────────
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )
        print(f"\n  Treinamento concluido — run_id: {run.info.run_id}")

        # ── 5. Avalia e otimiza threshold ─────────────────────────────────────
        metrics, optimal_threshold = evaluate_model(model, X_test, y_test, feature_names)
        mlflow.log_metrics(metrics)

        # ── 6. Salva artefatos em temp dir e loga no MLflow ───────────────────
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # feature importance CSV
            fi_path = str(tmp_path / "feature_importance.csv")
            save_feature_importance(model, feature_names, fi_path)
            mlflow.log_artifact(fi_path)

            # feature contract JSON — usado pelo Lambda scorer
            fc_path = str(tmp_path / "feature_contract.json")
            save_feature_contract(feature_names, fc_path)
            mlflow.log_artifact(fc_path)

            # threshold escolhido
            mlflow.log_artifact(
                _write_json({"optimal_threshold": optimal_threshold}, tmp_path / "threshold.json")
            )

        # ── 7. Registra modelo no MLflow Model Registry ───────────────────────
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=ML_MODEL_NAME,
        )

        # ── 8. Salva artefato local (para Lambda scorer na Fase 10) ──────────
        _save_model_locally(model, feature_names, optimal_threshold)

        print(f"\n  Modelo registrado: {ML_MODEL_NAME}")
        print(f"  AUC-PR : {metrics['auc_pr']:.4f}")
        print(f"  Recall : {metrics['recall']:.4f}")
        print(f"  Threshold otimizado: {optimal_threshold:.4f}")
        print(f"{'='*60}\n")

        return model, optimal_threshold, feature_names


def _save_model_locally(model, feature_names: list[str], threshold: float) -> None:
    """Salva model.json + feature_contract.json em data/models/ para o Lambda."""
    models_dir = Path(MODELS_LOCAL)
    models_dir.mkdir(parents=True, exist_ok=True)

    model.save_model(str(models_dir / "fraud_detector.json"))

    contract = {
        "feature_names":    feature_names,
        "n_features":       len(feature_names),
        "optimal_threshold": threshold,
        "label":            "is_fraud",
    }
    (models_dir / "feature_contract.json").write_text(json.dumps(contract, indent=2))
    print(f"  Modelo salvo localmente em: {models_dir}")


def _write_json(data: dict, path: Path) -> str:
    path.write_text(json.dumps(data, indent=2))
    return str(path)


if __name__ == "__main__":
    run_training()
