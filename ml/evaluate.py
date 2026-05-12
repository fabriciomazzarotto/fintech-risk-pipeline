from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config.settings import ML_FRAUD_THRESHOLD

# ─── Threshold tuning ─────────────────────────────────────────────────────────
# Fraude: custo de falso negativo >> custo de falso positivo.
# Estrategia: maximizar recall enquanto precision >= MIN_PRECISION.
# Isso e diferente de maximizar F1 (F1 pondera precision e recall igualmente).

_MIN_PRECISION_FOR_THRESHOLD = 0.35


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Encontra o threshold que maximiza recall com precision >= _MIN_PRECISION.
    Fallback para ML_FRAUD_THRESHOLD se nenhum threshold satisfizer a restricao.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    # precision_recall_curve retorna arrays de tamanho n+1;
    # thresholds tem tamanho n — alinhamos cortando o ultimo elemento de P e R
    precisions = precisions[:-1]
    recalls    = recalls[:-1]

    valid_mask = precisions >= _MIN_PRECISION_FOR_THRESHOLD
    if valid_mask.any():
        best_idx = recalls[valid_mask].argmax()
        optimal  = float(thresholds[valid_mask][best_idx])
        print(f"  Threshold otimizado: {optimal:.4f}  "
              f"(precision={precisions[valid_mask][best_idx]:.3f}, "
              f"recall={recalls[valid_mask][best_idx]:.3f})")
        return optimal

    print(f"  Nenhum threshold atingiu precision>={_MIN_PRECISION_FOR_THRESHOLD} — usando fallback {ML_FRAUD_THRESHOLD}")
    return ML_FRAUD_THRESHOLD


# ─── Avaliacao completa ────────────────────────────────────────────────────────

def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    threshold: float | None = None,
) -> tuple[dict[str, float], float]:
    """
    Avalia o modelo e retorna (metricas_dict, threshold_usado).
    Todas as metricas serao logadas no MLflow pelo train.py.
    """
    y_proba = model.predict_proba(X_test)[:, 1]

    if threshold is None:
        threshold = find_optimal_threshold(y_test, y_proba)

    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "precision":       float(precision_score(y_test, y_pred, zero_division=0)),
        "recall":          float(recall_score(y_test, y_pred, zero_division=0)),
        "f1":              float(f1_score(y_test, y_pred, zero_division=0)),
        "auc_roc":         float(roc_auc_score(y_test, y_proba)),
        "auc_pr":          float(average_precision_score(y_test, y_proba)),
        "threshold":       threshold,
        "test_fraud_rate": float(y_test.mean()),
        "pred_fraud_rate": float(y_pred.mean()),
    }

    _print_report(y_test, y_pred, y_proba, metrics, threshold)
    return metrics, threshold


def _print_report(y_test, y_pred, y_proba, metrics, threshold) -> None:
    print(f"\n{'─'*50}")
    print(f"  AUC-ROC  : {metrics['auc_roc']:.4f}")
    print(f"  AUC-PR   : {metrics['auc_pr']:.4f}  (mais relevante com classes desbalanceadas)")
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}  <- prioridade (minimizar falsos negativos)")
    print(f"  F1       : {metrics['f1']:.4f}")
    print(f"\n  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"    TN={cm[0,0]:>6,}  FP={cm[0,1]:>6,}")
    print(f"    FN={cm[1,0]:>6,}  TP={cm[1,1]:>6,}")
    print(f"{'─'*50}\n")


# ─── Feature importance ───────────────────────────────────────────────────────

def get_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Retorna DataFrame ordenado por importancia para log no MLflow."""
    importances = model.feature_importances_
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_feature_importance(
    model,
    feature_names: list[str],
    output_path: str,
) -> None:
    df = get_feature_importance(model, feature_names)
    df.to_csv(output_path, index=False)
    print(f"  Feature importance salva em: {output_path}")
    print(df.head(10).to_string(index=False))


# ─── Contrato de features (para Lambda scorer) ───────────────────────────────

def save_feature_contract(feature_names: list[str], output_path: str) -> None:
    """
    Salva a lista de features em JSON.
    O Lambda scorer (Fase 10) carrega este arquivo para garantir que
    as features calculadas em tempo real estao na mesma ordem do treino.
    """
    contract = {
        "feature_names": feature_names,
        "n_features":    len(feature_names),
        "label":         "is_fraud",
    }
    Path(output_path).write_text(json.dumps(contract, indent=2))
    print(f"  Feature contract salvo em: {output_path}")
