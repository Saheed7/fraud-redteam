"""Fraud model training and evaluation helpers."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score


def train(X: pd.DataFrame, y: np.ndarray, seed: int = 7) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=(1 - y.mean()) / y.mean(),
        eval_metric="aucpr", random_state=seed,
    )
    return model.fit(X, y)


def alert_threshold(scores: np.ndarray, alert_rate: float = 0.01) -> float:
    """Score threshold that sends the top `alert_rate` share of payments to review."""
    return float(np.quantile(scores, 1 - alert_rate))


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "recall_at_alert_rate": float((flagged & (y == 1)).sum() / max(y.sum(), 1)),
    }
