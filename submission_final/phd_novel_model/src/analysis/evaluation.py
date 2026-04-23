import json
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.calibration import calibration_curve


@dataclass
class EvalResult:
    metrics: Dict[str, float]
    curves: Dict[str, Dict[str, List[float]]]


def _safe_auc(y_true, y_score):
    try:
        return roc_auc_score(y_true, y_score)
    except Exception:
        return float("nan")


def _safe_ap(y_true, y_score):
    try:
        return average_precision_score(y_true, y_score)
    except Exception:
        return float("nan")


def _safe_calibration(y_true, y_score, n_bins=10):
    try:
        frac_pos, mean_pred = calibration_curve(y_true, y_score, n_bins=n_bins)
        return mean_pred.tolist(), frac_pos.tolist()
    except Exception:
        return [], []


def evaluate_binary(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> EvalResult:
    y_true = np.array(y_true).astype(int)
    y_score = np.array(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)

    metrics = {
        "roc_auc": _safe_auc(y_true, y_score),
        "avg_precision": _safe_ap(y_true, y_score),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "brier": brier_score_loss(y_true, y_score),
        "threshold": threshold,
    }

    mean_pred, frac_pos = _safe_calibration(y_true, y_score, n_bins=10)
    curves = {
        "calibration": {"mean_pred": mean_pred, "frac_pos": frac_pos},
    }

    return EvalResult(metrics=metrics, curves=curves)


def save_eval_report(path: str, report: Dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def bootstrap_ci(y_true, y_score, n_boot=200, seed=42):
    """
    Compute bootstrap 95% CI for key metrics.
    """
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true).astype(int)
    y_score = np.array(y_score).astype(float)
    n = len(y_true)
    if n == 0:
        return {}

    aucs = []
    aps = []
    f1s = []
    briers = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        aucs.append(_safe_auc(yt, ys))
        aps.append(_safe_ap(yt, ys))
        preds = (ys >= 0.5).astype(int)
        f1s.append(f1_score(yt, preds, zero_division=0))
        briers.append(brier_score_loss(yt, ys))

    def _ci(arr):
        arr = np.array(arr, dtype=float)
        return {
            "low": float(np.nanpercentile(arr, 2.5)),
            "high": float(np.nanpercentile(arr, 97.5)),
        }

    return {
        "roc_auc": _ci(aucs),
        "avg_precision": _ci(aps),
        "f1": _ci(f1s),
        "brier": _ci(briers),
        "n_boot": int(n_boot),
    }
