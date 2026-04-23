import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

try:
    import yaml
except ImportError:
    yaml = None

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.model.genomic import GenomicPredictor
from src.model.phenotypic import PhenotypicPredictor
from src.model.fusion import FusionModel


def _logit(p, eps=1e-4):
    p = min(1.0 - eps, max(eps, float(p)))
    return np.log(p / (1.0 - p))


def _load_yaml(path):
    if yaml is None or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_yaml(path, data):
    if yaml is None:
        raise RuntimeError("pyyaml is required to write fusion config.")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def calibrate_fusion(df, seed=42, test_size=0.2):
    g_model = GenomicPredictor()
    p_model = PhenotypicPredictor()
    fusion = FusionModel()

    g_scores = []
    p_scores = []
    y = []

    for _, row in df.iterrows():
        g_emb, g_score, _ = g_model.predict(row["dna_sequence"])
        p_score = p_model.predict([
            row["bmi"],
            row["age"],
            row["hba1c"],
            row["family_history"],
            row["sedentary_hours"],
        ])
        g_scores.append(g_score)
        p_scores.append(p_score)
        y.append(int(row["label"]))

    g_scores = np.array(g_scores)
    p_scores = np.array(p_scores)
    y = np.array(y)

    X = np.column_stack([
        np.vectorize(_logit)(g_scores),
        np.vectorize(_logit)(p_scores),
    ])
    X = np.column_stack([X, X[:, 0] * X[:, 1]])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if len(np.unique(y)) > 1 else None
    )

    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_train, y_train)

    weights = {
        "genomic": float(clf.coef_[0][0]),
        "phenotypic": float(clf.coef_[0][1]),
        "interaction": float(clf.coef_[0][2]),
        "bias": float(clf.intercept_[0]),
    }

    return weights


def _resolve_config_path(path_arg: str) -> str:
    # If user passed a relative path, resolve it relative to project root (phd_novel_model)
    if os.path.isabs(path_arg):
        return path_arg
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, path_arg)


def main():
    parser = argparse.ArgumentParser(description="Calibrate fusion weights using multimodal dataset.")
    parser.add_argument("--data", default="data/processed/synthetic_multimodal_patients.csv")
    parser.add_argument("--config", default="config/parameters.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data not found: {args.data}")

    df = pd.read_csv(args.data)
    weights = calibrate_fusion(df, seed=args.seed)

    cfg_path = _resolve_config_path(args.config)
    cfg = _load_yaml(cfg_path)
    cfg.setdefault("fusion", {})
    cfg["fusion"]["method"] = "weighted_sigmoid"
    cfg["fusion"]["weights"] = weights
    cfg["fusion"].setdefault("temperature", 1.0)
    cfg["fusion"].setdefault("clip_eps", 1e-4)
    cfg["fusion"].setdefault("min_score", 0.02)
    cfg["fusion"].setdefault("max_score", 0.98)

    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
    _save_yaml(cfg_path, cfg)
    print("Updated fusion weights:")
    print(weights)


if __name__ == "__main__":
    main()
