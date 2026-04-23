import argparse
import os
import sys

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.analysis.evaluation import evaluate_binary
from src.model.genomic import GenomicPredictor
from src.model.phenotypic import PhenotypicPredictor
from src.model.fusion import FusionModel


def grid_search(data_path, metric="roc_auc", step=0.05):
    df = pd.read_csv(data_path)
    g_model = GenomicPredictor()
    p_model = PhenotypicPredictor()
    fusion = FusionModel()

    y = []
    g_scores = []
    p_scores = []

    for _, row in df.iterrows():
        _, g_score, _ = g_model.predict(row["dna_sequence"])
        p_score = p_model.predict([
            row["bmi"],
            row["age"],
            row["hba1c"],
            row["family_history"],
            row["sedentary_hours"],
        ])
        y.append(int(row["label"]))
        g_scores.append(float(g_score))
        p_scores.append(float(p_score))

    y = np.array(y)
    g_scores = np.array(g_scores)
    p_scores = np.array(p_scores)

    best = {"score": -1, "w_g": None, "w_p": None}
    weights = np.arange(0.0, 1.0 + step, step)

    for w_g in weights:
        w_p = 1.0 - w_g
        f_scores = (w_g * g_scores + w_p * p_scores)
        metrics = evaluate_binary(y, f_scores).metrics
        score = metrics.get(metric, float("nan"))
        if np.isnan(score):
            continue
        if score > best["score"]:
            best = {"score": score, "w_g": float(w_g), "w_p": float(w_p)}

    return best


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


def _resolve_config_path(path_arg: str) -> str:
    if os.path.isabs(path_arg):
        return path_arg
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, path_arg)


def main():
    parser = argparse.ArgumentParser(description="Grid search fusion weights (weighted average baseline).")
    parser.add_argument("--data", default="data/processed/synthetic_multimodal_patients.csv")
    parser.add_argument("--metric", default="roc_auc", choices=["roc_auc", "avg_precision", "f1"])
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--config", default="config/parameters.yaml")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data not found: {args.data}")

    best = grid_search(args.data, metric=args.metric, step=args.step)
    print("Best fusion weights (weighted average):")
    print(best)

    if args.write_config:
        cfg_path = _resolve_config_path(args.config)
        cfg = _load_yaml(cfg_path)
        cfg.setdefault("fusion", {})
        cfg["fusion"]["method"] = "weighted_average"
        cfg["fusion"].setdefault("weights", {})
        cfg["fusion"]["weights"]["genomic"] = float(best["w_g"])
        cfg["fusion"]["weights"]["phenotypic"] = float(best["w_p"])
        cfg["fusion"].setdefault("temperature", 1.0)
        cfg["fusion"].setdefault("clip_eps", 1e-4)
        cfg["fusion"].setdefault("min_score", 0.02)
        cfg["fusion"].setdefault("max_score", 0.98)
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        _save_yaml(cfg_path, cfg)
        print(f"Updated fusion weights in {cfg_path}")


if __name__ == "__main__":
    main()
