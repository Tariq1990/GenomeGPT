import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.analysis.evaluation import evaluate_binary, save_eval_report, bootstrap_ci
from src.analysis.plotting import plot_calibration, plot_pr, plot_roc
from src.model.genomic import GenomicPredictor
from src.model.phenotypic import PhenotypicPredictor
from src.model.fusion import FusionModel


def _append_experiment_log(path, report, exp_id=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exp_id = exp_id or time.strftime("%Y%m%d-%H%M%S")
    lines = []
    lines.append(f"- Date: {time.strftime('%Y-%m-%d')}")
    lines.append(f"  Experiment ID: {exp_id}")
    lines.append("  Objective: Evaluation run")
    lines.append("  Data:")
    lines.append(f"    Dataset name/path: {report['meta'].get('data_path')}")
    lines.append("    Preprocessing: (see pipeline)")
    lines.append("  Model:")
    lines.append("    Genomic branch settings: default")
    lines.append("    Phenotypic branch settings: default")
    lines.append("    Fusion settings: from config/parameters.yaml")
    lines.append("  Training:")
    lines.append("    Seed: 42")
    lines.append("    Train/val/test split: N/A (evaluation only)")
    lines.append("    Epochs: N/A")
    lines.append("    Optimizer/LR: N/A")
    lines.append("  Results:")
    lines.append(f"    AUC: {report['fusion'].get('roc_auc')}")
    lines.append(f"    F1: {report['fusion'].get('f1')}")
    lines.append(f"    Calibration: Brier {report['fusion'].get('brier')}")
    lines.append("  Artifacts:")
    lines.append(f"    Config snapshot: config/parameters.yaml")
    lines.append(f"    Output metrics file: {os.path.join(report['meta'].get('out_dir', ''), 'metrics.json')}")
    lines.append("    Plots: roc.png, pr.png, calibration.png")
    lines.append("")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def evaluate(data_path, out_dir, limit=None, bootstrap=200, log_exp=False, exp_file="docs/EXPERIMENTS.md", exp_id=None):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    if limit:
        df = df.head(limit)

    g_model = GenomicPredictor()
    p_model = PhenotypicPredictor()
    fusion = FusionModel()

    y = []
    g_scores = []
    p_scores = []
    f_scores = []

    for _, row in df.iterrows():
        _, g_score, _ = g_model.predict(row["dna_sequence"])
        p_score = p_model.predict([
            row["bmi"],
            row["age"],
            row["hba1c"],
            row["family_history"],
            row["sedentary_hours"],
        ])
        f_score = fusion.predict_scores(g_score, p_score)
        y.append(int(row["label"]))
        g_scores.append(float(g_score))
        p_scores.append(float(p_score))
        f_scores.append(float(f_score))

    y = np.array(y)
    g_scores = np.array(g_scores)
    p_scores = np.array(p_scores)
    f_scores = np.array(f_scores)

    report = {
        "genomic": evaluate_binary(y, g_scores).metrics,
        "phenotypic": evaluate_binary(y, p_scores).metrics,
        "fusion": evaluate_binary(y, f_scores).metrics,
        "meta": {
            "data_path": data_path,
            "rows": int(len(df)),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "bootstrap": int(bootstrap),
            "out_dir": out_dir,
        },
    }

    if bootstrap and bootstrap > 0:
        report["genomic_ci"] = bootstrap_ci(y, g_scores, n_boot=bootstrap)
        report["phenotypic_ci"] = bootstrap_ci(y, p_scores, n_boot=bootstrap)
        report["fusion_ci"] = bootstrap_ci(y, f_scores, n_boot=bootstrap)

    save_eval_report(os.path.join(out_dir, "metrics.json"), report)

    plot_roc(y, {"genomic": g_scores, "phenotypic": p_scores, "fusion": f_scores}, os.path.join(out_dir, "roc.png"))
    plot_pr(y, {"genomic": g_scores, "phenotypic": p_scores, "fusion": f_scores}, os.path.join(out_dir, "pr.png"))

    calib_curves = {
        "genomic": evaluate_binary(y, g_scores).curves["calibration"],
        "phenotypic": evaluate_binary(y, p_scores).curves["calibration"],
        "fusion": evaluate_binary(y, f_scores).curves["calibration"],
    }
    plot_calibration(calib_curves, os.path.join(out_dir, "calibration.png"))

    if log_exp:
        _append_experiment_log(exp_file, report, exp_id=exp_id)

    print(f"Saved evaluation report to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate genomic/phenotypic/fusion models.")
    parser.add_argument("--data", default="data/processed/synthetic_multimodal_patients.csv")
    parser.add_argument("--out", default="data/processed/metrics")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--log-exp", action="store_true")
    parser.add_argument("--exp-file", default="docs/EXPERIMENTS.md")
    parser.add_argument("--exp-id", default=None)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data not found: {args.data}")

    evaluate(
        args.data,
        args.out,
        limit=args.limit,
        bootstrap=args.bootstrap,
        log_exp=args.log_exp,
        exp_file=args.exp_file,
        exp_id=args.exp_id,
    )


if __name__ == "__main__":
    main()
