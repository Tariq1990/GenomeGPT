import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_generation import generate_multimodal_data
from src.data_pima import build_multimodal_from_pima
from src.model.train_genomic import main as train_genomic_main
from src.train_phenotypic import train_phenotypic_model


def ensure_synthetic_data(path: str, n_rows: int):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = generate_multimodal_data(n_rows)
    df.to_csv(path, index=False)
    print(f"Saved synthetic data to {path}")


def main():
    parser = argparse.ArgumentParser(description="End-to-end training pipeline.")
    parser.add_argument("--synthetic", default="data/processed/synthetic_multimodal_patients.csv")
    parser.add_argument("--synthetic-n", type=int, default=1000)
    parser.add_argument("--pima", default=None, help="Path to raw Pima diabetes CSV.")
    parser.add_argument("--pima-out", default="data/processed/pima_multimodal_patients.csv")
    parser.add_argument("--train-genomic", action="store_true")
    parser.add_argument("--train-phenotypic", action="store_true")
    args = parser.parse_args()

    ensure_synthetic_data(args.synthetic, args.synthetic_n)
    if args.pima:
        build_multimodal_from_pima(args.pima, args.pima_out)

    if args.train_genomic or (not args.train_genomic and not args.train_phenotypic):
        print("=== Train Genomic Branch ===")
        train_genomic_main()

    if args.train_phenotypic or (not args.train_genomic and not args.train_phenotypic):
        print("=== Train Phenotypic Branch ===")
        data_path = args.pima_out if args.pima else args.synthetic
        train_phenotypic_model(data_path)

    print("Training pipeline complete.")


if __name__ == "__main__":
    main()
