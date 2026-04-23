import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def main():
    parser = argparse.ArgumentParser(description="Generate a PDF report from evaluation outputs.")
    parser.add_argument("--metrics", default="data/processed/metrics/metrics.json")
    parser.add_argument("--out", default="data/processed/metrics/report.pdf")
    parser.add_argument("--roc", default="data/processed/metrics/roc.png")
    parser.add_argument("--pr", default="data/processed/metrics/pr.png")
    parser.add_argument("--cal", default="data/processed/metrics/calibration.png")
    args = parser.parse_args()

    if not os.path.exists(args.metrics):
        raise FileNotFoundError(f"Metrics file not found: {args.metrics}")

    with open(args.metrics, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with PdfPages(args.out) as pdf:
        # Title page
        plt.figure(figsize=(8.27, 11.69))
        plt.axis("off")
        plt.text(0.5, 0.9, "GenomeGPT Evaluation Report", ha="center", fontsize=20, weight="bold")
        plt.text(0.5, 0.85, f"Data: {metrics['meta'].get('data_path')}", ha="center", fontsize=10)
        plt.text(0.5, 0.82, f"Generated: {metrics['meta'].get('generated_at')}", ha="center", fontsize=10)
        plt.text(0.5, 0.78, f"Rows: {metrics['meta'].get('rows')}", ha="center", fontsize=10)
        pdf.savefig()
        plt.close()

        # Metrics page
        plt.figure(figsize=(8.27, 11.69))
        plt.axis("off")
        y = 0.9
        for section in ["genomic", "phenotypic", "fusion"]:
            plt.text(0.1, y, section.upper(), fontsize=12, weight="bold")
            y -= 0.03
            for k, v in metrics.get(section, {}).items():
                plt.text(0.12, y, f"{k}: {v}", fontsize=10)
                y -= 0.02
            y -= 0.02
        pdf.savefig()
        plt.close()

        # Plots
        for img_path, title in [(args.roc, "ROC Curves"), (args.pr, "Precision-Recall Curves"), (args.cal, "Calibration")]:
            if not os.path.exists(img_path):
                continue
            img = plt.imread(img_path)
            plt.figure(figsize=(8.27, 11.69))
            plt.imshow(img)
            plt.axis("off")
            plt.title(title)
            pdf.savefig()
            plt.close()

    print(f"Saved PDF report to {args.out}")


if __name__ == "__main__":
    main()
