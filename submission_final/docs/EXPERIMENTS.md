# Experiments Log

Use this file to document experimental runs for thesis reproducibility. Keep it short and consistent so figures can be traced back to a specific run.

## Template

- Date:
- Experiment ID:
- Objective:
- Data:
  - Dataset name/path:
  - Preprocessing:
- Model:
  - Genomic branch settings:
  - Phenotypic branch settings:
  - Fusion settings:
- Training:
  - Seed:
  - Train/val/test split:
  - Epochs:
  - Optimizer/LR:
- Results:
  - AUC:
  - F1:
  - Calibration:
  - Notes:
- Artifacts:
  - Config snapshot:
  - Output metrics file:
  - Plots:

## Runs

- Date:
  Experiment ID:
  Objective:
  Data:
  Model:
  Training:
  Results:
  Artifacts:
- Date: 2026-02-07
  Experiment ID: 20260207-134232
  Objective: Evaluation run
  Data:
    Dataset name/path: data/processed/synthetic_multimodal_patients.csv
    Preprocessing: (see pipeline)
  Model:
    Genomic branch settings: default
    Phenotypic branch settings: default
    Fusion settings: from config/parameters.yaml
  Training:
    Seed: 42
    Train/val/test split: N/A (evaluation only)
    Epochs: N/A
    Optimizer/LR: N/A
  Results:
    AUC: 0.7941333333333334
    F1: 0.46153846153846156
    Calibration: Brier 0.5606730417597391
  Artifacts:
    Config snapshot: config/parameters.yaml
    Output metrics file: phd_novel_model\data\processed\metrics_20260207-134232\metrics.json
    Plots: roc.png, pr.png, calibration.png
- Date: 2026-02-07
  Experiment ID: 20260207-134518
  Objective: Evaluation run
  Data:
    Dataset name/path: data/processed/synthetic_multimodal_patients.csv
    Preprocessing: (see pipeline)
  Model:
    Genomic branch settings: default
    Phenotypic branch settings: default
    Fusion settings: from config/parameters.yaml
  Training:
    Seed: 42
    Train/val/test split: N/A (evaluation only)
    Epochs: N/A
    Optimizer/LR: N/A
  Results:
    AUC: 0.5
    F1: 0.0
    Calibration: Brier 0.2884
  Artifacts:
    Config snapshot: config/parameters.yaml
    Output metrics file: phd_novel_model\data\processed\metrics_20260207-134518\metrics.json
    Plots: roc.png, pr.png, calibration.png
