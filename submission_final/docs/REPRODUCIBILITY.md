# Reproducibility

## Python Environment

Recommended:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r phd_novel_model\requirements.txt
```

## Run API

```powershell
.\scripts\run_api.ps1
```

## Run Streamlit UI

```powershell
.\scripts\run_streamlit.ps1
```

## Run Desktop UI

```powershell
.\scripts\run_pyqt.ps1
```

## Train / Calibrate / Evaluate

```powershell
.\scripts\run_train.ps1
.\scripts\run_calibrate.ps1
.\scripts\run_eval.ps1
.\scripts\run_grid_search.ps1
.\scripts\run_report.ps1
```

## Data Inputs

- Place genomic CSV/FASTA inputs under `data/raw/`.
- Place derived/cleaned data under `data/processed/`.
- Do not commit sensitive data or `patients.db`.

## Pima Dataset Integration

If you have the Pima dataset at `data/diabetes.csv`, you can build a multimodal dataset:

```powershell
python phd_novel_model\src\train_pipeline.py --pima data\diabetes.csv
```

## Experiment Tracking

Recommended minimal tracking:
- Save config snapshot used in each run.
- Store run outputs in `data/processed/experiments/`.
- Export run history from the API when needed.
