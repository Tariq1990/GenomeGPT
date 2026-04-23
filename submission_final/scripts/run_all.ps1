$ErrorActionPreference = "Stop"

# Timestamped output directory for metrics/artifacts
$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$metricsDir = "phd_novel_model\data\processed\metrics_$ts"

# Ensure local imports work
$env:PYTHONPATH = "$PWD\phd_novel_model"

# Train
python phd_novel_model\src\train_pipeline.py

# Calibrate fusion weights
python phd_novel_model\src\calibrate_fusion.py

# Evaluate + log experiments
python phd_novel_model\src\evaluate_models.py --out $metricsDir --log-exp --exp-id $ts

# Grid search baseline and update config
python phd_novel_model\src\grid_search_fusion.py --write-config

# Generate PDF report
python phd_novel_model\src\generate_report.py --metrics "$metricsDir\metrics.json" --out "$metricsDir\report.pdf" --roc "$metricsDir\roc.png" --pr "$metricsDir\pr.png" --cal "$metricsDir\calibration.png"

Write-Host "All steps completed. Artifacts: $metricsDir"
