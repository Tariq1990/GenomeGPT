$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\phd_novel_model"
python phd_novel_model\src\generate_report.py
