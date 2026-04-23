$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\phd_novel_model"
python phd_novel_model\src\grid_search_fusion.py --write-config
