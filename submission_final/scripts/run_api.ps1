$ErrorActionPreference = "Stop"
python -m uvicorn phd_novel_model.src.api_server:app --host 127.0.0.1 --port 8000
