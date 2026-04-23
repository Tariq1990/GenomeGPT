# P.hD.-Thesis

PhD research repository for multimodal diabetes prediction (genomic + clinical), with supporting R figures and thesis documents.

## Structure

- `phd_novel_model/` — Python models, API, and UIs (FastAPI, Streamlit, PyQt)
- `REC_1/` — R scripts and figures for methodology/diagrams
- `data/` — datasets and supporting documents
- `docs/` — notes and internal project documentation
- `scripts/` — helper run scripts

## Quick Start

1. Install Python dependencies:

```powershell
pip install -r phd_novel_model\requirements.txt
```

2. Run the API:

```powershell
.\scripts\run_api.ps1
```

3. Run the Streamlit research UI:

```powershell
.\scripts\run_streamlit.ps1
```

4. Open the HTML app served by FastAPI:

```text
http://127.0.0.1:8000/app/
```

## Data Management

See `data/README.md` for guidance on where to place datasets, how to handle sensitive data, and what not to commit.
