# Architecture

## Overview

This repository contains a multimodal diabetes prediction system combining genomic sequence modeling with clinical (phenotypic) features. The core system is implemented in Python, with companion R scripts for thesis figures and diagrams.

## Core Components

- `phd_novel_model/src/model/`
  - Genomic branch: sequence embedding + risk score
  - Phenotypic branch: tabular risk score
  - Fusion: score fusion (weighted sigmoid/average) with optional MLP checkpoint
- `phd_novel_model/src/api_server.py`
  - FastAPI backend used by both web and desktop clients
- `phd_novel_model/ui/`
  - HTML/JS app served by FastAPI
  - Streamlit research UI
  - PyQt desktop UI
- `phd_novel_model/src/rag/`
  - RAG helper for evidence-based explanations
- `phd_novel_model/src/rlhf/`
  - Feedback logging utilities

## Data Flow (Prediction)

1. UI collects DNA + clinical inputs.
2. UI sends payload to FastAPI `/predict`.
3. API runs genomic branch, phenotypic branch, then fusion.
4. API optionally calls RAG for clinical insight.
5. API stores a patient run in SQLite and returns scores.
6. UI displays risk and explanations; optional feedback goes to `/feedback`.

## Storage

- `phd_novel_model/data/patients.db` is the runtime SQLite database.
- Use `data/raw` and `data/processed` for datasets.
