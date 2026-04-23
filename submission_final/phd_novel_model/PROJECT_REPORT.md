# Project Report: Multimodal Diabetes Prediction and RAG-Enhanced Clinical Insight

## 1. Executive Summary
This project delivers an end-to-end, research-oriented diabetes risk assessment platform that combines:
- Genomic sequence analysis
- Clinical phenotypic modeling
- Fusion-based risk scoring
- Retrieval-Augmented Generation (RAG) over indexed research papers
- Interactive applications (FastAPI, Streamlit, HTML UI, PyQt)

The system supports both prediction and evidence-grounded explanation. It also includes a local, low-RAM RAG chat path using Ollama models.

## 2. Problem Statement and Motivation
Traditional diabetes prediction pipelines often rely only on clinical variables and provide limited interpretability. This project addresses two gaps:
- Multimodal risk estimation: jointly use genomic and phenotypic evidence.
- Explainability with citations: generate clinically relevant insights grounded in retrieved literature.

## 3. High-Level Architecture

```mermaid
graph TD
    U[User: Streamlit / HTML / PyQt] --> API[FastAPI Server]
    API --> G[Genomic Model]
    API --> P[Phenotypic Model]
    G --> F[Fusion Model]
    P --> F
    F --> API
    API --> DB[(SQLite: patients.db)]
    API --> RAG[Local RAG Service]
    RAG --> VDB[(Chroma Vector DB)]
    VDB --> PDF[Indexed Research PDFs]
    RAG --> OLLAMA[Local Ollama LLM (optional)]
    API --> U
    U --> FB[Feedback Endpoint]
    FB --> RLHF[RLHF Log]
```

## 4. Repository Structure (Relevant to Meeting Demo)
- `phd_novel_model/src/api_server.py`: main backend and API endpoints.
- `phd_novel_model/src/model/`: genomic, phenotypic, and fusion models.
- `phd_novel_model/src/rag/local_rag.py`: local RAG retrieval + optional Ollama generation.
- `phd_novel_model/src/rag/rag_system.py`: mock fallback RAG.
- `phd_novel_model/ui/web_app.py`: Streamlit dashboard, now including multi-turn RAG Chat tab.
- `phd_novel_model/src/database.py`: SQLite read/write helpers.
- `scripts/download_rag_papers.py`: open-access paper downloader.
- `scripts/build_rag_index.py`: PDF chunking + embedding + persisted Chroma index build.
- `scripts/ask_rag.py`: retrieval-only query interface.
- `scripts/ask_rag_generate.py`: retrieval + answer generation with Ollama/extractive fallback.

## 5. Component-Level Working

### 5.1 Genomic Branch
File: `phd_novel_model/src/model/genomic.py`
- Input: DNA sequence (raw or FASTA-normalized upstream).
- Output:
  - Genomic embedding vector
  - Genomic risk score
  - High-impact marker list
- Notes:
  - Designed with fallback behavior for environments where full torch runtime is constrained.

### 5.2 Phenotypic Branch
File: `phd_novel_model/src/model/phenotypic.py`
- Input features:
  - BMI
  - Age
  - HbA1c
  - Family history
  - Sedentary hours/day
- Output: phenotypic risk score.
- Supports trained-model load and fallback training path.

### 5.3 Fusion Layer
File: `phd_novel_model/src/model/fusion.py`
- Combines genomic and phenotypic scores.
- Uses score-level fusion with configurable weights/constraints.
- Returns final risk score used by downstream reporting and persistence.

### 5.4 RAG Layer (Indexed Local Literature)
Primary file: `phd_novel_model/src/rag/local_rag.py`
- Loads persisted Chroma DB at `data/research_proposal/chroma`.
- Uses sentence-transformer embeddings (local-friendly defaults).
- Performs similarity retrieval with source metadata (file/page/score).
- Supports:
  - Extractive summary mode (fully local, no LLM requirement)
  - Ollama generation mode (citation-aware response)
  - Gemini generation mode (citation-aware response via API key)
  - Automatic fallback to extractive mode on Ollama failure
  - Multi-turn chat memory (recent turns used in retrieval and prompt context)

Fallback file: `phd_novel_model/src/rag/rag_system.py`
- Used only when local RAG index is unavailable.

### 5.5 API Layer
File: `phd_novel_model/src/api_server.py`
- `POST /predict`: full multimodal inference + RAG clinical insight + DB write.
- `POST /rag_chat`: RAG Q&A over indexed papers with multi-turn chat history.
- `POST /feedback`: RLHF feedback logging.
- `GET /patients`: recent predictions.
- `GET /patients/export`: CSV export for reports.
- `GET /`: health/status.

### 5.6 UI Layer
File: `phd_novel_model/ui/web_app.py`
- Predict tab:
  - Captures genomic and clinical inputs.
  - Displays risk outputs and RAG clinical insight from backend.
- RAG Chat tab:
  - Query indexed literature from UI.
  - Select mode/style/model and low-RAM generation settings.
  - Displays cited answer + source table.
  - Maintains multi-turn in-session chat history.
- Export/History/Feedback tabs for reportability and iterative refinement.

## 6. Data and Persistence

### 6.1 Vector Knowledge Base
- PDFs and metadata are created via:
  - `scripts/download_rag_papers.py`
  - `scripts/build_rag_index.py`
- Persisted vector store location:
  - `data/research_proposal/chroma`

### 6.2 Operational Database
- SQLite DB stores prediction runs and supports exports.
- Managed by database utility layer and API endpoints.

## 7. End-to-End Runtime Workflow

### 7.1 Prediction Workflow
1. User submits patient/genomics data from UI.
2. Backend computes genomic risk and phenotypic risk.
3. Fusion model computes final risk score.
4. RAG service retrieves relevant literature and generates clinical insight.
5. Backend returns scores + insight and stores record in SQLite.

### 7.2 RAG Chat Workflow
1. User asks research question in Streamlit RAG Chat tab.
2. UI sends question + recent chat history to `POST /rag_chat`.
3. RAG service retrieves top-k chunks from Chroma.
4. If Ollama mode:
   - Context + recent turns sent to local Ollama model.
   - Answer generated with citations.
   - If timeout/failure occurs, extractive fallback is returned.
5. UI renders answer and source table; turn is appended to session memory.

## 8. Low-RAM Local LLM Strategy (Current Practical Setup)
- Installed local model: `llama3.2:1b` via Ollama.
- Stable low-memory settings used in scripts/UI:
  - small `k`
  - controlled `num_ctx`
  - capped `num_predict`
  - increased timeout to avoid false failures on CPU-only systems

## 9. What Is Implemented vs Pending

Implemented:
- Multimodal genomic + phenotypic + fusion inference.
- FastAPI service with persistence/export.
- Streamlit dashboard with prediction and multi-turn RAG chat.
- Local literature indexing pipeline (download -> embed -> persist).
- Local Ollama integration with fallback path.
- RLHF feedback logging endpoint.
- Online PPO-based RLHF policy training from feedback (rating + remarks), with checkpoint persistence.

Pending/Next:
- Tight coupling of PPO policy outputs with generation controls (retrieval/prompt policy actions).
- Stronger evaluation suite for RAG answer quality (faithfulness/citation scoring).
- Optional containerized deployment profile.
- Access control and production hardening (auth, restricted CORS, secrets handling).

## 10. Meeting Demo Runbook

Terminal 1 (API):
```powershell
.\.venv\Scripts\python -m uvicorn phd_novel_model.src.api_server:app --host 127.0.0.1 --port 8000
```

Terminal 2 (UI):
```powershell
.\.venv\Scripts\python -m streamlit run phd_novel_model\ui\web_app.py
```

Optional (verify Ollama):
```powershell
ollama --version
ollama run llama3.2:1b "Say ready"
```

Demo flow:
1. Run one patient prediction in `Predict` tab.
2. Show risk outputs + RAG clinical insight with cited sources.
3. Open `RAG Chat` tab and ask 2-3 follow-up questions to demonstrate multi-turn memory.
4. Show `History` and `Export` tabs for audit/reporting.
5. Submit one feedback entry in `Feedback` tab.

## 11. Risks and Mitigations
- Risk: local LLM timeout on low RAM.
  - Mitigation: reduced top-k/context, higher timeout, extractive fallback.
- Risk: missing or stale RAG index.
  - Mitigation: startup check with fallback, explicit indexing scripts.
- Risk: dependency drift (LangChain ecosystem).
  - Mitigation: version-compatible imports + frozen environment file.

## 12. Conclusion
The project now functions as a complete multimodal prediction and explainability stack with local RAG and meeting-ready interactive demonstration. The architecture is modular, testable in stages, and practical for constrained hardware using local-first defaults.
