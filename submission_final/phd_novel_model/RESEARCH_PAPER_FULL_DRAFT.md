# GenomeGPT: A Multimodal and Retrieval-Grounded Framework for Early Diabetes Risk Assessment with Human Feedback Optimization

**Author:** Engr. Tariq Jamal  
**Affiliation:** PhD Research, GenomeGPT Thesis Project  
**Version Date:** February 27, 2026

## Abstract
Early diabetes risk assessment systems often rely on limited clinical variables and provide weak explainability for decision support. This project introduces **GenomeGPT**, an end-to-end research platform that integrates genomic sequence signals, phenotypic clinical indicators, score-level multimodal fusion, retrieval-augmented generation (RAG) over indexed research literature, and reinforcement learning from human feedback (RLHF). The implemented system exposes a production-style API, multiple user interfaces, persistent audit storage, experiment logging, and report generation utilities. Empirical runs on synthetic multimodal cohorts show fusion performance up to ROC-AUC 0.7941 with bootstrap confidence intervals, while also revealing instability under alternative fusion settings, motivating further calibration and external validation. The platform demonstrates a practical translational pipeline from REC-1 conceptual artifacts to a functioning, testable, and extensible thesis-grade prototype.

## 1. Introduction
Type 2 diabetes mellitus is a major global health burden, and delayed risk identification can reduce opportunities for early intervention. Standard predictive pipelines typically emphasize tabular clinical risk factors, while genomic risk integration and evidence-grounded explanation are often limited in operational systems.

This thesis project addresses three connected gaps:
1. Multimodal risk modeling across genomic and phenotypic evidence.
2. Clinically interpretable and citation-grounded explanation via retrieval over biomedical literature.
3. Iterative model behavior refinement via clinician-facing feedback signals.

GenomeGPT has been developed as a complete system rather than a standalone model: data processing, training, calibration, inference API, chat interface, feedback logging, RLHF updates, experiment tracking, and automated reporting are all implemented within one repository.

## 2. Background and Motivation
The REC_1 artifacts (problem statement, scope and significance, framework diagrams, and methodology flowcharts) frame the project as an interdisciplinary data-science and bioinformatics effort targeting early-stage diabetes prediction and practical clinical utility. This project operationalizes that framing by building:
- A multimodal predictive backbone.
- A retrieval-grounded explanation layer.
- A human-in-the-loop optimization loop.

The motivation is not only higher predictive performance but also **trustworthy and inspectable outputs** suitable for committee review, research reproducibility, and future translational deployment.

## 3. System Overview
GenomeGPT is implemented around a FastAPI backend and modular model stack.

### 3.1 Major Components
- **Genomic branch** (`src/model/genomic.py`): sequence tokenization, embedding extraction, and genomic risk scoring with fallback modes.
- **Phenotypic branch** (`src/model/phenotypic.py`): MLP-based risk predictor using BMI, age, HbA1c, family history, and sedentary time.
- **Fusion layer** (`src/model/fusion.py`): weighted sigmoid or weighted average score fusion with optional learned MLP checkpoint path.
- **RAG subsystem** (`src/rag/local_rag.py`, `src/rag/rag_system.py`): local Chroma retrieval, extractive summarization, and generation backends (Ollama and Gemini).
- **RLHF subsystem** (`src/rlhf/feedback.py`): clinician feedback logging and online PPO updates over text-derived state features.
- **Persistence** (`src/database.py`): SQLite tables for patient predictions and feedback records.
- **Serving and integration** (`src/api_server.py`): inference, chat, feedback, history, and export endpoints.
- **Interfaces** (`ui/web_app.py`, `ui/index.html`, `ui/script.js`, `ui/main_window.py`): Streamlit, HTML/JS, and PyQt pathways.

### 3.2 API Endpoints
Implemented endpoints include:
- `GET /`: health status.
- `POST /predict`: multimodal risk and insight generation.
- `POST /rag_chat`: citation-aware literature Q&A.
- `POST /feedback`: rating and remarks capture with PPO update trigger.
- `GET /patients`: recent history.
- `GET /patients/export`: CSV export.

## 4. Data and Preprocessing
### 4.1 Synthetic Multimodal Generation
`src/data_generation.py` creates synthetic patient cohorts with linked phenotypic features and DNA-like sequences. Ground-truth labels are generated from a heuristic risk function over age, BMI, HbA1c, family history, and sedentary hours. A high-risk motif injection strategy introduces correlation between label and genomic sequence features.

### 4.2 Pima Integration Path
`src/data_pima.py` provides an adapter from Pima diabetes records to the multimodal schema:
- HbA1c is approximated from glucose.
- Family-history proxy is derived from pedigree function.
- Synthetic DNA is generated to complete multimodal records.

### 4.3 Runtime Persistence
SQLite stores prediction runs and feedback entries for auditability and downstream analysis. Schema migration support includes backward-compatible patient ID handling.

## 5. Modeling Methodology
### 5.1 Genomic Branch
The genomic module supports PyTorch execution with embedding and Hyena-like projection blocks, plus fallback behavior for constrained environments. It outputs:
- Genomic embedding vector.
- Genomic risk score.
- High-impact marker list.

A motif-based adjustment mechanism boosts genomic risk when a known diabetus signature sequence is present, avoiding hard overwrite to preserve smoother model behavior.

### 5.2 Phenotypic Branch
The phenotypic module uses a compact MLP with batch normalization and dropout (PyTorch path) and a NumPy sigmoid approximation fallback. Feature inputs are fixed as:
- BMI
- Age
- HbA1c
- Family history
- Sedentary hours/day

### 5.3 Fusion Strategy
Fusion supports:
- **Weighted sigmoid over logits** (default calibrated style).
- **Weighted average baseline** (for grid search comparisons).
- Optional **MLP fusion checkpoint** if available.

Fusion behavior is externally configurable through `config/parameters.yaml`, enabling calibration and reproducible configuration snapshots.

## 6. Retrieval-Augmented Clinical Insight
### 6.1 Indexed Knowledge Base
Pipeline scripts support:
- Open-access paper acquisition (`scripts/download_rag_papers.py`) via Europe PMC.
- PDF chunking and embedding (`scripts/build_rag_index.py`) with persisted Chroma index.

### 6.2 Retrieval and Generation
`LocalRAGService` performs semantic retrieval and produces:
- Structured source lists with metadata and snippet evidence.
- Extractive summaries as deterministic fallback.
- Generator-backed responses with citations in two modes:
  - **Ollama** (local model inference).
  - **Gemini 2.5 Flash** (API-backed inference).

A style switch supports concise versus thesis-style outputs. Multi-turn chat is supported by history-aware retrieval query composition.

## 7. Human Feedback and PPO-Based RLHF
### 7.1 Feedback Loop
The system captures:
- `rating` (1–5).
- `remarks`/`comments` free text.

This feedback is persisted and then transformed into PPO training samples.

### 7.2 PPO Formulation (Implemented)
The RLHF module implements:
- Policy-value network with shared backbone and actor/critic heads.
- Text-feature state encoding (length, lexical signals, sentiment-like keyword cues).
- Reward shaping from rating plus remarks polarity terms.
- PPO clipped objective with entropy and value losses.
- Mini-buffer online updates and checkpoint persistence (`data/rlhf/ppo_policy.pt`).

Current status: PPO updates are operational, while tighter coupling between learned policy actions and downstream generation control remains future work.

## 8. Training, Calibration, and Evaluation Pipeline
### 8.1 Orchestration
The project includes stage-specific scripts and an end-to-end orchestrator (`scripts/run_all.ps1`) for:
1. Training pipeline execution.
2. Fusion calibration.
3. Model evaluation and experiment logging.
4. Fusion grid-search baseline.
5. PDF report generation with plots.

### 8.2 Calibration and Baselines
- `src/calibrate_fusion.py`: logistic-regression-based calibration over logit-transformed branch scores.
- `src/grid_search_fusion.py`: weighted-average baseline sweep for selected metrics.

### 8.3 Metrics
`src/analysis/evaluation.py` computes:
- ROC-AUC
- Average precision
- F1
- Precision
- Recall
- Brier score
- Bootstrap confidence intervals (default 200 resamples)

### 8.4 Visualization and Reporting
Generated artifacts include ROC, PR, and calibration plots plus compiled PDF reports (`src/generate_report.py`).

## 9. Empirical Results
Documented evaluation runs (from `docs/EXPERIMENTS.md` and `data/processed/metrics_*`) include:

### Run A (20260207-134232)
- Dataset: `data/processed/synthetic_multimodal_patients.csv` (1000 rows)
- Fusion ROC-AUC: **0.7941**
- Fusion Average Precision: **0.6347**
- Fusion F1: **0.4615**
- Fusion Brier: **0.5607**
- Bootstrap CIs available for key metrics.

### Run B (20260207-134518)
- Fusion ROC-AUC: **0.5000**
- Fusion Average Precision: **0.3000**
- Fusion F1: **0.0000**
- Fusion Brier: **0.2884**

### Interpretation
The two runs demonstrate that the system can reach moderately strong discrimination in some settings but exhibits instability under alternate fusion configurations. This supports the current roadmap emphasis on calibration hardening, ablation studies, and more robust training/evaluation protocol design.

## 10. Interfaces and Usability
### 10.1 Streamlit Research Dashboard
`ui/web_app.py` provides:
- Predict workflow.
- RAG chat with selectable mode/model/style.
- Export of run artifacts.
- History inspection.
- Feedback submission.

### 10.2 HTML/JS App
`ui/index.html` + `ui/script.js` supports browser-based interaction and feedback capture.

### 10.3 PyQt Path
Desktop entry points remain available for local UI workflows.

## 11. Testing and Quality Control
`tests/test_api.py` provides API-level checks (test mode) for:
- Health endpoint.
- Prediction execution.
- History retrieval.
- CSV export.

This establishes a minimum regression safety net; expanded integration tests for RAG and RLHF behavior are identified as near-term work.

## 12. Reproducibility and Project Operations
The repository includes:
- Environment setup and runbooks (`docs/REPRODUCIBILITY.md`).
- Experiment logging template and run entries (`docs/EXPERIMENTS.md`).
- Change tracking (`docs/CHANGELOG.md`).
- Architectural documentation (`docs/ARCHITECTURE.md`).

PowerShell wrappers standardize execution across training, evaluation, serving, and testing, reducing setup variance.

## 13. Research Contributions
This work contributes:
1. A practical multimodal diabetes risk framework integrating genomic and phenotypic signals.
2. A retrieval-grounded explanation layer with source-aware outputs.
3. An implemented clinician-feedback loop with PPO-based RLHF updates.
4. A full-stack research platform (model + API + UI + persistence + evaluation tooling).
5. A reproducibility-oriented pipeline suitable for thesis reporting and committee review.

## 14. Limitations
Key current limitations are:
- Heavy dependence on synthetic/derived data in demonstrated runs.
- Limited external clinical validation and fairness analysis.
- Incomplete end-to-end RLHF policy coupling to generation controls.
- Production hardening gaps (authentication, tighter CORS policies, secret management discipline).

## 15. Ethical and Safety Considerations
This system is a research prototype and not a clinical decision authority. Recommendations include:
- Strict de-identification and sensitive-data handling.
- Human oversight for all high-stakes decisions.
- Transparent communication of model uncertainty.
- Guardrails against unsupported or hallucinated clinical claims in generated text.

## 16. Future Work
Planned next steps:
1. Expand to larger and clinically representative datasets.
2. Perform full ablation studies (genomic vs phenotypic vs fusion).
3. Quantify RLHF impact on faithfulness and utility with controlled protocols.
4. Add stronger RAG-specific evaluation (citation correctness, groundedness).
5. Harden deployment security and operational governance.

## 17. Conclusion
GenomeGPT has progressed from REC-1 conceptual foundations to a functioning multimodal, retrieval-grounded, feedback-aware research platform. The implementation now spans prediction, explanation, chat interaction, feedback optimization, experiment tracking, and report generation. Initial empirical evidence is promising but variable, reinforcing the need for stronger calibration, validation breadth, and rigorous comparative evaluation. As a thesis system, GenomeGPT now provides a substantive base for REC-2 and publication-oriented refinement.

## Appendix A: Key Repository Artifacts
- `phd_novel_model/src/model/` (genomic, phenotypic, fusion, training helpers)
- `phd_novel_model/src/rag/` (local retrieval and fallback RAG systems)
- `phd_novel_model/src/rlhf/feedback.py` (PPO RLHF implementation)
- `phd_novel_model/src/api_server.py` (backend API)
- `phd_novel_model/ui/` (Streamlit + HTML + PyQt interfaces)
- `phd_novel_model/src/evaluate_models.py` and `src/generate_report.py`
- `scripts/` (data ingest, index build, run orchestration, tests)
- `docs/` (architecture, roadmap, reproducibility, experiments, changelog)
- `REC_1/` (proposal-stage diagrams and methodological figures)

## Appendix B: Suggested Citation Metadata (Draft)
**Title:** GenomeGPT: A Multimodal and Retrieval-Grounded Framework for Early Diabetes Risk Assessment with Human Feedback Optimization  
**Author:** Engr. Tariq Jamal  
**Year:** 2026  
**Type:** PhD research manuscript draft
