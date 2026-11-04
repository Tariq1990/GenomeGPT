# GenomeGPT: Multimodal AI for Early Diabetes Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![FastAPI: 0.100+](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Status: REC--2 Defended](https://img.shields.io/badge/Status-REC--2%20Defended-emerald.svg)](https://tariq1990.github.io/GenomeGPT/)

> **A multimodal and retrieval-grounded artificial intelligence framework for early diabetes risk assessment with human feedback optimization.**  
> *PhD Research by Engr. Tariq Jamal (Doctoral Milestone • 2026)*

---

## 🌐 Live Portfolio & Interactive Simulator
Visit the interactive research website and live patient risk simulator:  
👉 **[https://tariq1990.github.io/GenomeGPT/](https://tariq1990.github.io/GenomeGPT/)**

---

## 🚀 Key Innovations

- 🧬 **Genomic Sequence Tokenization**: Hyena-DNA / Transformer-inspired embeddings projecting nucleotide k-mers into continuous latent risk space, with automated scanning for diabetogenic loci (e.g. *TCF7L2*, *PPARG*, *KCNJ11*, and `TAGCTAGCTAGC` motifs).
- 🩺 **Deep Clinical Phenotyping**: Multi-layer perceptron (MLP) regularized with Batch Normalization and Dropout, processing EHR metabolic indicators (HbA1c, BMI, Age, Sedentary Hours, Family History).
- ⚖️ **Calibrated Score Fusion**: Non-linear score-level logit fusion with interaction terms ($w_g=0.55, w_p=0.75, w_i=0.10$), achieving **ROC-AUC 0.7941** with bootstrap confidence intervals (+18.4% lift over unimodal EHR baselines).
- 📚 **Biomedical RAG Grounding**: Local ChromaDB vector retrieval over PubMed papers, generating citation-grounded clinical summaries to eradicate LLM hallucination.
- 🧑‍⚕️ **Clinician RLHF Optimization**: Closed-loop physician feedback logging with online Proximal Policy Optimization (PPO) policy updates.
- 🖥️ **Tri-Platform User Interfaces**: Web-based clinical simulator, interactive Streamlit diagnostic suite, and native PyQt desktop workstation.

---

## 🗂️ Newly Added Artifacts & Publications

| Category | File Path | Description |
|---|---|---|
| 🎓 **Doctoral Thesis** | [`Thesis/thesis_v1.pdf`](Thesis/thesis_v1.pdf) | Complete PhD Dissertation (3.75 MB) |
| 📄 **Research Paper v4** | [`paper_Genome_GPT/latex_paper_writing/GenomeGPT_v4.pdf`](paper_Genome_GPT/latex_paper_writing/GenomeGPT_v4.pdf) | Latest Peer-Reviewed Manuscript (2.48 MB) |
| 🎥 **Defense Video** | [`paper_Genome_GPT/GenomeGPT__Predicting_Diabetes_paper.mp4`](paper_Genome_GPT/GenomeGPT__Predicting_Diabetes_paper.mp4) | Committee Defense & Video Walkthrough (19.2 MB) |
| 📊 **REC-2 Defense Deck** | [`REC_2_prep/Final_GenomeGPT_Diabetes_Framework_Tariq_Jamal.pptx`](REC_2_prep/Final_GenomeGPT_Diabetes_Framework_Tariq_Jamal.pptx) | Official REC-2 Presentation Slides (17.7 MB) |
| 🔬 **Multimodal Synthesis** | [`paper_Genome_GPT/GenomeGPT_Multimodal_Diabetes_Prediction.pptx`](paper_Genome_GPT/GenomeGPT_Multimodal_Diabetes_Prediction.pptx) | Scientific Synthesis & Biochemistry Rationale (15.1 MB) |
| 📐 **System Architecture** | [`submission_final/docs/ARCHITECTURE.md`](submission_final/docs/ARCHITECTURE.md) | Technical System Design & Relational SQLite Schema |
| 📑 **Full Draft Manuscript** | [`submission_final/phd_novel_model/RESEARCH_PAPER_FULL_DRAFT.md`](submission_final/phd_novel_model/RESEARCH_PAPER_FULL_DRAFT.md) | Comprehensive Paper Draft with Empirical Logs |

---

## 📊 Empirical Benchmarks

| Model Configuration | Modalities | ROC-AUC | Avg Precision | F1-Score | Status |
|---|---|---|---|---|---|
| Unimodal Phenotypic Baseline | EHR Only | 0.6820 | 0.5120 | 0.3950 | Baseline |
| Unimodal Genomic Baseline | DNA Only | 0.6510 | 0.4890 | 0.3620 | Baseline |
| Naive Linear Fusion | Average | 0.7240 | 0.5580 | 0.4180 | Heuristic |
| **GenomeGPT Calibrated Fusion** | **Multimodal** | **0.7941** | **0.6347** | **0.4615** | **Proposed (+18.4% Lift)** |

---

## ⚡ Quick Start

### 1. Clone & Set Up
```bash
git clone https://github.com/Tariq1990/GenomeGPT.git
cd GenomeGPT

# Install dependencies
pip install -r submission_final/phd_novel_model/requirements.txt
```

### 2. Launch the High-Throughput FastAPI Inference Server
```powershell
# Windows PowerShell
.\submission_final\scripts\run_api.ps1

# Or via Python directly
cd submission_final/phd_novel_model
python src/api_server.py
```
*API Swagger Documentation is automatically available at `http://127.0.0.1:8000/docs`.*

### 3. Launch the Clinical UI
```powershell
# Streamlit Multi-Page App
.\submission_final\scripts\run_streamlit.ps1

# Or Native PyQt Desktop Client
.\submission_final\scripts\run_pyqt.ps1
```

---

## 🧑‍🔬 About the Author

**Engr. Tariq Jamal**  
*Technical Project Manager | PhD Scholar (AI & Data Science) | Lead AI Engineer*  
- 🌐 **Personal Portfolio**: [https://tariq1990.github.io/](https://tariq1990.github.io/)  
- 💼 **LinkedIn**: [https://www.linkedin.com/in/engr-tariq-jamal-0b601b93](https://www.linkedin.com/in/engr-tariq-jamal-0b601b93)  
- 💻 **GitHub**: [https://github.com/Tariq1990](https://github.com/Tariq1990)  
- 🏅 **Verified Credly Badges**: [https://www.credly.com/users/tariq-jamal.1d192d9b](https://www.credly.com/users/tariq-jamal.1d192d9b)  
- ✉️ **Email**: `engr.tariqjamal1990@gmail.com`  

---

## 📖 Citation

If you utilize this research framework, benchmarks, or code in your work, please cite:

```bibtex
@phdthesis{jamal2026genomegpt,
  title     = {GenomeGPT: A Multimodal and Retrieval-Grounded Framework for Early Diabetes Risk Assessment with Human Feedback Optimization},
  author    = {Jamal, Engr. Tariq},
  year      = {2026},
  school    = {PhD Research in Artificial Intelligence & Data Science},
  url       = {https://tariq1990.github.io/GenomeGPT/},
  note      = {Doctoral REC-2 Defense Milestone}
}
```

---

## ⚖️ License & Ethical Disclaimer
This project is licensed under the [MIT License](submission_final/phd_novel_model/LICENSE).  
**Disclaimer**: GenomeGPT is an academic research prototype intended for decision support and translational study. It does not replace independent clinical judgment or certified diagnostic testing.