# GenomeGPT

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)

A multimodal AI framework for diabetes prediction combining genomic sequences and clinical data using advanced machine learning models.

## 🚀 Overview

GenomeGPT is a PhD research project that develops innovative multimodal approaches for early diabetes detection. The system integrates genomic sequence analysis with clinical phenotypes to provide personalized risk assessment for type 2 diabetes using state-of-the-art AI and machine learning techniques.

### Key Components

- **Genomic Analysis**: Advanced processing of DNA sequences to identify diabetes-associated genetic markers
- **Clinical Integration**: Fusion of genomic data with clinical parameters (BMI, HbA1c, family history, etc.)
- **Novel AI Models**: Custom fusion algorithms combining multiple data modalities
- **Interactive Interfaces**: Web-based UIs for research and clinical applications
- **RAG System**: Retrieval-Augmented Generation for medical literature integration

## ✨ Features

- 🔬 **Multimodal Fusion**: Combines genomic and phenotypic data for superior prediction accuracy
- 🤖 **AI-Powered**: Utilizes transformer-based models and novel fusion algorithms
- 🌐 **Web Interface**: Interactive dashboards for risk assessment and data visualization
- 📊 **Comprehensive Evaluation**: Extensive testing with multiple datasets and metrics
- 🔍 **Research Tools**: Built-in experimentation framework and reproducibility tools
- 📚 **Documentation**: Detailed research papers, architecture docs, and API references

## 🏗️ Architecture

The system consists of several key modules:

- `phd_novel_model/`: Core Python implementation with models, API, and UIs
- `submission_final/`: Complete research submission with data and documentation
- `data/`: Genomic sequences, clinical datasets, and processed data
- `docs/`: Research documentation, experiments, and reproducibility guides

## 📋 Prerequisites

- Python 3.8+
- pip package manager
- Git (for cloning)

## 🚀 Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/GenomeGPT/GenomeGPT.git
   cd GenomeGPT
   ```

2. **Install dependencies**
   ```bash
   pip install -r submission_final/phd_novel_model/requirements.txt
   ```

3. **Run the API server**
   ```bash
   # Windows PowerShell
   .\submission_final\phd_novel_model\REC_2\scripts\run_api.ps1

   # Or manually
   cd submission_final/phd_novel_model
   python src/api_server.py
   ```

4. **Access the web interface**
   - Open your browser to `http://127.0.0.1:8000/app/`
   - Or run the Streamlit UI: `streamlit run ui/web_app.py`

## 📖 Documentation

- **[Research Paper](submission_final/phd_novel_model/RESEARCH_PAPER_FULL_DRAFT.md)**: Full methodology and results
- **[Project Report](submission_final/phd_novel_model/PROJECT_REPORT.md)**: Implementation details
- **[Architecture](submission_final/docs/ARCHITECTURE.md)**: Technical system design
- **[Experiments](submission_final/docs/EXPERIMENTS.md)**: Research methodology and reproducibility
- **[Data Guide](submission_final/data/README.md)**: Dataset information and handling

## 🧪 Running Experiments

```bash
# Run all tests
.\submission_final\phd_novel_model\REC_2\scripts\run_tests.ps1

# Train models
.\submission_final\phd_novel_model\REC_2\scripts\run_train.ps1

# Evaluate performance
.\submission_final\phd_novel_model\REC_2\scripts\run_eval.ps1

# Generate reports
.\submission_final\phd_novel_model\REC_2\scripts\run_report.ps1
```

## 🗂️ Project Structure

```
GenomeGPT/
├── index.html                 # Project website
├── script.js                  # Website JavaScript
├── style.css                  # Website styles
├── GenomeGPT.png             # Project logo
├── submission_final/
│   ├── phd_novel_model/       # Core Python implementation
│   │   ├── src/               # Source code
│   │   │   ├── model/         # AI models
│   │   │   ├── rag/           # RAG system
│   │   │   ├── analysis/      # Evaluation tools
│   │   │   └── ui/            # Web interfaces
│   │   ├── config/            # Configuration files
│   │   ├── data/              # Sample datasets
│   │   ├── tests/             # Unit tests
│   │   └── REC_2/scripts/     # Run scripts
│   ├── data/                  # Research datasets
│   └── docs/                  # Documentation
└── README.md                  # This file
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](submission_final/phd_novel_model/LICENSE) file for details.

## 📧 Contact

For questions or collaboration opportunities:

- **Project Lead**: [Your Name]
- **Email**: [your.email@example.com]
- **GitHub**: [https://github.com/GenomeGPT](https://github.com/GenomeGPT)
- **Personal Website**: [https://tariq1990.github.io/](https://tariq1990.github.io/)
- **LinkedIn**: [Your LinkedIn Profile]

## 🙏 Acknowledgments

- This research is part of a PhD thesis in Artificial Intelligence and Data Science
- Special thanks to [supervisors/advisors] for guidance and support
- Built with FastAPI, PyTorch, scikit-learn, and other open-source tools

## 🔗 Links

- [Live Demo](https://genomegpt.github.io) (when deployed)
- [Research Paper](submission_final/phd_novel_model/RESEARCH_PAPER_FULL_DRAFT.md)
- [API Documentation](http://127.0.0.1:8000/docs) (when running locally)

---

⭐ **Star this repository** if you find it useful!</content>
<parameter name="filePath">c:\Users\Engr.Tariq Jamal\Documents\GitHub\GenomeGPT\README.md