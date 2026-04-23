from fastapi import FastAPI, Body, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import sys
import os
import csv
import io
import datetime
from typing import Any, Dict, List
try:
    import torch
except OSError:
    print("Warning: PyTorch DLL load failed. Running in fallback mode.")
    torch = None

# Add project root to path to import local modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model.genomic import GenomicPredictor
from src.model.phenotypic import PhenotypicPredictor
from src.model.fusion import FusionModel
from src.rag.rag_system import RAG_System
from src.rag.local_rag import LocalRAGService
from src.rlhf.feedback import RLHF_Feedback_Logger
from src.database import init_db, save_patient_record, list_patient_records

class PatientInput(BaseModel):
    patient_id: str = "Unknown"
    name: str = "Anonymous"
    dna: str
    bmi: float
    age: int
    hba1c: float
    family_history: int
    sedentary_hours: float


class RAGChatInput(BaseModel):
    question: str
    k: int = 3
    mode: str = "ollama"
    style: str = "thesis"
    ollama_model: str = "llama3.2:1b"
    ollama_url: str = "http://127.0.0.1:11434/api/chat"
    ollama_timeout_seconds: int = 900
    ollama_num_predict: int = 220
    ollama_num_ctx: int = 1024
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    gemini_timeout_seconds: int = 120
    max_context_chars: int = 900
    chat_history: List[Dict[str, Any]] = Field(default_factory=list)

app = FastAPI(title="Diabetes Prediction API", version="1.0")

# Initialize Database
init_db()

# --- CORS ---
from fastapi.staticfiles import StaticFiles

# --- CORS ---
# Enable CORS so Stitch UI can talk to this script
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with specific UI URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount UI directory
ui_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui")
if os.path.exists(ui_dir):
    app.mount("/app", StaticFiles(directory=ui_dir, html=True), name="ui")
    print(f"UI mounted at /app (Directory: {ui_dir})")
else:
    print("Warning: UI directory not found.")

# --- INITIALIZE MODELS ---
# We initialize them once at startup
print("Initializing Models for API...")
test_mode = os.environ.get("GENOMEGPT_TEST_MODE") == "1"

if test_mode:
    class DummyGenomicPredictor:
        def predict(self, dna_seq):
            return [0.0] * 128, 0.1, ["rs7903146 (TCF7L2)"]

    class DummyPhenotypicPredictor:
        def __init__(self):
            self.model = None
            self.optimizer = None

        def predict(self, features):
            return 0.2

    class DummyFusionModel:
        def predict_scores(self, genomic_score, phenotypic_score):
            return 0.25

    class DummyRAGSystem:
        def generate_insight(self, final_risk_score, current_bmi, high_impact_snps):
            return "Test mode insight."

    genomic_model = DummyGenomicPredictor()
    phenotypic_model = DummyPhenotypicPredictor()
    fusion_model = DummyFusionModel()
    rag_system = DummyRAGSystem()
    feedback_logger = RLHF_Feedback_Logger()
else:
    genomic_model = GenomicPredictor()
    phenotypic_model = PhenotypicPredictor()
    fusion_model = FusionModel()

    rag_index_dir = os.environ.get("GENOMEGPT_RAG_INDEX_DIR", "data/research_proposal/chroma")
    rag_embedding_model = os.environ.get(
        "GENOMEGPT_RAG_EMBED_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    rag_top_k = int(os.environ.get("GENOMEGPT_RAG_TOP_K", "4"))

    rag_system = LocalRAGService(
        persist_dir=rag_index_dir,
        embedding_model=rag_embedding_model,
        k=rag_top_k,
    )
    if not rag_system.is_ready():
        print(f"Warning: Local RAG unavailable ({rag_system.error}). Falling back to mock RAG.")
        rag_system = RAG_System()

    feedback_logger = RLHF_Feedback_Logger()

# Train or load phenotypic model on startup
if not test_mode:
    if os.path.exists("phenotypic_model.pth"):
        phenotypic_model.load("phenotypic_model.pth")
    elif os.path.exists("phenotypic_model.json"): 
        # Handle XGBoost loading if we added that support to PhenotypicPredictor, 
        # but currently PhenotypicPredictor is mainly PyTorch/NumPy.
        # If using XGBoost, we'd need to adapt PhenotypicPredictor class.
        # For now, we will re-train synthetic fallback if .pth missing, 
        # or rely on the fact that PhenotypicPredictor is robust.
        pass
        
    # Fallback / Initial training if needed
    if phenotypic_model.model is None or (hasattr(phenotypic_model, 'optimizer') and phenotypic_model.optimizer is None and not os.path.exists("phenotypic_model.pth")):
         print("No saved PyTorch model found. Training on synthetic data...")
         phenotypic_model.train_model()


# --- ENDPOINTS ---

@app.get("/")
def health_check():
    return {"status": "active", "system": "Multimodal Diabetes Predictor"}

@app.post("/predict")
async def get_prediction(data: PatientInput):
    """
    Main prediction endpoint.
    Body: PatientInput (JSON)
    """
    try:
        # Extract inputs
        dna_seq = data.dna
        # Phenotypic features order: [bmi, age, hba1c, family_history, sedentary_hours]
        pheno_features = [
            data.bmi,
            data.age,
            data.hba1c,
            data.family_history,
            data.sedentary_hours
        ]
        
        # 1. Genomic Inference
        genomic_embedding, genomic_score, high_impact_snps = genomic_model.predict(dna_seq)
        
        # 2. Phenotypic Inference
        phenotypic_score = phenotypic_model.predict(pheno_features)
        
        # 3. Fusion Logic
        if hasattr(fusion_model, "predict_scores"):
            final_score = fusion_model.predict_scores(genomic_score, phenotypic_score)
        else:
            final_score = fusion_model.predict(genomic_embedding, phenotypic_score)
        
        # 4. Generate RAG Insight
        clinical_insight = rag_system.generate_insight(
            final_risk_score=final_score,
            current_bmi=data.bmi,
            high_impact_snps=high_impact_snps
        )
        
        # 5. Save to Database
        save_patient_record({
            'patient_id': data.patient_id,
            'name': data.name,
            'age': data.age,
            'bmi': data.bmi,
            'hba1c': data.hba1c,
            'dna': data.dna,
            'risk_score': final_score,
            'insight': clinical_insight
        })

        return {
            "patient_id": data.patient_id,
            "genomic_risk_score": round(genomic_score, 4),
            "phenotypic_risk_score": round(phenotypic_score, 4),
            "final_risk_score": round(final_score, 4),
            "high_impact_snps": high_impact_snps,
            "clinical_insight": clinical_insight,
            "status": "success"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback")
async def log_feedback(feedback: dict = Body(...)):
    """
    Endpoint for RLHF feedback.
    Expected JSON:
    {
        "patient_id": "PT-123",
        "insight": "...",
        "rating": 5,
        "remarks": "Good"
    }
    """
    try:
        remarks = feedback.get("remarks", "")
        comments = feedback.get("comments", "")
        result = feedback_logger.log_feedback(
            patient_id=feedback.get("patient_id", "Unknown"),
            clinical_insight=feedback.get("insight", ""),
            rating=feedback.get("rating", 0),
            comments=comments,
            remarks=remarks,
        )
        return {"status": "Feedback recorded", "rlhf": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag_chat")
async def rag_chat(data: RAGChatInput):
    """
    Chat endpoint over indexed research papers.
    """
    try:
        if hasattr(rag_system, "answer_question"):
            result = rag_system.answer_question(
                question=data.question,
                k=data.k,
                mode=data.mode,
                style=data.style,
                ollama_model=data.ollama_model,
                ollama_url=data.ollama_url,
                ollama_timeout_seconds=data.ollama_timeout_seconds,
                ollama_num_predict=data.ollama_num_predict,
                ollama_num_ctx=data.ollama_num_ctx,
                gemini_model=data.gemini_model,
                gemini_api_key=data.gemini_api_key,
                gemini_timeout_seconds=data.gemini_timeout_seconds,
                max_context_chars=data.max_context_chars,
                chat_history=data.chat_history,
            )
            return result

        return {
            "status": "error",
            "answer": "Local indexed RAG is not active. Restart API with local index available.",
            "sources": [],
            "mode_used": "none",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/patients")
async def get_patients(limit: int = 50):
    """
    Return recent patient prediction records for history/analysis.
    """
    try:
        records = list_patient_records(limit=limit)
        return {"items": records, "count": len(records)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/patients/export")
async def export_patients(limit: int = 1000):
    """
    Export recent patient prediction records as CSV.
    """
    try:
        records = list_patient_records(limit=limit)
        fieldnames = ["id", "patient_id", "name", "age", "bmi", "hba1c", "risk_score", "timestamp"]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow(row)
        buffer.seek(0)
        filename = f"patients_{datetime.date.today().isoformat()}.csv"
        headers = {"Content-Disposition": f"attachment; filename={filename}"}
        return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv", headers=headers)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
