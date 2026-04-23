import sys
import os
import numpy as np

# Try importing torch to see if it works, otherwise set flag
try:
    import torch
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    print("\n[System Warning] PyTorch not available or DLL error detected.")
    print("[System Warning] Running 'The Brain' in SIMULATION/MOCK MODE (NumPy Fallback).\n")

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.model.genomic import GenomicPredictor
from src.model.phenotypic import PhenotypicPredictor
from src.model.fusion import FusionModel
from src.rag.rag_system import RAG_System
from src.rlhf.feedback import RLHF_Feedback_Logger
from src.data_loader import DiabetesDataLoader

def main():
    print("=== 'The Brain' Architecture: Multimodal Diabetes Prediction System ===")
    if HAS_TORCH:
        print("   [System] Initializing PyTorch Models...")
    else:
        print("   [System] Initializing NumPy Fallback Models...")
    
    # 1. Initialize Components
    # Branch A: HyenaDNA
    genomic_model = GenomicPredictor(d_model=128)
    # Branch B: Clinical MLP
    phenotypic_model = PhenotypicPredictor(input_dim=5)
    # Fusion: MLP
    fusion_model = FusionModel(genomic_dim=128, phenotypic_dim=1)
    
    rag_system = RAG_System(use_real_pubmed=False) # Set True if API key available
    feedback_logger = RLHF_Feedback_Logger()
    
    # 2. Simulate Data
    print("\n   [Data] Loading/Simulating Patient Data...")
    patient_id = "PT-8821"
    dna_sequence = "ATCG" * 50 + "TCF7L2" + "GCTA" * 20 # Contains risk variant
    # [BMI, Age, HbA1c, FamilyHist, Sedentary]
    phenotypic_features = [31.5, 52, 7.1, 1, 6.5] 
    
    print(f"      Patient ID: {patient_id}")
    print(f"      Clinical: BMI={phenotypic_features[0]}, HbA1c={phenotypic_features[2]}")

    # 3. Execution Flow
    # Step A: Genomic
    print("\n--- Step 1: Branch A (Genomic Foundation Model) ---")
    g_emb, g_score, snps = genomic_model.predict(dna_sequence)
    print(f"   [HyenaDNA] Embedding extracted (Dim: {len(g_emb)})")
    print(f"   [HyenaDNA] Internal Risk Score: {g_score:.4f}")
    print(f"   [HyenaDNA] Variants Found: {snps}")

    # Step B: Phenotypic
    print("\n--- Step 2: Branch B (Clinical MLP) ---")
    p_score = phenotypic_model.predict(phenotypic_features)
    print(f"   [MLP] Clinical Risk Score: {p_score:.4f}")

    # Step C: Fusion
    print("\n--- Step 3: Fusion Layer (Integration) ---")
    if hasattr(fusion_model, "predict_scores"):
        final_risk = fusion_model.predict_scores(g_score, p_score)
    else:
        final_risk = fusion_model.predict(g_emb, p_score)
    print(f"   [The Brain] FINAL DIAGNOSTIC SCORE: {final_risk:.4f}")

    # Step D: RAG
    print("\n--- Step 4: RAG System (Literature Retrieval) ---")
    insight = rag_system.generate_insight(final_risk, phenotypic_features[0], snps)
    print(insight)

    # Step E: RLHF
    print("\n--- Step 5: Reinforcement Learning (RLHF) ---")
    print("   [Clinician Interface] Please rate the insight (1-5):")
    # Simulate valid input
    rating = 4
    comments = "Good validation of TCF7L2, but emphasize diet more."
    print(f"   > Clinician entered: {rating}/5 - '{comments}'")
    
    feedback_logger.log_feedback(patient_id, insight, rating, comments)
    print("   [System] System updated via PPO step based on feedback.")

    print("\n=== Execution Complete ===")

if __name__ == "__main__":
    main()
