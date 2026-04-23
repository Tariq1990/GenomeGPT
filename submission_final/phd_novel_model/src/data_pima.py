import os
import pandas as pd

from src.data_generation import generate_synthetic_dna


def build_multimodal_from_pima(pima_csv: str, out_csv: str):
    """
    Convert Pima diabetes dataset into multimodal schema expected by the pipeline.
    """
    if not os.path.exists(pima_csv):
        raise FileNotFoundError(f"Pima CSV not found: {pima_csv}")

    df = pd.read_csv(pima_csv)
    if "Outcome" not in df.columns or "Glucose" not in df.columns:
        raise ValueError("Pima dataset schema not detected (missing Outcome/Glucose).")

    out = pd.DataFrame()
    out["age"] = df["Age"]
    out["bmi"] = df["BMI"]
    out["hba1c"] = (df["Glucose"] + 46.7) / 28.7
    out["family_history"] = (df["DiabetesPedigreeFunction"] > 0.5).astype(int)
    out["sedentary_hours"] = 6.0
    out["label"] = df["Outcome"].astype(int)

    dna = []
    for label in out["label"].tolist():
        risk_type = "high" if label == 1 else "low"
        dna.append(generate_synthetic_dna(length=256, risk_level=risk_type))
    out["dna_sequence"] = dna

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"Saved Pima multimodal dataset to {out_csv}")
