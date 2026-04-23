import pandas as pd
import numpy as np
import random
import os

def generate_synthetic_dna(length=100, risk_level="low"):
    """Generates a synthetic DNA sequence with specific risk motifs."""
    bases = ['A', 'C', 'G', 'T']
    seq = ''.join(random.choices(bases, k=length))
    
    # Inject a 'risk motif' for high-risk patients (simulating a T2D SNP)
    if risk_level == "high":
        mutation_idx = random.randint(0, length-10)
        # TCF7L2 is a well-known T2D risk variant gene
        seq = seq[:mutation_idx] + "TCF7L2" + seq[mutation_idx+6:] 
    return seq

def generate_multimodal_data(n_patients=1000):
    data = []
    print(f"Generating {n_patients} synthetic patient records...")
    
    for i in range(n_patients):
        # 1. Generate Phenotypic Data (Branch B) - Features based on feedback
        # Age: 20-80
        age = random.randint(20, 80)
        
        # BMI: Correlated with Age slightly, mean 25
        # Logic: Older people might have slightly higher BMI on average in this distro
        bmi = np.random.normal(25 + (age/20), 5)
        bmi = max(15, min(50, bmi)) # Clip realistic bounds
        
        # HbA1c: Normal 4-5.6, Pre 5.7-6.4, Diabetic 6.5+
        # Correlate with BMI
        hba1c_base = 5.0 + (bmi - 25) * 0.1 
        hba1c = np.random.normal(hba1c_base, 0.5)
        
        # Family History: 0 or 1
        family_hist = 1 if random.random() < 0.3 else 0
        
        # Sedentary Hours: 0-16
        sedentary = np.random.normal(6, 2)
        sedentary = max(0, min(16, sedentary))
        
        # 2. Determine Ground Truth Label (for training)
        # Simple logical rule for "Ground Truth" to allow model to learn something
        # Risk factors: High BMI, High Age, High HbA1c, Fam Hist
        
        risk_score = (bmi * 0.4) + (age * 0.2) + (hba1c * 10) + (family_hist * 10) + (sedentary * 0.5)
        # Threshold (arbitrary for synthesis)
        # e.g. bmi 30 * .4 = 12, age 50 * .2 = 10, hba1c 6 * 10 = 60 => 82
        # e.g. bmi 22 * .4 = 8.8, age 30 * .2 = 6, hba1c 5 * 10 = 50 => 64.8
        
        is_diabetic = 1 if risk_score > 85 else 0
        
        # 3. Generate Genomic Data (Branch A)
        # Correlate DNA risk with Phenotypic outcome to show Multimodal value
        # If diabetic, higher chance of having the risk motif
        risk_type = "high" if (is_diabetic and random.random() > 0.3) else "low"
        dna_sequence = generate_synthetic_dna(length=256, risk_level=risk_type)
        
        data.append({
            'patient_id': f"PAT_{i:04d}",
            'age': int(age),
            'bmi': round(bmi, 2),
            'hba1c': round(hba1c, 2),
            'family_history': family_hist,
            'sedentary_hours': round(sedentary, 1),
            'dna_sequence': dna_sequence,
            'label': is_diabetic
        })
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Ensure data directory exists
    os.makedirs("data/processed", exist_ok=True)
    
    df_synthetic = generate_multimodal_data(1000)
    output_path = "data/processed/synthetic_multimodal_patients.csv"
    df_synthetic.to_csv(output_path, index=False)
    
    print(f"✅ Created 1,000 synthetic patient records at {output_path}!")
    print(df_synthetic[['patient_id', 'bmi', 'hba1c', 'label']].head())
