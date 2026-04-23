import pandas as pd
import numpy as np
import os
import sys

# PyTorch (Primary for "The Brain" architecture)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from src.model.phenotypic import PhenotypicPredictor
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    print("PyTorch not found or DLL error. Using XGBoost fallback path.")

# Fallback / Comparison
try:
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

def train_phenotypic_model(data_path):
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Check if this is the "Real" Pima/Diabetes dataset or our Synthetic one
    # Pima columns: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
    # Model expects: bmi, age, hba1c, family_history, sedentary_hours
    
    if "Glucose" in df.columns and "Outcome" in df.columns:
        print("Detected Real/Pima Dataset schema.")
        # Map/Engineer features to match Branch B input
        # BMI -> BMI
        # Age -> Age
        # Glucose -> Proxy for HbA1c (roughly)
        # DiabetesPedigreeFunction -> Proxy for FamilyHistory
        # Sedentary -> Not present, we will impute average or 0
        
        # 1. Map Columns
        X_df = pd.DataFrame()
        X_df['bmi'] = df['BMI']
        X_df['age'] = df['Age']
        # HbA1c approximation: (Glucose + 46.7) / 28.7 (Generic formula for est. Average Glucose to HbA1c)
        X_df['hba1c'] = (df['Glucose'] + 46.7) / 28.7
        # Family Hist: Binarize Pedigree Function or just keep as continuous score? 
        # Model expects 0/1 usually for embedding but MLP can take float. Let's normalize DPF.
        X_df['family_history'] = (df['DiabetesPedigreeFunction'] > 0.5).astype(int) 
        # Sedentary: Impute mean (e.g., 6 hours)
        X_df['sedentary_hours'] = 6.0 
        
        X = X_df[['bmi', 'age', 'hba1c', 'family_history', 'sedentary_hours']].values
        y = df['Outcome'].values
        
        feature_cols = ['bmi', 'age', 'hba1c', 'family_history', 'sedentary_hours']
        print("Mapped columns: Glucose->HbA1c, DPF->FamilyHist, Imputed Sedentary.")
        
    else:
        # Synthetic Schema
        feature_cols = ['bmi', 'age', 'hba1c', 'family_history', 'sedentary_hours']
        X = df[feature_cols].values
        y = df['label'].values
    
    print(f"Features: {feature_cols}")
    print(f"Data Shape: {X.shape}")

    # 1. Train PyTorch MLP (The Brain Architecture)
    if HAS_TORCH:
        print("\n--- Training Branch B (PyTorch MLP + Adam) ---")
        # Split
        split_idx = int(0.8 * len(X))
        X_train = torch.tensor(X[:split_idx], dtype=torch.float32)
        y_train = torch.tensor(y[:split_idx], dtype=torch.float32).unsqueeze(1)
        
        X_test = torch.tensor(X[split_idx:], dtype=torch.float32)
        y_test = torch.tensor(y[split_idx:], dtype=torch.float32).unsqueeze(1)
        
        # Init Model
        model = PhenotypicPredictor(input_dim=len(feature_cols))
        
        # Train Loop (Manually here to show flow, or use model.train_model)
        model.train()
        epochs = 50
        for epoch in range(epochs):
            model.optimizer.zero_grad()
            outputs = model(X_train)
            loss = model.criterion(outputs, y_train)
            loss.backward()
            model.optimizer.step()
            
            if (epoch+1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test)
            predicted = (test_outputs > 0.5).float()
            accuracy = (predicted == y_test).float().mean()
            print(f"PyTorch MLP Accuracy: {accuracy.item():.4f}")
            
            # Save the trained model
            model.save("phenotypic_model.pth")
            print("Model weights saved to phenotypic_model.pth")

    # 2. Train XGBoost (User Request / Robust Baseline)
    if HAS_XGB:
        print("\n--- Training Branch B (XGBoost Baseline) ---")
        X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(X, y, test_size=0.2, random_state=42)
        
        xgb_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, use_label_encoder=False, eval_metric='logloss')
        xgb_model.fit(X_train_np, y_train_np)
        
        preds = xgb_model.predict(X_test_np)
        acc = accuracy_score(y_test_np, preds)
        print(f"XGBoost Accuracy: {acc:.4f}")
        
        xgb_model.save_model("phenotypic_model.json")
        print("Saved XGBoost model to 'phenotypic_model.json'")

if __name__ == "__main__":
    # Ensure local src path for imports
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    data_file = "data/processed/synthetic_multimodal_patients.csv"
    if not os.path.exists(data_file):
        print("Data file not found. Please run data_generation.py first.")
    else:
        train_phenotypic_model(data_file)
