import sys
import os
import pandas as pd
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    class Dataset: pass # Mock for class definition
    class DataLoader: pass # Mock
    print("Warning: PyTorch not found. Using Scikit-Learn evaluation fallback.")

try:
    from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
    HAS_SKLEARN_METRICS = True
except ImportError:
    HAS_SKLEARN_METRICS = False
    print("Warning: Scikit-Learn metrics not found.")

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.model.genomic import GenomicPredictor

if HAS_TORCH:
    class DiabetesGenomicsDataset(Dataset):
        def __init__(self, csv_file):
            self.data = pd.read_csv(csv_file)
            
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            seq = self.data.iloc[idx]['sequence']
            label = self.data.iloc[idx]['label']
            return seq, label
else:
    class DiabetesGenomicsDataset:
        def __init__(self, csv_file):
            self.data = pd.read_csv(csv_file)
        def __len__(self):
            return len(self.data)
        def __getitem__(self, idx):
            seq = self.data.iloc[idx]['sequence']
            label = self.data.iloc[idx]['label']
            return seq, label

def evaluate():
    print("=== Genomic Model Evaluation ===")
    
    # Paths
    base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(base_path, 'data', 'diabetes_genomics_sequences.csv')
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return

    # Model Initialization
    d_model = 128
    model = GenomicPredictor(d_model=d_model)
    
    # Dataset & Loader
    dataset = DiabetesGenomicsDataset(data_path)
    
    all_labels = []
    all_scores = []
    all_preds = []
    
    print(f"Running evaluation on {len(dataset)} samples...")
    
    with torch.no_grad() if HAS_TORCH else open(os.devnull, 'w'):
        if HAS_TORCH:
            model_weights_path = os.path.join(base_path, 'src', 'model', 'genomic_model.pth')
            if os.path.exists(model_weights_path):
                try:
                    model.load_state_dict(torch.load(model_weights_path))
                    print(f"Loaded model weights from {model_weights_path}")
                except Exception as e:
                    print(f"Warning: Could not load weights: {e}")
            model.eval()
            
            dataloader = DataLoader(dataset, batch_size=10, shuffle=False)
            for batch_seqs, batch_labels in dataloader:
                input_tensors = [model._tokenize(seq) for seq in batch_seqs]
                inputs = torch.stack(input_tensors)
                all_labels.extend(batch_labels.float().numpy())
                _, scores = model.forward(inputs)
                scores = scores.squeeze(1).numpy()
                all_scores.extend(scores)
                all_preds.extend((scores > 0.5).astype(int))
        else:
            # Fallback evaluation using the model's own predict method
            for i in range(len(dataset)):
                seq, label = dataset[i]
                _, score, _ = model.predict(seq)
                all_labels.append(label)
                all_scores.append(score)
                all_preds.append(1 if score > 0.5 else 0)

    # Calculate Metrics
    if HAS_SKLEARN_METRICS:
        acc = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        
        try:
            auc = roc_auc_score(all_labels, all_scores)
        except ValueError:
            auc = 0.0
            print("Warning: AUC-ROC is undefined (one class only).")

        print("\n--- Evaluation Results ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"AUC-ROC:   {auc:.4f}")
        print("--------------------------")
    else:
        # Manual calculation if sklearn is missing
        correct = sum(1 for p, l in zip(all_preds, all_labels) if p == l)
        acc = correct / len(all_labels) if all_labels else 0
        print("\n--- Evaluation Results (Limited) ---")
        print(f"Accuracy:  {acc:.4f}")
        print("Note: Install scikit-learn for more metrics.")
        print("------------------------------------")

if __name__ == "__main__":
    evaluate()
