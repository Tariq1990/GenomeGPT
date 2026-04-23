import sys
import os
import pandas as pd
import sys
import os
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    print("Warning: PyTorch not usable (DLL error or missing). Training will be skipped/simulated.")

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
    # Simple dataset for non-PyTorch case
    class DiabetesGenomicsDataset:
        def __init__(self, csv_file):
            self.data = pd.read_csv(csv_file)
            
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            seq = self.data.iloc[idx]['sequence']
            label = self.data.iloc[idx]['label']
            return seq, label

def main():
    print("=== Training Genomic Model ===")
    
    # Paths
    base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(base_path, 'data', 'diabetes_genomics_sequences.csv')
    model_save_path = os.path.join(base_path, 'src', 'model', 'genomic_model.pth')
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return

    # Dataset & Loader
    dataset = DiabetesGenomicsDataset(data_path)
    
    if HAS_TORCH:
        from torch.utils.data import DataLoader
        dataloader = DataLoader(dataset, batch_size=10, shuffle=True)
    else:
        # Simple list-based loader for Sklearn
        class SimpleLoader:
            def __init__(self, dataset, batch_size=10):
                self.dataset = dataset
                self.batch_size = batch_size
            def __iter__(self):
                for i in range(0, len(self.dataset), self.batch_size):
                    batch_seqs = []
                    batch_labels = []
                    for j in range(i, min(i + self.batch_size, len(self.dataset))):
                        seq, label = self.dataset[j]
                        batch_seqs.append(seq)
                        batch_labels.append(label)
                    yield batch_seqs, batch_labels
            def __len__(self):
                return (len(self.dataset) + self.batch_size - 1) // self.batch_size
        dataloader = SimpleLoader(dataset, batch_size=10)
    
    # Model
    model = GenomicPredictor(d_model=128)
    
    # Train
    model.train_model(dataloader, epochs=5)
    
    # Save
    if HAS_TORCH:
        try:
            if model.state_dict:
                torch.save(model.state_dict(), model_save_path)
                print(f"Model saved to {model_save_path}")
        except Exception as e:
            print(f"Skipping save (fallback or error): {e}")
    else:
        print("Sklearn model trained in memory. Use joblib to save if needed.")

if __name__ == "__main__":
    main()
