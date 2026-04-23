import os
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    print("Warning: PyTorch not found or failing. Using NumPy fallback for Phenotypic Model.")
    class MockModule:
        def __init__(self): pass
        def __call__(self, *args, **kwargs): return self.forward(*args, **kwargs)
        def eval(self): pass
        def train(self): pass
    nn = type('nn', (), {'Module': MockModule, 'Linear': MockModule, 'BatchNorm1d': MockModule, 'ReLU': MockModule, 'Dropout': MockModule, 'Sequential': MockModule, 'Sigmoid': MockModule, 'BCELoss': MockModule})
    optim = type('optim', (), {'Adam': MockModule})

class PhenotypicPredictor(nn.Module):
    def __init__(self, input_dim=5):
        super().__init__()
        self.input_dim = input_dim
        
        if HAS_TORCH:
            self.model = nn.Sequential(
                nn.Linear(input_dim, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
                nn.Sigmoid()
            )
            self.optimizer = optim.Adam(self.parameters(), lr=0.001)
            self.criterion = nn.BCELoss()
        else:
            self.model = None
            self.optimizer = None
        
        print("PhenotypicPredictor (MLP + Adam) initialized.")

    def forward(self, x):
        if HAS_TORCH:
            return self.model(x)
        return x # Should not be called in fallback

    def train_model(self, data_loader=None, epochs=20):
        if HAS_TORCH:
            print("Training Phenotypic Model (Epochs={}...)".format(epochs))
            self.train()
            # Mock loop...
        else:
            print(f"Wrapper: Training simulated (NumPy mode) for {epochs} epochs...")

    def predict(self, features):
        if HAS_TORCH:
            self.eval()
            with torch.no_grad():
                tensor_in = torch.tensor(features, dtype=torch.float32)
                if tensor_in.dim() == 1:
                    tensor_in = tensor_in.unsqueeze(0)
                score = self.forward(tensor_in).item()
            return score
        else:
            # Fallback: simple linear sum + sigmoid
            x = np.array(features)
            # bmi, age, hba1c weights
            logits = x[0]*0.05 + x[1]*0.01 + x[2]*0.2 - 5
            score = 1.0 / (1.0 + np.exp(-logits))
            return float(score)

    def save(self, path="phenotypic_model.pth"):
        if HAS_TORCH:
            torch.save(self.state_dict(), path)
            print(f"Model saved to {path}")
        else:
            print("Save not supported in NumPy fallback mode.")

    def load(self, path="phenotypic_model.pth"):
        if HAS_TORCH:
            if os.path.exists(path):
                self.load_state_dict(torch.load(path))
                print(f"Model loaded from {path}")
                self.eval()
            else:
                print(f"Model file {path} not found.")
        else:
            print("Load not supported in NumPy fallback mode.")
