import math
import os
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    print("Warning: PyTorch not found or failing. Using NumPy fallback for Fusion Model.")
    class MockModule:
        def __init__(self): pass
        def __call__(self, *args, **kwargs): return self.forward(*args, **kwargs)
        def eval(self): pass
    nn = type('nn', (), {'Module': MockModule, 'Linear': MockModule, 'ReLU': MockModule, 'Dropout': MockModule, 'Sigmoid': MockModule, 'Sequential': MockModule})

class FusionModel(nn.Module):
    def __init__(self, genomic_dim=128, phenotypic_dim=1):
        super().__init__()
        self.input_dim = genomic_dim + phenotypic_dim
        self.use_mlp = False
        self.config = {
            "method": "weighted_sigmoid",
            "weights": {
                "genomic": 0.55,
                "phenotypic": 0.75,
                "interaction": 0.10,
                "bias": -0.20,
            },
            "temperature": 1.0,
            "clip_eps": 1e-4,
            "min_score": 0.02,
            "max_score": 0.98,
        }

        self._load_config()
        
        if HAS_TORCH:
            self.mlp = nn.Sequential(
                nn.Linear(self.input_dim, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
            # Only use the MLP if a trained checkpoint is available.
            if os.path.exists(self._default_checkpoint_path()):
                self.load(self._default_checkpoint_path())
                self.use_mlp = True
        
        print(
            f"FusionModel initialized. Input Dim: {self.input_dim} | "
            f"mode={'MLP' if self.use_mlp else self.config.get('method', 'score-fusion')}"
        )

    def forward(self, x):
        if HAS_TORCH:
            return self.mlp(x)
        return 0.5

    def _default_checkpoint_path(self):
        return "fusion_model.pth"

    def _load_config(self):
        if yaml is None:
            return
        base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cfg_path = os.path.join(base_path, "config", "parameters.yaml")
        if not os.path.exists(cfg_path):
            return
        try:
            with open(cfg_path, "r") as f:
                cfg = yaml.safe_load(f) or {}
            fusion_cfg = cfg.get("fusion", {})
            for key, val in fusion_cfg.items():
                self.config[key] = val
        except Exception as e:
            print(f"Warning: could not load fusion config: {e}")

    def _clip(self, x):
        eps = float(self.config.get("clip_eps", 1e-4))
        return min(1.0 - eps, max(eps, float(x)))

    def _sigmoid(self, x):
        return 1.0 / (1.0 + math.exp(-x))

    def predict_scores(self, genomic_score, phenotypic_score):
        """
        Deterministic fusion using branch scores. This is the default path when no trained MLP exists.
        """
        g = self._clip(genomic_score)
        p = self._clip(phenotypic_score)

        method = self.config.get("method", "weighted_sigmoid")
        weights = self.config.get("weights", {})
        min_score = float(self.config.get("min_score", 0.02))
        max_score = float(self.config.get("max_score", 0.98))
        temp = float(self.config.get("temperature", 1.0)) or 1.0

        if method == "weighted_average":
            w_g = float(weights.get("genomic", 0.5))
            w_p = float(weights.get("phenotypic", 0.5))
            denom = (w_g + w_p) if (w_g + w_p) > 0 else 1.0
            score = (w_g * g + w_p * p) / denom
        else:
            # Weighted sigmoid over logits (more stable near 0/1)
            w_g = float(weights.get("genomic", 0.55))
            w_p = float(weights.get("phenotypic", 0.75))
            w_i = float(weights.get("interaction", 0.10))
            bias = float(weights.get("bias", -0.20))
            lg = math.log(g / (1.0 - g))
            lp = math.log(p / (1.0 - p))
            z = (w_g * lg + w_p * lp + w_i * lg * lp + bias) / temp
            score = self._sigmoid(z)

        return min(max_score, max(min_score, score))

    def predict(self, genomic_embedding, phenotypic_score, genomic_score=None):
        if self.use_mlp and HAS_TORCH:
            self.eval()
            with torch.no_grad():
                if not isinstance(genomic_embedding, torch.Tensor):
                    g_emb = torch.tensor(genomic_embedding, dtype=torch.float32)
                else:
                    g_emb = genomic_embedding.float()
                    
                if not isinstance(phenotypic_score, torch.Tensor):
                    p_score = torch.tensor([phenotypic_score], dtype=torch.float32)
                else:
                    p_score = phenotypic_score.view(-1).float()
                
                if g_emb.dim() == 1:
                    combined = torch.cat((g_emb, p_score), dim=0).unsqueeze(0)
                else:
                    combined = torch.cat((g_emb, p_score), dim=0).unsqueeze(0)

                prediction = self.forward(combined)
                return prediction.item()

        if genomic_score is None:
            # Last resort: infer a pseudo-score from embedding magnitude.
            if isinstance(genomic_embedding, list):
                genomic_score = float(np.mean(np.abs(genomic_embedding)) / 10.0)
            else:
                genomic_score = 0.5
        return self.predict_scores(genomic_score, phenotypic_score)

    def save(self, path=None):
        if not HAS_TORCH:
            print("Save not supported without PyTorch.")
            return
        path = path or self._default_checkpoint_path()
        torch.save(self.state_dict(), path)
        print(f"Fusion model saved to {path}")

    def load(self, path=None):
        if not HAS_TORCH:
            print("Load not supported without PyTorch.")
            return
        path = path or self._default_checkpoint_path()
        if os.path.exists(path):
            self.load_state_dict(torch.load(path))
            self.eval()
            print(f"Fusion model loaded from {path}")
