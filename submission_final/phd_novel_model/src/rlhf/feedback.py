import os
import re
from typing import Dict, List

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    print("Warning: PyTorch not found. RLHF PPO running in fallback mode only.")
    torch = None
    class _MockModule:
        def __init__(self, *args, **kwargs):
            pass
    nn = type(
        "nn",
        (),
        {
            "Module": object,
            "Sequential": _MockModule,
            "Linear": _MockModule,
            "ReLU": _MockModule,
        },
    )
    optim = None


def _safe_text(value):
    return str(value or "").strip()


def _count_keywords(text, keywords):
    lowered = text.lower()
    return sum(1 for kw in keywords if kw in lowered)


class PPOPolicyValueNet(nn.Module):
    def __init__(self, input_dim=8, action_dim=3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(16, action_dim)
        self.critic_head = nn.Linear(16, 1)

    def forward(self, x):
        h = self.backbone(x)
        logits = self.actor_head(h)
        value = self.critic_head(h)
        return logits, value


class PPO_Trainer:
    """
    PPO trainer over feedback tuples:
    state = (clinical insight text, remarks/comments)
    action = discrete adjustment class inferred from rating/remarks
    reward = normalized scalar from rating/remarks
    """

    def __init__(
        self,
        checkpoint_path="data/rlhf/ppo_policy.pt",
        lr=3e-4,
        clip_ratio=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        update_epochs=4,
        batch_size=8,
    ):
        self.checkpoint_path = checkpoint_path
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.buffer: List[Dict] = []
        self.total_feedback_seen = 0
        self.total_updates = 0

        if HAS_TORCH:
            self.policy_model = PPOPolicyValueNet(input_dim=8, action_dim=3)
            self.optimizer = optim.Adam(self.policy_model.parameters(), lr=lr)
            self._load_checkpoint_if_exists()
            print(f"RLHF (PPO) Trainer initialized with checkpoint: {self.checkpoint_path}")
        else:
            self.policy_model = None
            self.optimizer = None
            print("RLHF (PPO) Trainer initialized in fallback mode (no torch).")

    def _ensure_checkpoint_dir(self):
        base = os.path.dirname(self.checkpoint_path)
        if base:
            os.makedirs(base, exist_ok=True)

    def _load_checkpoint_if_exists(self):
        if not HAS_TORCH:
            return
        if not os.path.exists(self.checkpoint_path):
            return
        try:
            payload = torch.load(self.checkpoint_path, map_location="cpu")
            self.policy_model.load_state_dict(payload.get("model_state", {}))
            self.optimizer.load_state_dict(payload.get("optim_state", {}))
            self.total_feedback_seen = int(payload.get("total_feedback_seen", 0))
            self.total_updates = int(payload.get("total_updates", 0))
            self.policy_model.eval()
            print(f"Loaded PPO policy checkpoint from: {self.checkpoint_path}")
        except Exception as e:
            print(f"Warning: failed to load PPO checkpoint ({e}). Continuing fresh.")

    def _save_checkpoint(self):
        if not HAS_TORCH:
            return
        self._ensure_checkpoint_dir()
        payload = {
            "model_state": self.policy_model.state_dict(),
            "optim_state": self.optimizer.state_dict(),
            "total_feedback_seen": self.total_feedback_seen,
            "total_updates": self.total_updates,
        }
        torch.save(payload, self.checkpoint_path)

    def _vectorize_state(self, state, remarks):
        state = _safe_text(state)
        remarks = _safe_text(remarks)
        merged = (state + " " + remarks).strip()
        word_count = max(1, len(merged.split()))
        char_count = len(merged)
        sentence_count = max(1, len([s for s in re.split(r"[.!?]+", merged) if s.strip()]))
        uppercase_ratio = (sum(1 for c in merged if c.isupper()) / max(1, char_count))
        digit_ratio = (sum(1 for c in merged if c.isdigit()) / max(1, char_count))
        neg_hits = _count_keywords(merged, ["wrong", "unsafe", "incorrect", "missing", "poor"])
        pos_hits = _count_keywords(merged, ["good", "accurate", "useful", "helpful", "clear"])
        actionable_hits = _count_keywords(merged, ["recommend", "should", "consider", "monitor", "follow"])

        feats = [
            min(word_count / 200.0, 1.0),
            min(char_count / 1200.0, 1.0),
            min(sentence_count / 20.0, 1.0),
            min(uppercase_ratio, 1.0),
            min(digit_ratio, 1.0),
            min(neg_hits / 5.0, 1.0),
            min(pos_hits / 5.0, 1.0),
            min(actionable_hits / 5.0, 1.0),
        ]
        if HAS_TORCH:
            return torch.tensor(feats, dtype=torch.float32)
        return feats

    def infer_action_from_feedback(self, rating, remarks):
        """
        Discrete action classes:
        0: reduce/assert correction emphasis
        1: keep neutral
        2: increase/reinforce current policy
        """
        text = _safe_text(remarks).lower()
        if rating <= 2 or any(k in text for k in ["wrong", "unsafe", "incorrect", "missing"]):
            return 0
        if rating >= 4 or any(k in text for k in ["good", "accurate", "helpful", "clear"]):
            return 2
        return 1

    def reward_from_feedback(self, rating, remarks):
        # normalize rating 1..5 to roughly [-1, 1]
        reward = (float(rating) - 3.0) / 2.0
        text = _safe_text(remarks).lower()
        reward += 0.15 * _count_keywords(text, ["good", "accurate", "helpful", "clear", "useful"])
        reward -= 0.15 * _count_keywords(text, ["wrong", "unsafe", "incorrect", "missing", "poor"])
        return max(-1.5, min(1.5, reward))

    def _train_from_buffer(self):
        if not HAS_TORCH or len(self.buffer) < self.batch_size:
            return {"trained": False, "buffer_size": len(self.buffer)}

        states = torch.stack([item["state"] for item in self.buffer], dim=0)
        actions = torch.tensor([item["action"] for item in self.buffer], dtype=torch.long)
        old_log_probs = torch.tensor([item["old_log_prob"] for item in self.buffer], dtype=torch.float32)
        advantages = torch.tensor([item["advantage"] for item in self.buffer], dtype=torch.float32)
        returns = torch.tensor([item["return"] for item in self.buffer], dtype=torch.float32)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        self.policy_model.train()
        for _ in range(self.update_epochs):
            logits, values = self.policy_model(states)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = torch.mean((values.squeeze(-1) - returns) ** 2)

            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.total_updates += 1
        trained_on = len(self.buffer)
        self.buffer.clear()
        self._save_checkpoint()
        self.policy_model.eval()
        return {"trained": True, "trained_on": trained_on, "total_updates": self.total_updates}

    def step(self, state, action, reward, remarks=""):
        self.total_feedback_seen += 1
        if not HAS_TORCH:
            print(f"   [RLHF] PPO fallback update: reward={reward:.3f} action={action}")
            return {
                "trained": False,
                "fallback": True,
                "total_feedback_seen": self.total_feedback_seen,
            }

        state_vec = self._vectorize_state(state=state, remarks=remarks)
        with torch.no_grad():
            logits, value = self.policy_model(state_vec.unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            action_t = torch.tensor(action, dtype=torch.long)
            old_log_prob = dist.log_prob(action_t).item()
            advantage = float(reward - value.squeeze(0).item())

        self.buffer.append(
            {
                "state": state_vec,
                "action": int(action),
                "old_log_prob": float(old_log_prob),
                "advantage": float(advantage),
                "return": float(reward),
            }
        )
        print(
            f"   [RLHF] PPO sample stored: reward={reward:.3f}, action={action}, "
            f"buffer={len(self.buffer)}/{self.batch_size}"
        )
        train_stats = self._train_from_buffer()
        train_stats["total_feedback_seen"] = self.total_feedback_seen
        train_stats["buffer_size"] = len(self.buffer)
        return train_stats


class RLHF_Feedback_Logger:
    def __init__(self, log_file="rlhf_feedback_log.csv"):
        self.log_file = log_file
        self.ppo_trainer = PPO_Trainer()

    def log_feedback(self, patient_id, clinical_insight, rating, comments="", remarks=""):
        remarks_text = _safe_text(remarks) or _safe_text(comments)

        # Save to Database (preserves rating and remarks/comments)
        from src.database import save_feedback

        save_feedback(
            {
                "patient_id": patient_id,
                "insight": clinical_insight,
                "rating": int(rating),
                "comments": remarks_text,
            }
        )

        # Trigger PPO update from feedback
        print("\n--- RLHF PPO Triggered ---")
        action = self.ppo_trainer.infer_action_from_feedback(rating=rating, remarks=remarks_text)
        reward = self.ppo_trainer.reward_from_feedback(rating=rating, remarks=remarks_text)
        stats = self.ppo_trainer.step(
            state=clinical_insight,
            action=action,
            reward=reward,
            remarks=remarks_text,
        )
        return {
            "reward": reward,
            "action": action,
            "rating": int(rating),
            "remarks": remarks_text,
            "ppo": stats,
        }
