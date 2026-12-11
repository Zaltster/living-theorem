"""Fair baseline provers for head-to-head comparison against LivingTheorem.

Includes:
  - `NeuralReinforceGuidingMLP`: 2-layer ReLU MLP (18 -> 64 -> 64 -> 6 axiom-direction actions)
    trained with online REINFORCE + running baseline + AdamW from exact +1 / -1 kernel-verified
    proof trajectories (uses the exact same bidirectional search & expansion budget!).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np


class NeuralReinforceGuidingMLP:
    """2-layer ReLU MLP with AdamW trained via REINFORCE on exact +1/-1 proof trajectories."""

    def __init__(
        self,
        input_dim: int,
        action_keys: Sequence[Tuple[str, int]],
        *,
        hidden_dim: int = 64,
        lr: float = 3e-3,
        gamma: float = 0.94,
        seed: int = 0,
    ) -> None:
        self.input_dim = input_dim
        self.action_keys = list(action_keys)
        self.key_to_idx = {k: i for i, k in enumerate(self.action_keys)}
        self.n_actions = len(self.action_keys)
        self.lr = lr
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

        self.W1 = self.rng.normal(0.0, np.sqrt(2.0 / input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim, dtype=np.float64)
        self.W3 = self.rng.normal(0.0, 0.05, (hidden_dim, self.n_actions))
        self.b3 = np.zeros(self.n_actions, dtype=np.float64)
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0
        self.baseline = 0.0

    def memory_bytes(self) -> int:
        return sum(int(p.size) for p in self.params) * 4

    def _forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.maximum(0.0, z2)
        logits = h2 @ self.W3 + self.b3
        return logits, (X, z1, h1, z2, h2)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=-1, keepdims=True)
        ez = np.exp(np.clip(z, -30.0, 30.0))
        return ez / np.maximum(np.sum(ez, axis=-1, keepdims=True), 1e-12)

    def score_action(self, state_vec: np.ndarray, rule_name: str, direction: int) -> float:
        idx = self.key_to_idx.get((rule_name, direction))
        if idx is None:
            return 0.0
        logits, _ = self._forward(state_vec[None, :])
        probs = self._softmax(logits)[0]
        # Centered log-probability preference score on comparable scale to cortical Q
        return float(np.clip(np.log(max(probs[idx], 1e-6)) + np.log(self.n_actions), -2.5, 2.5))

    def reinforce_trajectory(self, trajectory: Sequence[Tuple[np.ndarray, str, int]], reward: float) -> None:
        valid = [(v, self.key_to_idx[(r, d)]) for v, r, d in trajectory if (r, d) in self.key_to_idx]
        if not valid:
            return
        X = np.stack([v for v, _ in valid], axis=0)
        actions = np.asarray([a for _, a in valid], dtype=np.int64)
        T = len(valid)
        returns = np.array([reward * (self.gamma ** (T - 1 - i)) for i in range(T)], dtype=np.float64)
        adv = returns - self.baseline
        self.baseline = 0.9 * self.baseline + 0.1 * float(np.mean(returns))

        logits, (Xf, z1, h1, z2, h2) = self._forward(X)
        probs = self._softmax(logits)
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(T), actions] = 1.0
        dlogits = adv[:, None] * (probs - one_hot) / float(T)

        dW3 = h2.T @ dlogits
        db3 = np.sum(dlogits, axis=0)
        dh2 = dlogits @ self.W3.T
        dz2 = dh2 * (z2 > 0.0)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (z1 > 0.0)
        dW1 = Xf.T @ dz1
        db1 = np.sum(dz1, axis=0)

        self.t += 1
        b1c = 1.0 - 0.9**self.t
        b2c = 1.0 - 0.999**self.t
        for i, (p, g) in enumerate(zip(self.params, [dW1, db1, dW2, db2, dW3, db3])):
            gc = np.clip(g, -5.0, 5.0)
            self.m[i] = 0.9 * self.m[i] + 0.1 * gc
            self.v[i] = 0.999 * self.v[i] + 0.001 * (gc * gc)
            p -= self.lr * (self.m[i] / b1c) / (np.sqrt(self.v[i] / b2c) + 1e-8)
