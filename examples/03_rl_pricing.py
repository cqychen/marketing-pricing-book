"""第 14 章配套样例：离散动作 DQN 用于动态定价/补贴的序贯决策。

运行：python3.12 examples/03_rl_pricing.py
依赖：numpy（不依赖 PyTorch，便于出版级读者零配置运行）
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(2026)
N_EPISODES = 900
EPISODE_LEN = 12
ACTIONS = np.array([0.0, 0.04, 0.10, 0.18])  # 补贴率（0 表示不补贴）
GAMMA = 0.90
EPS_START, EPS_END, EPS_DECAY = 0.90, 0.02, 0.995
LR = 0.01
HIDDEN = 32


class SimpleDQN:
    """两层 ReLU MLP + 经验回放 + target network 的离散 DQN（Adam 优化）。"""

    def __init__(self, state_dim: int, n_actions: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / state_dim), (state_dim, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.W2 = rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, n_actions))
        self.b2 = np.zeros(n_actions)
        self.W1_t, self.b1_t = self.W1.copy(), self.b1.copy()
        self.W2_t, self.b2_t = self.W2.copy(), self.b2.copy()
        self.m = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.b2)]
        self.v = [np.zeros_like(p) for p in (self.W1, self.b1, self.W2, self.b2)]
        self.step_no = 0

    def forward(self, s: np.ndarray, target: bool = False) -> np.ndarray:
        W1, b1, W2, b2 = (
            (self.W1_t, self.b1_t, self.W2_t, self.b2_t)
            if target else (self.W1, self.b1, self.W2, self.b2)
        )
        h = np.maximum(0.0, s @ W1 + b1)
        return h @ W2 + b2

    def sync_target(self) -> None:
        self.W1_t, self.b1_t = self.W1.copy(), self.b1.copy()
        self.W2_t, self.b2_t = self.W2.copy(), self.b2.copy()

    def train_step(self, batch: list[tuple[np.ndarray, int, float, np.ndarray, bool]], batch_size: int) -> float:
        S = np.stack([b[0] for b in batch])
        A = np.array([b[1] for b in batch])
        R = np.array([b[2] for b in batch])
        S_next = np.stack([b[3] for b in batch])
        done = np.array([b[4] for b in batch])
        q_next = self.forward(S_next, target=True).max(axis=1)
        target = R + GAMMA * q_next * (~done)
        q_all = self.forward(S)
        q_pred = q_all[np.arange(batch_size), A]
        td = q_pred - target
        dL_dq = np.zeros_like(q_all)
        dL_dq[np.arange(batch_size), A] = td

        h = np.maximum(0.0, S @ self.W1 + self.b1)
        dW2 = h.T @ dL_dq / batch_size
        db2 = dL_dq.mean(axis=0)
        dh = (dL_dq @ self.W2.T) * (h > 0)
        dW1 = S.T @ dh / batch_size
        db1 = dh.mean(axis=0)
        grads = [dW1, db1, dW2, db2]
        params = [self.W1, self.b1, self.W2, self.b2]
        self.step_no += 1
        b1_c, b2_c = 0.9, 0.999
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = b1_c * self.m[i] + (1 - b1_c) * g
            self.v[i] = b2_c * self.v[i] + (1 - b2_c) * g * g
            m_hat = self.m[i] / (1 - b1_c ** self.step_no)
            v_hat = self.v[i] / (1 - b2_c ** self.step_no)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        return float(np.mean(td ** 2))


def step_env(state: np.ndarray, a_idx: int) -> tuple[np.ndarray, float, bool]:
    """状态: [demand_base, fatigue, budget_ratio]；动作改变转化与未来疲劳度。"""
    demand_base, fatigue, budget_ratio = state
    subsidy = ACTIONS[a_idx]
    if budget_ratio <= subsidy:
        subsidy = 0.0
    # 疲劳度越高，补贴边际转化越弱；今天补贴提升明天疲劳度（反馈回路）
    sensitivity = 1.0 / (1.0 + 2.0 * fatigue)
    conversion = 0.20 + 1.8 * subsidy * sensitivity
    reward = 10.0 * conversion - 12.0 * subsidy - 0.3 * (subsidy > 0.14)
    next_fatigue = np.clip(fatigue + 0.18 * subsidy - 0.06, 0.0, 1.0)
    next_demand = np.clip(demand_base + RNG.normal(0, 0.08), 0.5, 1.5)
    next_budget = max(0.0, budget_ratio - subsidy)
    done = next_budget <= 0.01
    return np.array([next_demand, next_fatigue, next_budget], dtype=np.float32), float(reward), done


def heuristic_policy(state: np.ndarray) -> int:
    """朴素基线：预算充足时固定发 18% 补贴，不考虑疲劳度反馈。"""
    _, _, budget = state
    return 3 if budget >= 0.15 else 0


def main() -> None:
    dqn = SimpleDQN(state_dim=3, n_actions=len(ACTIONS), seed=1)
    replay: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []
    epsilon = EPS_START
    rl_returns = []
    heuristic_returns = []

    for ep in range(N_EPISODES):
        state = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        h_state = state.copy()
        rl_ret, h_ret = 0.0, 0.0
        for _ in range(EPISODE_LEN):
            if RNG.random() < epsilon:
                a = int(RNG.integers(len(ACTIONS)))
            else:
                a = int(np.argmax(dqn.forward(state)))
            next_state, reward, done = step_env(state, a)
            replay.append((state, a, reward, next_state, done))
            if len(replay) > 1500:
                replay.pop(0)
            rl_ret += reward
            state = next_state

            ha = heuristic_policy(h_state)
            h_state, hr, _ = step_env(h_state, ha)
            h_ret += hr
            if done:
                break
        if len(replay) >= 64:
            for _ in range(4):
                batch = [replay[i] for i in RNG.choice(len(replay), 64, replace=False)]
                dqn.train_step(batch, 64)
        if ep % 5 == 0:
            dqn.sync_target()
        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        rl_returns.append(rl_ret)
        heuristic_returns.append(h_ret)

    last50_rl = float(np.mean(rl_returns[-50:]))
    last50_h = float(np.mean(heuristic_returns[-50:]))
    print(f"[OK] DQN 后 50 轮平均回报 = {last50_rl:.3f}；启发式基线 = {last50_h:.3f}")
    print(f"     前 50 轮平均回报 = {np.mean(rl_returns[:50]):.3f}")
    assert last50_rl > last50_h, "DQN 收敛后应优于朴素固定补贴基线"
    assert last50_rl > np.mean(rl_returns[:50]), "DQN 应体现学习提升"


if __name__ == "__main__":
    main()
