"""第 14 章配套样例：Contextual Bandit（LinUCB）用于券档/价格档在线决策。

运行：python3.12 examples/02_contextual_bandit.py
依赖：numpy
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(7)
N_ROUNDS = 2000
D = 5
ARMS = [0.0, 3.0, 8.0, 15.0]  # 券面额，0 表示不发券
TRUE_BETA = np.array([0.30, 0.20, -0.10, 0.15, -0.05])
# 剂量-反应：不同用户对不同面额的敏感度异质，边际递减
ARM_GAIN = np.array([0.0, 1.0, 1.35, 1.55])
ARM_COST_RATE = np.array([0.0, 0.12, 0.20, 0.28])
LAMBDA = 0.8  # 预算影子价格：目标 = ΔGMV - λ·期望核销成本


def context(t: int) -> np.ndarray:
    x = RNG.normal(0, 1, size=D)
    x[0] = 1.0  # 截距
    return x


def arm_features(x: np.ndarray, arm_idx: int) -> np.ndarray:
    """上下文 × 臂特征交叉：允许每个臂学习独立的响应斜率。"""
    face = ARMS[arm_idx]
    return np.concatenate([x, x * face / 10.0])


def true_reward(x: np.ndarray, arm_idx: int) -> float:
    sensitivity = 1.0 / (1.0 + np.exp(-(np.dot(x, TRUE_BETA) + 0.2)))
    # 不同用户对不同面额偏好不同：用 arm 特异交互制造真实异质性
    arm_pref = 1.0 + 0.35 * (arm_idx - 1.5) * x[1] - 0.15 * (arm_idx - 1.5) ** 2
    arm_pref = max(0.2, arm_pref)
    delta_gmv = 14.0 * ARM_GAIN[arm_idx] * sensitivity * arm_pref
    expected_cost = ARM_COST_RATE[arm_idx] * ARM_GAIN[arm_idx] * (0.4 + 0.6 * sensitivity)
    return delta_gmv - LAMBDA * expected_cost + RNG.normal(0, 0.4)


class LinUCB:
    """带臂特征交互的 LinUCB（Disjoint LinUCB）。"""

    def __init__(self, n_arms: int, dim: int, alpha: float = 0.5):
        self.A = [np.eye(dim) for _ in range(n_arms)]
        self.b = [np.zeros(dim) for _ in range(n_arms)]
        self.alpha = alpha

    def select(self, x: np.ndarray) -> int:
        scores = []
        for a in range(len(self.A)):
            xa = arm_features(x, a)
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            ucb = theta @ xa + self.alpha * np.sqrt(max(xa @ A_inv @ xa, 0.0))
            scores.append(ucb)
        return int(np.argmax(scores))

    def update(self, x: np.ndarray, a: int, reward: float) -> None:
        xa = arm_features(x, a)
        self.A[a] += np.outer(xa, xa)
        self.b[a] += reward * xa


def main() -> None:
    bandit = LinUCB(len(ARMS), D * 2, alpha=1.0)
    rng_arm = np.arange(len(ARMS))
    cum_bandit, cum_random, cum_best_fixed = 0.0, 0.0, 0.0
    oracle_total = 0.0
    regrets = []

    for t in range(N_ROUNDS):
        x = context(t)
        rewards = np.array([true_reward(x, a) for a in range(len(ARMS))])
        oracle = float(np.max(rewards))
        oracle_total += oracle

        a = bandit.select(x)
        r = rewards[a]
        bandit.update(x, a, r)
        cum_bandit += r
        regrets.append(oracle - r)

        cum_random += rewards[RNG.choice(rng_arm)]
        cum_best_fixed += rewards[2]  # 固定发 8 元券

    avg_regret = float(np.mean(regrets))
    print(f"[OK] LinUCB 累计净收益 = {cum_bandit:.1f}")
    print(f"     随机探索 = {cum_random:.1f} | 固定 8 元券 = {cum_best_fixed:.1f} | 事后最优上界 = {oracle_total:.1f}")
    print(f"     平均 regret = {avg_regret:.3f}（相对上界 {avg_regret / (oracle_total / N_ROUNDS):.1%}）")
    assert cum_bandit > cum_random, "LinUCB 应显著优于随机"
    assert cum_bandit > cum_best_fixed, "LinUCB 应显著优于固定券档"
    assert avg_regret < 0.5, "平均 regret 应收敛到较小水平"


if __name__ == "__main__":
    main()
