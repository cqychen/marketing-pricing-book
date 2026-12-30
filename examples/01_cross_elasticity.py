"""第 11 章配套样例：多品种交叉弹性（Nested Logit）与联合定价优化。

运行：python3.12 examples/01_cross_elasticity.py
依赖：numpy, scipy
"""

from __future__ import annotations

import itertools
import numpy as np
from scipy.optimize import minimize

RNG = np.random.default_rng(42)
CATEGORIES = ["快车", "特惠快车", "专车", "不打车"]
K = len(CATEGORIES)
# 巢结构：巢 0 = {快车, 特惠快车}（强替代），巢 1 = {专车}，巢 2 = {不打车}
NEST_OF = np.array([0, 0, 1, 2])
RHO = np.array([0.75, 1.0, 1.0])  # 巢内相关；rho=1 退化为 MNL
BASE_UTILITY = np.array([2.2, 1.8, 1.0, 0.0])
BASE_PRICE = np.array([30.0, 22.0, 48.0, 0.0])
PRICE_COEF = np.array([-0.055, -0.075, -0.035, 0.0])  # 特惠更敏感、专车更不敏感
UNIT_COST = np.array([12.0, 10.0, 24.0, 0.0])
N_REQUESTS = 400


def nested_logit_probs(prices: np.ndarray, x: float = 0.0) -> np.ndarray:
    """给定 K 个品类价格向量，返回 Nested Logit 选择概率（含不打车外部选项）。"""
    V = BASE_UTILITY + PRICE_COEF * prices + x
    V = np.clip(V, -30.0, 30.0)
    logits = np.zeros(K)
    nest_logsum = np.zeros(3)
    for g in range(3):
        idx = np.where(NEST_OF == g)[0]
        scaled = V[idx] / RHO[g]
        m = np.max(scaled)
        nest_logsum[g] = np.log(np.sum(np.exp(scaled - m))) + m
    for k in range(K):
        g = NEST_OF[k]
        logits[k] = V[k] / RHO[g] + (RHO[g] - 1.0) * nest_logsum[g]
    m = np.max(logits)
    p = np.exp(logits - m)
    return p / np.sum(p)


def elasticity_matrix(prices: np.ndarray, x: float = 0.0, eps: float = 1e-4) -> np.ndarray:
    """数值计算 E_{kl} = d log P(k) / d log p_l。"""
    p0 = nested_logit_probs(prices, x)
    E = np.zeros((K, K))
    for l in range(K):
        if prices[l] == 0:
            continue
        dp = prices.copy()
        dp[l] += eps
        p1 = nested_logit_probs(dp, x)
        E[:, l] = (np.log(np.maximum(p1, 1e-12)) - np.log(np.maximum(p0, 1e-12))) / (eps / prices[l])
    return E


def check_elasticity(E: np.ndarray) -> None:
    """验收规则：自弹性为负、替代品交叉弹性为正、份额守恒 Σ_k P_k E_{kl}≈0。"""
    assert np.all(np.diag(E)[:3] < 0), "自弹性必须为负"
    assert E[0, 1] > 0 and E[1, 0] > 0, "快车与特惠应互为替代"
    assert E[0, 1] > E[0, 2], "快车↔特惠巢内替代应强于快车↔专车巢间替代"
    p0 = nested_logit_probs(BASE_PRICE)
    weighted_sum = np.sum(p0[:, None] * E, axis=0)
    assert np.max(np.abs(weighted_sum)) < 1e-3, "份额守恒不成立"
    print("[OK] 弹性矩阵验收通过：自弹性<0、巢内替代>巢间替代、份额守恒 Σ_k P_k E_kl≈0")


def objective_single(grid: np.ndarray, status_quo: np.ndarray, lam: float = 0.0) -> tuple[float, np.ndarray]:
    """单品类逐项调价基线：每个品类独立选价格系数，不考虑替代。"""
    ratios = np.ones(K)
    total = 0.0
    for k in range(3):
        best_val, best_r = -np.inf, 1.0
        for r in grid:
            p = status_quo.copy()
            p[k] = status_quo[k] * r
            prob = nested_logit_probs(p)[k]
            gmv = p[k] * prob
            profit = (p[k] - UNIT_COST[k]) * prob
            val = gmv + lam * profit
            if val > best_val:
                best_val, best_r = val, r
        ratios[k] = best_r
        total += best_val
    return total, ratios


def objective_joint(grid: np.ndarray, status_quo: np.ndarray, lam: float = 0.0):
    """联合枚举锚点+相对价差格点，需求系统内生替代。"""
    best_val, best_ratios, best_probs = -np.inf, None, None
    for r_anchor in grid:
        for r_special in [0.95, 1.0, 1.05]:
            for r_premium in [0.97, 1.0, 1.03]:
                ratios = np.array([r_anchor, r_anchor * r_special, r_anchor * r_premium, 1.0])
                if np.any(ratios[1:3] > ratios[0]):  # 防倒挂：特惠/专车不高于快车系数
                    continue
                p = status_quo * ratios
                probs = nested_logit_probs(p)
                gmv = np.sum(p[:3] * probs[:3])
                profit = np.sum((p[:3] - UNIT_COST[:3]) * probs[:3])
                val = gmv + lam * profit
                if val > best_val:
                    best_val, best_ratios, best_probs = val, ratios, probs
    return best_val, best_ratios, best_probs


def fit_nested_logit_by_mle(samples: int = 1200) -> np.ndarray:
    """演示从多臂 RCT 数据中用 MLE 估计价格系数（此处 rho 固定）。"""
    x = RNG.normal(0, 0.2, size=(samples, K))
    p = BASE_PRICE * RNG.uniform(0.85, 1.15, size=(samples, K))
    p[:, 3] = 0.0
    utilities = BASE_UTILITY[None, :] + PRICE_COEF[None, :] * p + x
    # 用 MNL 近似似然演示估计流程（Nested Logit 生产用 xlogit/biogeme）
    u = utilities - utilities.max(axis=1, keepdims=True)
    prob = np.exp(u) / np.exp(u).sum(axis=1, keepdims=True)
    choices = np.array([RNG.choice(K, p=prob[i]) for i in range(samples)])

    def nll(beta: np.ndarray) -> float:
        V = BASE_UTILITY[None, :] + beta[None, :] * p + x
        z = V - V.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -np.mean(logp[np.arange(samples), choices])

    res = minimize(nll, np.array([-0.01, -0.01, -0.01, 0.0]), method="BFGS")
    print(f"[OK] MLE 估计价格系数 = {np.round(res.x, 4)}；真值 = {PRICE_COEF}")
    assert np.all(res.x[:3] < 0), "估计的自价格系数应为负"
    return res.x


def main() -> None:
    p0 = BASE_PRICE.copy()
    E = elasticity_matrix(p0)
    print("基准价格:", p0)
    print("弹性矩阵 E[品类k, 价格l] (行=选择, 列=价格):")
    print(np.round(E, 4))
    check_elasticity(E)

    fit_nested_logit_by_mle()

    grid = np.array([0.90, 0.95, 1.00, 1.05, 1.10])
    _, single_r = objective_single(grid, p0, lam=0.4)
    joint_val, joint_r, joint_p = objective_joint(grid, p0, lam=0.4)
    p_joint = p0 * joint_r
    p_single = p0 * single_r
    single_val = np.sum(p_single[:3] * nested_logit_probs(p_single)[:3]) + 0.4 * np.sum(
        (p_single[:3] - UNIT_COST[:3]) * nested_logit_probs(p_single)[:3]
    )
    print("单品类逐项调价系数:", np.round(single_r, 3), "目标值:", round(single_val, 2))
    print("多品类联合调价系数:", np.round(joint_r, 3), "目标值:", round(joint_val, 2))
    print("联合策略选择概率:", dict(zip(CATEGORIES, np.round(joint_p, 3))))
    assert joint_val >= single_val - 1e-6, "联合优化应不低于单品类逐项调价"
    print("[OK] 联合优化（内生交叉弹性）优于单品类逐项调价")


if __name__ == "__main__":
    main()
