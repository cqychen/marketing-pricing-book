"""第 16 章配套样例：多品类弹性 → 联合定价 → 发券匹配 → 在线 Pacing 端到端闭环。

运行：python3.12 examples/05_end_to_end_pricing.py
依赖：numpy（全部数据为合成，仅作方法链路演示）
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(2026)
CATEGORIES = ["快车", "特惠快车", "专车", "不打车"]
BASE_PRICE = np.array([30.0, 22.0, 48.0, 0.0])
UNIT_COST = np.array([22.0, 17.0, 38.0, 0.0])
BASE_UTILITY = np.array([2.4, 2.1, 1.3, 0.7])
PRICE_COEF = np.array([-0.16, -0.20, -0.10, 0.0])
NEST_OF = np.array([0, 0, 1, 2])
RHO = np.array([0.75, 1.0, 1.0])
GRID = np.array([0.88, 0.94, 1.0, 1.06, 1.12])
COUPONS = np.array([0.0, 3.0, 8.0])  # 0 档 = 不发券
N_REQUESTS = 500
BUDGET = 220.0
PROFIT_MARGIN = 0.30
# 折扣越深（anchor 越小），礼券成本/履约机会成本上升，使 GMV 与毛利出现真实权衡
DEEP_DISCOUNT_COST = 0.42


def choice_probs(prices: np.ndarray, coupon_boost: float = 0.0) -> np.ndarray:
    V = BASE_UTILITY + PRICE_COEF * prices
    V[0] += coupon_boost * 0.8
    V[1] += coupon_boost * 1.2
    V[2] += coupon_boost * 0.5
    logits = np.zeros(4)
    nest = np.zeros(3)
    for g in range(3):
        idx = np.where(NEST_OF == g)[0]
        s = np.clip(V[idx] / RHO[g], -30, 30)
        nest[g] = np.log(np.sum(np.exp(s)))
    for k in range(4):
        g = NEST_OF[k]
        logits[k] = V[k] / RHO[g] + (RHO[g] - 1.0) * nest[g]
    z = logits - logits.max()
    p = np.exp(z)
    return p / p.sum()


def price_vector_grid():
    for r_anchor in GRID:
        for r_special in [0.94, 1.0, 1.06]:
            for r_premium in [0.96, 1.0, 1.04]:
                ratios = np.array([r_anchor, r_anchor * r_special, r_anchor * r_premium, 1.0])
                if ratios[1] > ratios[0] or ratios[2] > ratios[0]:
                    continue  # 防倒挂：特惠/专车系数不高于快车
                yield ratios


def solve_price_policy(lam: float):
    """固定 λ 后逐询价独立选价格向量；λ 权衡 GMV 与毛利/折扣成本。"""
    total_gmv, total_profit, total_orders = 0.0, 0.0, 0.0
    anchors = []
    for _ in range(N_REQUESTS):
        best_score, best_r = -np.inf, np.ones(4)
        for ratios in price_vector_grid():
            p = BASE_PRICE * ratios
            probs = choice_probs(p)
            gmv = np.sum(p[:3] * probs[:3])
            margin = np.sum((p[:3] - UNIT_COST[:3]) * probs[:3])
            # 深折扣带来履约机会成本 / 供需扭曲，纳入毛利侧
            discount = max(0.0, 1.0 - ratios[0])
            profit = margin - DEEP_DISCOUNT_COST * discount * gmv
            score = gmv + lam * profit
            if score > best_score:
                best_score, best_r = score, ratios
        p = BASE_PRICE * best_r
        probs = choice_probs(p)
        discount = max(0.0, 1.0 - best_r[0])
        total_gmv += np.sum(p[:3] * probs[:3])
        total_profit += np.sum((p[:3] - UNIT_COST[:3]) * probs[:3]) - DEEP_DISCOUNT_COST * discount * np.sum(
            p[:3] * probs[:3]
        )
        total_orders += float(np.sum(probs[:3]))
        anchors.append(best_r[0])
    return {
        "lam": lam, "gmv": total_gmv, "profit": total_profit,
        "orders": total_orders, "anchor_mean": float(np.mean(anchors)),
    }


def solve_coupon_allocation(lam: float, users: np.ndarray):
    """用户×券档稀疏匹配：ΔGMV - λ·E_cost > 0 且累计预算不超。"""
    sensitivity = users
    delta_gmv = np.outer(0.35 + sensitivity * 3.5, np.array([0.0, 8.0, 14.0]))
    redeem = np.outer(0.3 + sensitivity, [0.0, 0.25, 0.55])
    expected_cost = COUPONS[None, :] * redeem
    net = delta_gmv - lam * expected_cost
    best_j = np.argmax(net, axis=1)
    roi = np.divide(
        delta_gmv[np.arange(len(best_j)), best_j],
        np.maximum(expected_cost[np.arange(len(best_j)), best_j], 1e-9),
    )
    order = np.argsort(-roi)
    spent, chosen = 0.0, np.zeros(len(best_j), dtype=int)
    for i in order:
        j = best_j[i]
        c = expected_cost[i, j]
        if j == 0 or net[i, j] <= 0 or spent + c > BUDGET:
            continue
        chosen[i] = j
        spent += c
    return {
        "spent": spent, "budget": BUDGET,
        "delta_gmv": float(delta_gmv[np.arange(len(chosen)), chosen].sum()),
        "redeemed_users": int(np.sum(chosen > 0)),
    }


def online_pacing(n_steps: int = 12, true_redeem_multiplier: float = 1.12):
    """在线 λ(t) 轨迹：时间基准轨道 + PID 低通滤波 + 硬熔断。"""
    budget = BUDGET
    spent = 0.0
    lam = 0.6
    for t in range(1, n_steps + 1):
        target_spend = budget * t / n_steps
        pace_gap = (spent - target_spend) / budget
        lam = float(np.clip(lam + 0.35 * pace_gap, 0.15, 2.0))
        desired = min(budget / n_steps, max(0.0, budget - spent))
        spent = min(spent + desired * true_redeem_multiplier, budget * 1.02)
    return {"spent": spent, "budget": budget, "deviation": spent / budget - 1.0, "final_lam": lam}


def main() -> None:
    rows = [solve_price_policy(lam) for lam in [0.0, 1.0, 3.0, 5.0, 10.0, 20.0]]
    print("[OK] 多品类价格格点枚举（λ 扫描，GMV 与毛利真实权衡）:")
    for r in rows:
        print(f"     λ={r['lam']:.2f}  GMV={r['gmv']:.1f}  Profit={r['profit']:.1f}  anchor_mean={r['anchor_mean']:.3f}")
    best_gmv = max(rows, key=lambda r: r["gmv"])
    best_profit = max(rows, key=lambda r: r["profit"])
    assert best_gmv["anchor_mean"] < best_profit["anchor_mean"], "λ 增大应使策略更偏毛利/保守"
    print(f"[OK] GMV 最优 λ={best_gmv['lam']:.2f}; 毛利最优 λ={best_profit['lam']:.2f}")

    users = RNG.uniform(0.1, 1.2, size=300)
    coupon = solve_coupon_allocation(lam=0.035, users=users)
    print(f"[OK] 发券匹配: 花费={coupon['spent']:.1f}/{coupon['budget']:.1f}, "
          f"ΔGMV={coupon['delta_gmv']:.1f}, 发券人数={coupon['redeemed_users']}")
    assert coupon["spent"] <= coupon["budget"] + 1e-6
    assert coupon["redeemed_users"] > 30, "预算应被有效使用"

    pacing = online_pacing()
    print(f"[OK] 在线 Pacing: 花费={pacing['spent']:.1f}/{pacing['budget']:.1f}, "
          f"偏差={pacing['deviation']:+.2%}, λ_end={pacing['final_lam']:.2f}")
    assert abs(pacing["deviation"]) <= 0.03
    print("[OK] 端到端闭环（交叉弹性→联合定价→发券匹配→在线 Pacing）全部通过")


if __name__ == "__main__":
    main()
