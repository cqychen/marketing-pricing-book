"""第 9–10 章配套样例：λ 对偶、0-1 稀疏匹配、竖条挑档、ILP 上界与在线 PID Pacing。

运行：python3.12 examples/13_optimization_pacing.py
依赖：numpy, scipy（scipy.optimize.milp 求 ILP 上界）
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

RNG = np.random.default_rng(2026)

# ---------- 第 9 章：单询价价格系数的 λ 对偶 ----------
BASE_PRICE = 30.0
UNIT_COST = 12.0
PRICE_RATIOS = np.array([0.85, 0.95, 1.0, 1.05, 1.15, 1.30])
N_REQUESTS = 400


def conversion_prob(r: float, x: float) -> float:
    """带异质价格敏感度的完单概率（合成）。"""
    p = 0.45 - 0.55 * (r - 1.0) + 0.12 * x
    return float(np.clip(p, 0.02, 0.95))


def scan_lambda_dual():
    """扫描 λ：score_i(r)=E[GMV]+λ·E[Profit]，找满足毛利基线且 GMV 最大者。"""
    x = RNG.normal(0, 1, N_REQUESTS)
    baseline_profit = 0.5 * N_REQUESTS * (BASE_PRICE - UNIT_COST) * conversion_prob(1.0, 0.0)
    rows = []
    for lam in np.linspace(0.0, 6.0, 61):
        gmv, profit = 0.0, 0.0
        chosen = []
        for xi in x:
            scores = []
            for r in PRICE_RATIOS:
                p = BASE_PRICE * r
                q = conversion_prob(r, xi)
                scores.append(p * q + lam * (p - UNIT_COST) * q)
            r_best = PRICE_RATIOS[int(np.argmax(scores))]
            p = BASE_PRICE * r_best
            q = conversion_prob(r_best, xi)
            gmv += p * q
            profit += (p - UNIT_COST) * q
            chosen.append(r_best)
        rows.append((lam, gmv, profit, float(np.mean(chosen))))
    feasible = [r for r in rows if r[2] >= baseline_profit]
    best = max(feasible, key=lambda r: r[1]) if feasible else min(rows, key=lambda r: -r[2])
    print(f"[OK] λ 对偶扫描：毛利基线={baseline_profit:.1f}；最优 λ={best[0]:.2f}, "
          f"GMV={best[1]:.1f}, Profit={best[2]:.1f}, 平均系数={best[3]:.3f}")
    assert rows[-1][3] >= rows[0][3], "λ 增大应使价格系数趋于保守/上升"
    return rows, best


# ---------- 第 10 章：用户×券档 0-1 稀疏匹配 ----------
N_USERS = 600
COUPONS = np.array([0.0, 3.0, 8.0, 15.0])
BUDGET = 900.0


def build_coupon_matrices():
    sens = RNG.beta(2, 5, N_USERS)  # 价格敏感度
    base_order = 0.12 + 0.55 * sens
    # 增量 GMV 矩阵：剂量-反应（边际递减）×敏感度
    gain = np.outer(base_order, np.array([0.0, 5.0, 9.5, 12.0]))
    # 期望核销成本 = 面额 × 核销概率（不是面额本身）
    redeem = np.clip(0.10 + 0.55 * sens[:, None] * np.array([0, 0.55, 0.85, 1.05])[None, :], 0, 0.95)
    cost = COUPONS[None, :] * redeem
    return gain, cost


def solve_vertical(gain, cost, budget=BUDGET):
    """竖条挑档：每人先按 ROI 选最优面额，再按 ROI 降序分配预算。"""
    roi = np.divide(gain, np.maximum(cost, 1e-9))
    roi[:, 0] = -1.0  # 0 档不参与排序
    best_j = np.argmax(roi, axis=1)
    order = np.argsort(-roi[np.arange(len(best_j)), best_j])
    spent, chosen = 0.0, np.zeros(len(best_j), dtype=int)
    for i in order:
        j = best_j[i]
        if gain[i, j] <= 0 or spent + cost[i, j] > budget:
            continue
        chosen[i] = j
        spent += cost[i, j]
    return chosen, spent, float(gain[np.arange(len(chosen)), chosen].sum())


def solve_ilp(gain, cost, budget=BUDGET):
    """小规模精确 0-1 ILP 上界/精确解：scipy.optimize.milp。"""
    n, k = gain.shape
    c = -gain.reshape(-1)
    integrality = np.ones(n * k)
    # 预算约束 + 每人至多一档
    A = np.zeros((1 + n, n * k))
    A[0, :] = cost.reshape(-1)
    for i in range(n):
        A[1 + i, i * k:(i + 1) * k] = 1.0
    lb = np.concatenate([[-np.inf], np.ones(n)])
    ub = np.concatenate([[budget], np.ones(n)])
    res = milp(c=c, integrality=integrality, bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, lb, ub))
    assert res.success, res.message
    chosen = np.argmax(res.x.reshape(n, k), axis=1)
    return chosen, float(cost.reshape(-1) @ res.x), float(-res.fun)


def solve_lagrangian(gain, cost, lam):
    """固定 λ 后逐用户独立 argmax：ΔGMV − λ·E_cost。"""
    return np.argmax(gain - lam * cost, axis=1)


def online_pid_pacing(n_steps=12, budget=BUDGET, redeem_multiplier=1.10, traffic_pulse=True):
    """在线 λ(t)：时间基准轨道 + PID 低通 + 1.02×硬熔断。"""
    spent, lam, kp, ki, kd = 0.0, 0.5, 0.25, 0.04, 0.05
    prev_gap = 0.0
    integral = 0.0
    trace = []
    for t in range(1, n_steps + 1):
        target = budget * t / n_steps
        gap = (spent - target) / budget  # 正=花太快
        integral += gap
        derivative = gap - prev_gap
        lam = float(np.clip(lam + kp * gap + ki * integral + kd * derivative, 0.05, 3.0))
        prev_gap = gap
        pulse = 1.6 if (traffic_pulse and t in (3, 4)) else 1.0
        desired = min(budget / n_steps, max(0.0, budget - spent)) * pulse
        spent = min(spent + desired * redeem_multiplier, budget * 1.02)
        trace.append((t, lam, spent, target))
    return {"spent": spent, "budget": budget, "deviation": spent / budget - 1.0, "trace": trace}


def main() -> None:
    rows, best = scan_lambda_dual()
    gain, cost = build_coupon_matrices()

    # 紧预算：竖条挑档近似最优；宽预算：固定 ROI 冠军会欠花，ILP 显著更优
    tight_budget, loose_budget = 350.0, 900.0
    ch_v, sp_v, ga_v = solve_vertical(gain, cost, tight_budget)
    ch_i, sp_i, ga_i = solve_ilp(gain, cost, tight_budget)
    print(f"[OK] 紧预算竖条挑档：花费={sp_v:.1f}/{tight_budget:.1f}, ΔGMV={ga_v:.1f}, 发券人数={int((ch_v>0).sum())}")
    print(f"[OK] 紧预算 ILP 精确上界：花费={sp_i:.1f}/{tight_budget:.1f}, ΔGMV={ga_i:.1f}, 发券人数={int((ch_i>0).sum())}")
    ratio = ga_v / ga_i
    print(f"     紧预算贪心/ILP 比={ratio:.3f}（ROI 排序近优）")
    assert ga_i >= ga_v - 1e-5 and ratio > 0.90

    ch_v2, sp_v2, ga_v2 = solve_vertical(gain, cost, loose_budget)
    ch_i2, sp_i2, ga_i2 = solve_ilp(gain, cost, loose_budget)
    print(f"[OK] 宽预算竖条挑档：花费={sp_v2:.1f}/{loose_budget:.1f}, ΔGMV={ga_v2:.1f}")
    print(f"[OK] 宽预算 ILP 精确上界：花费={sp_i2:.1f}/{loose_budget:.1f}, ΔGMV={ga_i2:.1f}")
    print(f"     宽预算贪心/ILP 比={ga_v2 / ga_i2:.3f}（ROI 固定冠军欠花，需 λ/ILP 提档）")
    assert ga_i2 > ga_v2 + 50

    dual_rows = []
    for lam in np.linspace(0.05, 0.95, 7):
        ch = solve_lagrangian(gain, cost, lam)
        dual_rows.append((lam, float((cost[np.arange(N_USERS), ch]).sum()),
                          float(gain[np.arange(N_USERS), ch].sum())))
    print("[OK] 拉格朗日 λ 扫描（用户×券档，逐用户独立 argmax）：")
    for lam, sp, ga in dual_rows:
        print(f"     λ={lam:.2f}  成本={sp:.1f}  ΔGMV={ga:.1f}")
    assert dual_rows[0][1] > dual_rows[-1][1], "λ 增大应降低总花费"

    pacing = online_pid_pacing(budget=tight_budget)
    print(f"[OK] 在线 PID Pacing：花费={pacing['spent']:.1f}/{pacing['budget']:.1f}, "
          f"偏差={pacing['deviation']:+.2%}, λ轨迹={[round(x[1],2) for x in pacing['trace']]}")
    assert abs(pacing["deviation"]) <= 0.03
    print("[OK] 第 9–10 章运筹与 Pacing 样例全部通过")


if __name__ == "__main__":
    main()
