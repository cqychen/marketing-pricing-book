"""第 8 章配套样例：Cumulative Gain / Qini / 校准 / Bootstrap CI / 七道 Gate。

运行：python3.12 examples/11_uplift_evaluation_gates.py
依赖：numpy
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(2026)
N = 5000


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def inc_curve(score, T, Y):
    order = np.argsort(-score)
    ts, ys = T[order], Y[order]
    n_t, n_c = ts.sum(), (1 - ts).sum()
    cum = np.cumsum(ys * ts) - np.cumsum(ys * (1 - ts)) * (n_c / max(n_t, 1))
    return np.concatenate([[0.0], cum])


def auuc(score, T, Y):
    c = inc_curve(score, T, Y)
    total = c[-1]
    rand = np.linspace(0, total, len(c))
    num = np.trapezoid(c - rand) if hasattr(np, "trapezoid") else np.trapz(c - rand)
    den = np.trapezoid(rand) if hasattr(np, "trapezoid") else np.trapz(rand)
    return float(num / den)


def decile_gains(score, T, Y):
    order = np.argsort(-score)
    ts, ys = T[order], Y[order]
    out = []
    for b in range(10):
        s, e = b * len(ts) // 10, (b + 1) * len(ts) // 10
        t, c = ts[s:e], (1 - ts[s:e])
        out.append(float(ys[s:e][t == 1].mean() - ys[s:e][c == 1].mean())
                   if t.sum() > 0 and c.sum() > 0 else 0.0)
    return np.array(out)


def calibration_mae(score, T, Y, bins=10):
    order = np.argsort(-score)
    s, ts, ys = score[order], T[order], Y[order]
    errs = []
    for b in range(bins):
        i, j = b * len(s) // bins, (b + 1) * len(s) // bins
        t, c = ts[i:j] == 1, ts[i:j] == 0
        if t.sum() < 10 or c.sum() < 10:
            continue
        obs = ys[i:j][t].mean() - ys[i:j][c].mean()
        errs.append(abs(s[i:j].mean() - obs))
    return float(np.mean(errs))


def policy_value(score, T, Y, tau, mode="topk", k=0.2, threshold=0.15, conv_value=10.0, treat_cost=0.2):
    """策略每人的期望净价值 = conv_value × 随机化估计的增量转化 − treat_cost × 触达人数。"""
    if mode == "topk":
        n = int(len(score) * k)
        chosen = np.argsort(-score)[:n]
    else:
        chosen = np.where(score >= threshold)[0]
    n_t, n_c = T.sum(), (1 - T).sum()
    inc = Y[chosen][T[chosen] == 1].sum() - Y[chosen][T[chosen] == 0].sum() * (n_c / max(n_t, 1))
    return float(conv_value * inc - treat_cost * len(chosen)), chosen


def bootstrap_ci(score, T, Y, tau, mode="topk", k=0.2, threshold=0.15, n_boot=200):
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, len(score), len(score))
        v, _ = policy_value(score[idx], T[idx], Y[idx], tau[idx], mode, k, threshold)
        vals.append(v)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main() -> None:
    X = RNG.normal(0, 1, size=(N, 3))
    p0 = sigmoid(-0.6 + 0.7 * X[:, 0])
    tau = np.where((X[:, 0] > 0) & (X[:, 1] > 0), 0.35, np.where(X[:, 2] < -0.5, -0.05, 0.05))
    T = RNG.binomial(1, 0.5, N)
    Y = RNG.binomial(1, np.clip(p0 + T * tau, 0.01, 0.99))

    base_rank = tau + RNG.normal(0, 0.015, N)
    score_response = p0
    score_A = 2.5 * base_rank         # 排序好但严重错校准
    score_B = 0.90 * base_rank + 0.005  # 排序同样好且校准可信

    print("=== 六层评估（关键层） ===")
    for name, s in [("Response", score_response), ("ModelA(过估)", score_A), ("ModelB(校准)", score_B)]:
        print(f"{name:>14} | AUUC={auuc(s, T, Y):.3f} | CAL_MAE={calibration_mae(s, T, Y):.4f} | "
              f"Top20净价值={policy_value(s, T, Y, tau, 'topk')[0]:.1f} | "
              f"Threshold净价值={policy_value(s, T, Y, tau, 'threshold')[0]:.1f}")
    print("ModelB 十分位真实增益:", np.round(decile_gains(score_B, T, Y), 3))
    assert auuc(score_A, T, Y) > auuc(score_response, T, Y)
    assert abs(auuc(score_A, T, Y) - auuc(score_B, T, Y)) < 0.05, "A/B 排序应接近"
    assert calibration_mae(score_A, T, Y) > calibration_mae(score_B, T, Y) * 2

    lo, hi = bootstrap_ci(score_B, T, Y, tau, "topk")
    print(f"[OK] Bootstrap 95% CI（Top20 策略净价值）=[{lo:.1f}, {hi:.1f}]")
    assert lo > 0

    # 七道 Gate：A 因校准失败被拦截；B 通过离线 6 道，Gate7 待线上 AB
    resp_v = policy_value(score_response, T, Y, tau, "topk")[0]
    for name, s in [("ModelA", score_A), ("ModelB", score_B)]:
        g1 = True
        g2 = auuc(s, T, Y) >= auuc(score_response, T, Y) - 0.01
        g3 = calibration_mae(s, T, Y) < 0.05
        g4 = policy_value(s, T, Y, tau, "topk")[0] > resp_v
        g5 = bootstrap_ci(s, T, Y, tau, "topk")[0] > 0
        _, chosen = policy_value(s, T, Y, tau, "topk")
        # 按选中人群自身 x0 中位数分两个 Slice，避免样本为空
        cut = np.median(X[chosen, 0])
        slices = [
            float(np.mean(Y[chosen][(T[chosen] == 1) & (X[chosen, 0] > cut)]))
            - float(np.mean(Y[chosen][(T[chosen] == 0) & (X[chosen, 0] > cut)])),
            float(np.mean(Y[chosen][(T[chosen] == 1) & (X[chosen, 0] <= cut)]))
            - float(np.mean(Y[chosen][(T[chosen] == 0) & (X[chosen, 0] <= cut)])),
        ]
        g6 = min(slices) > -0.05
        g7 = "待线上AB"
        print(f"[Gate] {name}: " + " ".join(
            f"G{i}={'PASS' if v is True else v if isinstance(v, str) else 'FAIL'}"
            for i, v in enumerate([g1, g2, g3, g4, g5, g6, g7], 1)))
        if name == "ModelA":
            assert not g3, "ModelA 应因校准失败被拦截"
        else:
            assert all([g1, g2, g3, g4, g5, g6]), "ModelB 应通过离线 6 道 Gate"
    print("[OK] 第 8 章评估与七道 Gate 样例全部通过")


if __name__ == "__main__":
    main()
