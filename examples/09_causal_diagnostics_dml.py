"""第 6 章配套样例：因果诊断 Gate、IPTW/DR、DML/Robinson 与辛普森悖论。

运行：python3.12 examples/09_causal_diagnostics_dml.py
依赖：numpy, scipy, scikit-learn, pandas
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

RNG = np.random.default_rng(2026)
N = 6000


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def smd(x, t, w=None):
    """标准化均值差（可选加权）。"""
    if w is None:
        w = np.ones_like(t, dtype=float)
    m1 = np.average(x[t == 1], weights=w[t == 1])
    m0 = np.average(x[t == 0], weights=w[t == 0])
    v1 = np.average((x[t == 1] - m1) ** 2, weights=w[t == 1])
    v0 = np.average((x[t == 0] - m0) ** 2, weights=w[t == 0])
    return (m1 - m0) / np.sqrt(max((v1 + v0) / 2.0, 1e-8))


def diagnostics_report(X: np.ndarray, T: np.ndarray, name: str, is_rct: bool = False):
    n_t = int(T.sum())
    n_c = len(T) - n_t
    exp_t = len(T) * (0.5 if is_rct else n_t / len(T))
    if is_rct:
        chi2 = (n_t - exp_t) ** 2 / exp_t + (n_c - (len(T) - exp_t)) ** 2 / (len(T) - exp_t)
        p_srm = stats.chi2.sf(chi2, df=1)
        print(f"[{name}] SRM: T={n_t}, C={n_c}, chi2={chi2:.2f}, p={p_srm:.3f}")
        assert p_srm > 0.05, "RCT 样本比例失衡（SRM）"
    ps = LogisticRegression(max_iter=1000).fit(X, T).predict_proba(X)[:, 1]
    auc = stats.mannwhitneyu(ps[T == 1], ps[T == 0]).statistic / ((T == 1).sum() * (T == 0).sum())
    max_smd = max(abs(smd(X[:, j], T)) for j in range(X.shape[1]))
    overlap = ((ps >= np.quantile(ps, 0.02)) & (ps <= np.quantile(ps, 0.98))).mean()
    print(f"[{name}] Propensity AUC={auc:.3f}, max|SMD|={max_smd:.3f}, Overlap(2–98%)={overlap:.1%}")
    return ps, auc, max_smd


def dml_ate(X: np.ndarray, T: np.ndarray, Y: np.ndarray, n_folds: int = 4):
    """Robinson/DML 正交化估计 ATE（cross-fitting）。"""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=7)
    t_resid = np.zeros_like(T, dtype=float)
    y_resid = np.zeros_like(Y, dtype=float)
    for tr, te in kf.split(X):
        m = Ridge(alpha=1.0).fit(X[tr], Y[tr])
        e = LogisticRegression(max_iter=1000).fit(X[tr], T[tr])
        y_resid[te] = Y[te] - m.predict(X[te])
        t_resid[te] = T[te] - e.predict_proba(X[te])[:, 1]
    theta = np.mean(t_resid * y_resid) / np.mean(t_resid ** 2)
    return float(theta)


def simpson_example() -> None:
    """构造分层效应均为负、但总体效应为正的辛普森悖论表。"""
    rows = [
        ("轻症", 900, 0.50, 100, 0.55),   # 实验组多数在低风险层
        ("重症", 100, 0.10, 900, 0.15),   # 对照组多数在高风险层
    ]
    t_events = sum(n * p for _, n, p, _, _ in rows)
    t_total = sum(n for _, n, _, _, _ in rows)
    c_events = sum(n * p for _, _, _, n, p in rows)
    c_total = sum(n for _, _, _, n, _ in rows)
    r_t, r_c = t_events / t_total, c_events / c_total
    print(f"[OK] 辛普森悖论：分层内实验均更低，但总体实验={r_t:.1%} > 对照={r_c:.1%}")
    assert r_t > r_c
    assert all(p_t < p_c for _, _, p_t, _, p_c in rows)


def main() -> None:
    simpson_example()

    # 观测数据：X 同时影响 T 与 Y，存在选择偏差
    X = RNG.normal(0, 1, size=(N, 4))
    beta = np.array([1.0, 0.7, -0.5, 0.3])
    tau_x = 1.2 + 0.8 * X[:, 0] - 0.6 * X[:, 1]  # 异质处理效应
    true_ate = float(tau_x.mean())
    y0 = 3.0 + X @ beta + RNG.normal(0, 0.5, N)
    y1 = y0 + tau_x
    e_true = sigmoid(-0.5 + 1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2])
    T = (RNG.random(N) < e_true).astype(int)
    Y = np.where(T == 1, y1, y0)

    ps, auc, max_smd = diagnostics_report(X, T, "Observational")
    naive = Y[T == 1].mean() - Y[T == 0].mean()
    w = np.where(T == 1, 1.0 / np.clip(ps, 0.05, 0.95), 1.0 / np.clip(1 - ps, 0.05, 0.95))
    ipw = np.average(Y[T == 1], weights=w[T == 1]) - np.average(Y[T == 0], weights=w[T == 0])
    # AIPW/DR
    mu1 = Ridge(alpha=1.0).fit(X[T == 1], Y[T == 1])
    mu0 = Ridge(alpha=1.0).fit(X[T == 0], Y[T == 0])
    m1, m0 = mu1.predict(X), mu0.predict(X)
    e = np.clip(ps, 0.05, 0.95)
    aipw = np.mean(m1 - m0 + T * (Y - m1) / e - (1 - T) * (Y - m0) / (1 - e))
    dml = dml_ate(X, T, Y)
    print(f"[OK] 真 ATE={true_ate:.3f} | 朴素差={naive:.3f} | IPW={ipw:.3f} | AIPW={aipw:.3f} | DML={dml:.3f}")
    assert abs(naive - true_ate) > 0.3, "朴素差应有明显选择偏差"
    assert abs(dml - true_ate) < 0.15, "DML 应接近真 ATE"
    assert abs(aipw - true_ate) < 0.15, "AIPW 应接近真 ATE"

    # 均衡 RCT 数据的诊断通过演示
    T_rct = (RNG.random(N) < 0.5).astype(int)
    diagnostics_report(X, T_rct, "RCT", is_rct=True)
    print("[OK] 第 6 章诊断与去偏样例全部通过")


if __name__ == "__main__":
    main()
