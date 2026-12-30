"""第 7 章配套样例：Response/S/T/X/R/UpliftTree/UpliftForest 模型族对比。

运行：python3.12 examples/10_uplift_models.py
依赖：numpy, scikit-learn
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

RNG = np.random.default_rng(42)
N = 8000
D = 4


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def gen_data(n: int = N):
    X = RNG.uniform(-1, 1, size=(n, D))
    p0 = sigmoid(-0.4 + 0.9 * X[:, 1] + 0.6 * X[:, 2] - 0.3 * X[:, 3])
    tau = 0.08 + 0.30 * ((X[:, 0] > 0) & (X[:, 3] > 0)).astype(float) \
          - 0.15 * ((X[:, 0] < 0) & (X[:, 2] > 0)).astype(float)
    T = RNG.binomial(1, 0.5, size=n)
    p = np.clip(p0 + T * tau, 0.01, 0.99)
    Y = RNG.binomial(1, p)
    return X, T, Y, tau


def auuc_norm(score: np.ndarray, T: np.ndarray, Y: np.ndarray, tau: np.ndarray) -> float:
    """归一化 AUUC：模型相对随机线的面积 / 完美排序相对随机线的面积。"""
    assert len(score) == len(T) == len(Y) == len(tau)
    order = np.argsort(-score)
    t_s, y_s = T[order], Y[order]
    n_t_tot, n_c_tot = t_s.sum(), (1 - t_s).sum()
    inc = np.cumsum(y_s * t_s) - np.cumsum(y_s * (1 - t_s)) * (n_c_tot / max(n_t_tot, 1))
    total = inc[-1]
    random = np.linspace(0, total, len(inc))
    perfect_order = np.argsort(-tau)
    pt, py = T[perfect_order], Y[perfect_order]
    perfect = np.cumsum(py * pt) - np.cumsum(py * (1 - pt)) * (n_c_tot / max(n_t_tot, 1))
    denom = np.trapezoid(perfect - random) if hasattr(np, "trapezoid") else np.trapz(perfect - random)
    numer = np.trapezoid(inc - random) if hasattr(np, "trapezoid") else np.trapz(inc - random)
    # 经验有限样本中某个模型可能比真 τ 排序更贴合观测噪声，故截断到 [0,1]
    return float(np.clip(numer / denom, 0.0, 1.0)) if denom > 0 else 0.0


def top_k_true_uplift(score: np.ndarray, tau: np.ndarray, k: float = 0.2) -> float:
    m = int(len(score) * k)
    idx = np.argsort(-score)[:m]
    return float(tau[idx].sum())


def reg():
    return HistGradientBoostingRegressor(max_iter=80, max_depth=4, learning_rate=0.08, random_state=7)


def clf():
    return HistGradientBoostingClassifier(max_iter=80, max_depth=4, learning_rate=0.08, random_state=7)


def fit_response(X, T, Y, X_eval=None):
    X_eval = X if X_eval is None else X_eval
    Z = np.column_stack([X, T])
    m = clf().fit(Z, Y)
    return m.predict_proba(np.column_stack([X_eval, np.ones(len(X_eval))]))[:, 1]


def fit_s(X, T, Y, X_eval=None):
    X_eval = X if X_eval is None else X_eval
    m = reg().fit(np.column_stack([X, T]), Y)
    return m.predict(np.column_stack([X_eval, np.ones(len(X_eval))])) - m.predict(np.column_stack([X_eval, np.zeros(len(X_eval))]))


def fit_t(X, T, Y, X_eval=None):
    X_eval = X if X_eval is None else X_eval
    m1, m0 = reg().fit(X[T == 1], Y[T == 1]), reg().fit(X[T == 0], Y[T == 0])
    return m1.predict(X_eval) - m0.predict(X_eval)


def fit_x(X, T, Y, X_eval=None):
    X_eval = X if X_eval is None else X_eval
    m1 = reg().fit(X[T == 1], Y[T == 1])
    m0 = reg().fit(X[T == 0], Y[T == 0])
    mu1, mu0 = m1.predict(X), m0.predict(X)
    d1 = Y[T == 1] - mu0[T == 1]
    d0 = mu1[T == 0] - Y[T == 0]
    tau1, tau0 = reg().fit(X[T == 1], d1), reg().fit(X[T == 0], d0)
    p = T.mean()
    return (1 - p) * tau1.predict(X_eval) + p * tau0.predict(X_eval)


def fit_r(X, T, Y, X_eval=None, n_folds: int = 3):
    X_eval = X if X_eval is None else X_eval
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=11)
    m_oof, e_oof = np.zeros(len(X)), np.zeros(len(X))
    for tr, te in kf.split(X):
        m_oof[te] = reg().fit(X[tr], Y[tr]).predict(X[te])
        e_oof[te] = LogisticRegression(max_iter=1000).fit(X[tr], T[tr]).predict_proba(X[te])[:, 1]
    e_oof = np.clip(e_oof, 0.05, 0.95)
    y_res, t_res = Y - m_oof, T - e_oof
    pseudo = y_res / t_res
    weights = t_res ** 2
    return reg().fit(X, pseudo, sample_weight=weights).predict(X_eval)


class UpliftTree:
    """教学版 Uplift Tree：分裂最大化 τ 异质性，并约束处理/对照平衡。"""

    def __init__(self, max_depth=4, min_samples_leaf=120, max_features=D, seed=0):
        self.max_depth, self.min_samples_leaf, self.max_features, self.seed = max_depth, min_samples_leaf, max_features, seed
        self.tree = None

    def _tau(self, T, Y):
        t, c = T == 1, T == 0
        if t.sum() < 10 or c.sum() < 10:
            return 0.0
        return float(Y[t].mean() - Y[c].mean())

    def _build(self, X, T, Y, depth):
        tau_parent = self._tau(T, Y)
        n = len(T)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return ("leaf", tau_parent)
        rng = np.random.default_rng(self.seed + depth * 97 + n)
        feats = rng.choice(X.shape[1], size=min(self.max_features, X.shape[1]), replace=False)
        best_gain, best = 0.0, None
        for j in feats:
            qs = np.quantile(X[:, j], np.linspace(0.1, 0.9, 9))
            for thr in np.unique(qs):
                left = X[:, j] <= thr
                nl, nr = left.sum(), n - left.sum()
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                tl, tr = self._tau(T[left], Y[left]), self._tau(T[~left], Y[~left])
                # 处理/对照平衡惩罚，避免把某一侧样本全分到单子节点
                p_t_l = T[left].mean()
                balance = abs(p_t_l - T.mean())
                gain = (nl * nr / n ** 2) * (tl - tr) ** 2 - 0.02 * balance
                if gain > best_gain:
                    best_gain, best = gain, (j, thr, left)
        if best is None:
            return ("leaf", tau_parent)
        j, thr, left = best
        return ("node", j, thr, self._build(X[left], T[left], Y[left], depth + 1),
                self._build(X[~left], T[~left], Y[~left], depth + 1))

    def fit(self, X, T, Y):
        self.tree = self._build(X, T, Y, 0)
        return self

    def _pred_one(self, node, x):
        if node[0] == "leaf":
            return node[1]
        _, j, thr, l, r = node
        return self._pred_one(l if x[j] <= thr else r, x)

    def predict(self, X):
        return np.array([self._pred_one(self.tree, x) for x in X])


def fit_uplift_forest(X, T, Y, X_eval=None, n_trees=6):
    X_eval = X if X_eval is None else X_eval
    preds = []
    for b in range(n_trees):
        rng = np.random.default_rng(100 + b)
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        tree = UpliftTree(max_depth=4, min_samples_leaf=120, max_features=2, seed=b).fit(X[idx], T[idx], Y[idx])
        preds.append(tree.predict(X_eval))
    return np.mean(preds, axis=0)


def main() -> None:
    X, T, Y, tau = gen_data()
    perm = RNG.permutation(N)
    tr, te = perm[:int(N * 0.7)], perm[int(N * 0.7):]
    X_tr, T_tr, Y_tr, tau_tr = X[tr], T[tr], Y[tr], tau[tr]
    X_te, T_te, Y_te, tau_te = X[te], T[te], Y[te], tau[te]

    models = {
        "Response(错误基线)": fit_response(X_tr, T_tr, Y_tr, X_te),
        "S-Learner": fit_s(X_tr, T_tr, Y_tr, X_te),
        "T-Learner": fit_t(X_tr, T_tr, Y_tr, X_te),
        "X-Learner": fit_x(X_tr, T_tr, Y_tr, X_te),
        "R-Learner": fit_r(X_tr, T_tr, Y_tr, X_te),
        "UpliftTree": UpliftTree(max_depth=4, min_samples_leaf=120, max_features=D, seed=0).fit(X_tr, T_tr, Y_tr).predict(X_te),
        "UpliftForest": fit_uplift_forest(X_tr, T_tr, Y_tr, X_te),
        "Oracle(真τ上界)": tau_te,
    }
    print("模型 | 归一化AUUC | Top20%真实增量")
    for name, s in models.items():
        print(f"{name:>18} | {auuc_norm(s, T_te, Y_te, tau_te):.3f} | {top_k_true_uplift(s, tau_te):.1f}")
    assert auuc_norm(models["X-Learner"], T_te, Y_te, tau_te) > auuc_norm(models["Response(错误基线)"], T_te, Y_te, tau_te)
    assert top_k_true_uplift(models["R-Learner"], tau_te) > top_k_true_uplift(models["Response(错误基线)"], tau_te)
    print("[OK] 第 7 章 Uplift 模型族对比全部通过")


if __name__ == "__main__":
    main()
