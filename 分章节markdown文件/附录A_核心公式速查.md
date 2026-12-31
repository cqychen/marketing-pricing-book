# 附录 A：核心公式速查

| 公式 | 含义 |
|---|---|
| `EVE = 参考价 + 正差异化 − 负差异化` | 经济价值（Nagle） |
| `π(p)=(p-c)Q(p)-F` | 利润函数 |
| `ε=(∂Q/Q)/(∂p/p)` | 需求价格弹性 |
| `y=1-e^{-αx_1+βx_2+c}` | 应答率覆盖模型 |
| `u_B=α_B n−P_1, u_S=α_S m−P_2` | 双边效用 |
| `ATE=E[Y(1)-Y(0)]`, `CATE=E[Y(1)-Y(0)\|X=x]` | 因果效应 |
| `ATE_IPW=(1/N)Σ[WY/e(X)−(1−W)Y/(1−e(X))]` | IPTW 估计 |
| `score_i(r)=E[GMV_i(r)]+λE[Profit_i(r)]` | 拉格朗日逐单打分 |
| `ΔGMV=Σ 呼叫量·应答率(需,TSH+ΔTSH)·ASP·C_其他` | 补贴逼近公式 |
| `g(k)=Y_t(k)−Y_c(k)·N_c/N_t` | Qini 曲线（全局人数比例归一化，与正文 8.2 一致） |
| `E_{kl}=∂logP(k)/∂logp_l` | 多品种价格弹性矩阵（自弹性负、替代品交叉弹性正） |
| `a_t=argmax_a θ̂_a^T x_t + α√(x_t^T A_a^{-1}x_t)` | LinUCB 在线决策 |
| `V̂_IPS=(1/N)Σ π(a_t\|x_t)/μ(a_t\|x_t)·r_t` | Bandit/RL 离线策略评估 |

