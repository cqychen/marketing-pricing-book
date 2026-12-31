# 附录 A：核心公式速查

| 公式 | 含义 |
|---|---|
| $$EVE = \text{参考价} + \text{正差异化} - \text{负差异化}$$ | 经济价值（Nagle） |
| $$\pi (p)=(p-c)Q(p)-F$$ | 利润函数 |
| $$\varepsilon =(\partial Q/Q)/(\partial p/p)$$ | 需求价格弹性 |
| $$y=1-e^{-\alpha x_1+\beta x_2+c}$$ | 应答率覆盖模型 |
| $$u_B=\alpha _B n-P_1, u_S=\alpha _S m-P_2$$ | 双边效用 |
| $$ATE=E[Y(1)-Y(0)]$$, $$CATE=E[Y(1)-Y(0)\mid X=x]$$ | 因果效应 |
| $$ATE_{\text{IPW}}=(1/N)\sum [WY/e(X)-(1-W)Y/(1-e(X))]$$ | IPTW 估计 |
| $$score_i(r)=E[GMV_i(r)]+\lambda E[Profit_i(r)]$$ | 拉格朗日逐单打分 |
| $$\Delta GMV=\sum \text{呼叫量}\cdot \text{应答率}(\text{需},TSH+\Delta TSH)\cdot ASP\cdot C_\text{其他}$$ | 补贴逼近公式 |
| $$g(k)=Y_t(k)-Y_c(k)\cdot N_c/N_t$$ | Qini 曲线（全局人数比例归一化，与正文 8.2 一致） |
| $$E_{kl}=\partial logP(k)/\partial logp_l$$ | 多品种价格弹性矩阵（自弹性负、替代品交叉弹性正） |
| $$a_t=argmax_a \hat{\theta}_a^T x_t + \alpha \sqrt (x_t^T A_a^{-1}x_t)$$ | LinUCB 在线决策 |
| $$\hat{V}_{\text{IPS}}=(1/N)\sum \pi (a_t\mid x_t)/\mu (a_t\mid x_t)\cdot r_t$$ | Bandit/RL 离线策略评估 |

