# 附录 E：术语表（Glossary）

- **ATE / ATT / ATC / CATE / ITE / LATE**：平均/处理组/对照组/条件平均/个体/局部平均处理效应；营销决策主要用 CATE 与策略价值。
- **AUUC / Qini / Cumulative Gain / Decile 增益图**：Uplift 排序评估指标；AUUC 口径不可跨库直接比数值。
- **Bandit / Contextual Bandit / LinUCB / Thompson Sampling**：部分反馈在线学习方法，适合短周期个性化决策。
- **CATE 模型族（S/T/X/R-Learner、Uplift Tree/Forest、CTS、TARNet/CFRNet/DragonNet、DML）**：估计异质处理效应的模型与框架，选型先看 DGP。
- **Cross-Fitting**：DML/R-Learner 中用折外预测拟合 nuisance，避免过拟合偏差。
- **DML / Robinson 正交化**：`ML nuisance + 残差正交化 + cross-fitting`，估计去偏因果效应。
- **EDLP / Hi-Lo**：每日低价 vs 高低价促销节奏；前者稳定预期，后者训练用户等待促销。
- **EVE**：总经济价值 = 参考价 + 正差异化 − 负差异化。
- **Fencing（围栏）**：可验证、自愿选择、低套利的人群/场景区隔机制。
- **G1–G7 晋升 Gate**：从诊断、排序、校准、策略价值、CI、切片到线上 AB 的多条件上线门禁。
- **IIA**：MNL 的无关选项独立性缺陷，导致替代比例被固定；Nested Logit 缓解。
- **Incremental ROI**：`Incremental GMV / Incremental Cost`，区别于含自然转化的毛 ROI。
- **IPW / IPTW / AIPW / DR**：逆概率加权与双稳健估计，用于观测数据去偏。
- **Nested Logit / MNL / GNL**：离散选择需求系统，刻画品类间替代与交叉弹性。
- **OPE / IPS / DR（离线策略评估）**：用日志行为策略评估新 Bandit/RL 策略。
- **Pacing / PID Pacing**：在线按预算节奏和核销偏差动态调节 λ(t)，配硬熔断。
- **PIT 特征库**：Point-In-Time 特征存储，保证 `available_time ≤ 决策时刻`，防穿越。
- **Positivity / Overlap**：$$0<e(X)<1$$，反事实有支撑，是因果识别必要条件。
- **Price Waterfall / Pocket Price / Take-home**：价格瀑布、买家实付价与卖家/供给侧到手价。
- **Qini / AUUC / PEHE / 校准 MAE**：Uplift 评估与校准指标。
- **RAG / Function Calling / Agentic Workflow**：检索增强生成、结构化工具调用与多智能体 SOP。
- **SUTVA**：稳定单元处理值假设（无干扰、处理版本一致），LBS 与双边场景常被违反。
- **TSH / TR / ASP / CR**：司机小时收入、司机到手收入、平均订单金额、应答/成交率。
- **Two-Sided Market / 跨边网络外部性**：价格结构（不只是总价）改变交易量的市场。
- **Uplift / CATE / Response**：增量效应 vs 绝对响应概率，两者不可混淆。
- **竖条挑档 / 0 档**：用户×券档矩阵内先定每人最优面额，再跨人按 ROI 分配；0 档表示不发。

