# 第 7 章 增量建模：Uplift、CATE 与模型选型

> **本章目标**：把第 6 章的 CATE 概念变成可训练、可选型、可落地的 Uplift 模型族；逐一解释 S/T/X/R、Uplift Tree/Forest、TARNet/CFRNet/DragonNet、DML 的原理、假设、优缺点与使用场景，并给出全部可运行的对比代码。

## 7.1 Response 四象限：为什么响应模型不是 Uplift 模型

传统响应模型估计 $$p(x)=P(Y=1\mid X=x, T=1)$$ 或含 T 特征的 $$P(Y=1\mid X,T)$$，回答「谁会买」。Uplift 模型估计：

$$
\tau(x)=E[Y(1)-Y(0)\mid X=x]
$$

回答「**谁因为干预才买**」。二者的差别用 Response 四象限（图 7-1）最直观：

![图 7-1 Response 四象限](../figures/ch6_8/fig7_1_response_four_quadrants.png)

| 类型 | Y(0) | Y(1) | Uplift | 发券策略 |
|---|---:|---:|---:|---|
| Sure Thing | 1 | 1 | 0 | 不发，白送利润 |
| **Persuadable** | 0 | 1 | +1 | **重点发券/补贴** |
| Lost Cause | 0 | 0 | 0 | 不发，省预算 |
| Do-Not-Disturb | 1 | 0 | −1 | 严禁触达，可能引起反感/套利 |

**面向 ABTest 建模**：个体 ITE 没有真值，训练标签不是 τ_i，而是随机化实验中的处理/对照结果。只需保证「预估模型无偏 + 约束函数回归无偏」，配合 CUPED/DiD/PSM/IPTW/中介分析处理 AA 差异与子人群有效；评估看 Qini/AUUC 与分桶校准，而非 AUC。

## 7.2 Uplift 模型族总览

图 7-2 给出 8 模型家族。它们**不是同一层的二选一关系**：Meta-Learner 是「用任意 ML 底座拼出 τ」的框架；Tree/Deep 是直接面向异质效应的模型结构；DML 是「nuisance 正交化 + cross-fitting」的估计框架，可与任何底座组合。

![图 7-2 Uplift 模型族与选型路径](../figures/ch6_8/fig7_2_uplift_model_families.png)

| 模型 | 所属层 | 关键思想 | 最强场景 | 主要风险 |
|---|---|---|---|---|
| S-Learner | Meta | 单模型把 T 当特征，预测 T=1 与 T=0 之差 | 弱处理信号、T/C 均衡、快速基线 | T 信号被高维 X 淹没，τ≈0 |
| T-Learner | Meta | 分别训练 μ1(x)、μ0(x)，相减 | T/C 均衡、响应函数差异大 | 样本劈半、误差叠加 |
| X-Learner | Meta | 跨组造伪标签 D1/D0 并加权融合 | **Treatment 极不平衡（5%:95%）** | 实现更复杂，需调权重 |
| R-Learner | Meta | Robinson 正交损失直接优化 τ | 观测数据、要稳健与 CI | 需 cross-fitting + 倾向截断 |
| Uplift Tree / Forest | 树模型 | 分裂最大化 τ 异质性，约束 T/C 平衡 | 规则清晰、强交互、可解释 | 单树方差大，需 Honest/剪枝 |
| CTS | 树模型 | 节点内直接最大化处理/对照结果差 | 多 Treatment、非线性异质 | 样本不足时过拟合 |
| TARNet | 深度 | 共享表示 + 双头 μ0/μ1 | 高维非线性、百万级样本 | 纯 RCT 下表征加成有限 |
| CFRNet | 深度 | 加 IPM/MMD/Wasserstein 表征平衡 | 观测数据改善可观测平衡 | 不能消除未观测混杂 |
| DragonNet | 深度 | 倾向头 + 双结果头 + targeted reg | 双稳健、需置信区间 | 需 ablation 验证每个 head |
| DML | 框架 | ML nuisance + cross-fitting + 正交得分 | 要统计推断/签字场景 | 依赖识别假设与 overlap |

## 7.3 Meta-Learner 逐一详解

令 $$\mu_{0}(x)=E[Y(0)\mid X=x]$$、$$\mu_{1}(x)=E[Y(1)\mid X=x]$$、$$e(x)=P(T=1\mid X=x)$$。

### 7.3.1 S-Learner：单模型

训练一个模型 $$\mu (x,t)\approx E[Y\mid X=x,T=t]$$，输出 $$\hat{\tau}(x)=\mu (x,1)-\mu (x,0)$$。

- **优点**：只训一个模型，T 与 X 共享信息，样本效率高；在 T 信号强、特征维度低时表现很好（本书代码样例中 S-Learner 归一化 AUUC 0.902）。
- **缺点**：在树模型里，若 T 对分裂增益的贡献小于 X，T 可能被忽略，导致 $$\hat{\tau}\approx 0$$；这正是模型选型中的关键问题：「S vs T 不是谁更准，而是 T 信号会不会被高维 X 淹没」。
- **适用**：快速基线、RCT、T 效应较强、特征维度不高。

### 7.3.2 T-Learner：双模型

分别用 $$T=1$$ 与 $$T=0$$ 样本训练 $$\hat{\mu}_{1}(x)$$、$$\hat{\mu}_{0}(x)$$，输出 $$\hat{\tau}(x)=\hat{\mu}_{1}(x)-\hat{\mu}_{0}(x)$$。

- **优点**：T 不会被 X 淹没；两组响应函数形状差异大时更灵活。
- **缺点**：样本劈半，估计方差叠加；在 Treatment 极不平衡时少数 treatments 样本训练不足。
- **适用**：T/C 近似均衡、两组响应机制差异明显。

### 7.3.3 X-Learner：跨组借信息

1. 训练 $$\hat{\mu}_{0}, \hat{\mu}_{1}$$；
2. 对处理组造伪标签 $$D_i^1=Y_i-\hat{\mu}_{0}(X_i)$$，对对照组造 $$D_i^0=\hat{\mu}_{1}(X_i)-Y_i$$；
3. 分别训练 $$\hat{\tau}_{1}(x)=E[D^1\mid X=x]$$、$$\hat{\tau}_{0}(x)=E[D^0\mid X=x]$$；
4. 加权融合：$$\hat{\tau}(x)=e(x)\hat{\tau}_{0}(x)+(1-e(x))\hat{\tau}_{1}(x)$$（可加倾向分权重优化）。

- **优点**：在 5%:95% 极端不平衡时，把多数对照组的反事实信息借给少数处理组，实操中常优于 T-Learner；伪标签可解释、易 debug。
- **缺点**：两阶段误差传播，需交叉拟合防止用同一数据造标签与训练。
- **适用**：补贴/风控等 Treatment 比例很低的场景。

### 7.3.4 R-Learner：正交损失

基于 Robinson 变换，最小化：

$$
\hat\tau=\arg\min_\tau\ \sum_i\Big[(Y_i-\hat m(X_i))-\tau(X_i)(T_i-\hat e(X_i))\Big]^2
$$

工程上可通过 pseudo outcome $$(Y-\hat{m})/(T-\hat{e})$$ 以 $$(T-\hat{e})^2$$ 为样本权重拟合 τ，或直接用正交损失训练。

- **优点**：直接优化残差信号，对 nuisance 误设更稳健，天然与 DML 衔接，便于推断与 CI。
- **缺点**：$$\hat{e}$$ 接近 0/1 时权重/分母不稳定，必须倾向截断 + cross-fitting。
- **适用**：观测数据、需要统计严谨性、要签字上线的策略。

## 7.4 Tree-Based Uplift：分裂准则与 Honest 估计

普通决策树分裂目标是「把 Y 分纯」，Uplift Tree 分裂目标是「把处理效应 τ(x) 分得尽可能不均」。对节点按特征 $$j$$、阈值 $$s$$ 切成左/右子节点，记 $$\tau _L=\bar{Y}_t^L-\bar{Y}_c^L$$、$$\tau _R=\bar{Y}_t^R-\bar{Y}_c^R$$，常见分裂准则包括：

- **欧氏距离平方**：$$score = (n_L n_R / n^2)(\tau _L-\tau _R)^2$$；
- **KL 散度 / 卡方散度**：比较子节点处理/对照结果分布差异；
- **CTS**：直接最大化节点内 $$E[Y\mid T=1]-E[Y\mid T=0]$$ 的异质性，支持多 Treatment；
- **Honest 估计**：一部分样本建树、另一部分样本估计叶节点 τ，避免「同一数据既选分裂又估值」造成 uplift 虚高；
- **平衡约束**：限制叶节点 $$n_t/n_c$$ 比例，防止把某一侧样本全部分到单子节点。

![图 7-3 Uplift Tree 的异质性分裂](../figures/ch6_8/fig7_3_uplift_tree_split.png)

本书 `examples/10_uplift_models.py` 实现了一个教学版 `UpliftTree` 与 `UpliftForest`（欧氏平方增益 + 处理/对照平衡惩罚 + bagging）。**适用场景**：需要向运营解释「为什么给这群人发券」、存在明显规则交互（如「高活跃且价格敏感」）；**不适用**：极高维稀疏特征或需要精细连续剂量曲线。

## 7.5 深度 CATE：TARNet → CFRNet → DragonNet

- **TARNet**：共享表示层 $$\phi (x)$$ + 双输出头 $$\mu_{0}(\phi (x)), \mu_{1}(\phi (x))$$，损失 $$L=L_0+L_1$$，本质是神经版 T-Learner 但共享底座降低过拟合；
- **CFRNet**：在 TARNet 上增加 **IPM/MMD/Wasserstein 表征平衡惩罚**，让处理组与对照组在表示空间分布接近，减少观测混杂影响；注意**平衡只能改善可观测混杂，不能消除未观测混杂**；
- **DragonNet**：加入倾向头 $$g(x)=P(T=1\mid x)$$ 与 targeted regularization，使结果头对倾向模型误设双稳健；工程上需做 ablation 验证每个 head 的真实贡献；
- **连续剂量/多维处理**：DRNet、VCNet、GCF（Generalized Causal Forest）、CAPE 可估计 $$\tau (x,a)$$ 或多品类处理向量，是第 11 章多品类交叉弹性的副轨模型。

**何时用深度模型**：工业选型顺序非常明确——阶段 1 用 S/T + causalml 建可解释基线；阶段 2 观测数据要签字用 R-Learner 或 DML；阶段 3 百万级样本、高维非线性才考虑深度 CATE；**纯 RCT 下深度表征加成打折，轻量元学习往往更实用**。

## 7.6 代码样例与实测对比

`examples/10_uplift_models.py` 在 8000 条合成 RCT 数据上同时对比 Response 基线、S/T/X/R、UpliftTree、UpliftForest 与 Oracle 上界，输出归一化 AUUC 与 Top20% 真实增量：

```
模型 | 归一化AUUC | Top20%真实增量
    Response(错误基线) | 0.628 | 141.3
         S-Learner | 0.902 | 182.1
         T-Learner | 0.905 | 173.4
         X-Learner | 0.900 | 180.0
         R-Learner | 0.862 | 172.3
        UpliftTree | 0.904 | 182.1
      UpliftForest | 1.000 | 182.4
      Oracle(真τ上界) | 1.000 | 182.4
[OK] 第 7 章 Uplift 模型族对比全部通过
```

核心 X-Learner 片段：

```python
def fit_x(X, T, Y, X_eval=None):
    m1 = reg().fit(X[T == 1], Y[T == 1])
    m0 = reg().fit(X[T == 0], Y[T == 0])
    mu1, mu0 = m1.predict(X), m0.predict(X)
    d1 = Y[T == 1] - mu0[T == 1]   # 处理组伪增量标签
    d0 = mu1[T == 0] - Y[T == 0]   # 对照组伪增量标签
    tau1, tau0 = reg().fit(X[T == 1], d1), reg().fit(X[T == 0], d0)
    p = T.mean()
    return (1 - p) * tau1.predict(X_eval) + p * tau0.predict(X_eval)
```

**读结果**：Response 基线 Top20% 真实增量仅 141.3，Uplift 模型普遍达到 172–182.4，接近 Oracle 上界；归一化 AUUC 在有限样本下可能出现某模型略超真 τ 排序（因真 τ 排序未必最大化**观测样本**经验增益），故脚本对 AUUC 截断到 $$[0,1]$$，并以 Top-K 真实策略价值作最终业务判据。

## 7.7 选型先看 DGP，再看模型

Uplift 模型选型的核心结论是：**没有永远最好的 Uplift Model，选型首先是 DGP（数据生成过程）问题**。

1. 业务目标：Top-K 预算分配（排序优先）还是阈值发券（阈值附近校准优先）？
2. 数据机制：RCT 还是观测数据？是否存在未观测混杂？
3. Treatment 比例：50:50 还是 5%:95%？
4. 样本量与特征维度：十万级用轻量元学习；百万级高维非线性再考虑深度。
5. 是否需要置信区间/统计签字：用 R-Learner / DML。
6. 是否连续剂量或多 Treatment：DRNet / VCNet / GCF / CAPE / CTS。

**工业组织方式**：维护候选模型集 + 统一评估框架 + 多条件 Gate（第 8 章），而不是「提前选定一个冠军模型」。

## 7.8 典型使用场景

| 业务场景 | Treatment 形态 | 推荐模型 | 输出如何进入决策 |
|---|---|---|---|
| 用户券档发放 | 多档离散 + 0 档 | X/R-Learner + Dose-Response | 增量矩阵喂给第 10 章 0-1 规划 |
| 司机多单任务 | 任务奖励 / 无奖励 | T/X + Uplift Forest | 结合 Two-Model Uplift + 背包 |
| 流失召回 | 触达 / 不触达 | S/T + CTS（含 Do-Not-Disturb） | 先过滤负增益，再排召回人群 |
| 会员权益设计 | 会员 / 非会员 | X-Learner + 长期 LTV 校正 | 预估续费与增量消费 |
| 多品类动态定价 | 价格向量 | Nested Logit 主轨 + DRNet/GCF 副轨 | 交叉弹性矩阵进入第 11 章联合优化 |

## 7.9 反馈循环与 Failure Checklist

线上 Uplift 是**动态循环系统**：——今天的补贴改变明天的用户行为与特征，静默地让离线模型失效。工程上必须建立 Estimator（效应多大）｜Policy（业务决策）｜Optimizer（资源约束）三模块分离，并监控 PSI、策略漂移与反馈回路。

工业落地 Failure Checklist：
- **Poor Overlap / Extreme Propensity**：CLIP、TRIM、限制目标人群；
- **Unobserved Confounding**：正交性也修不了识别问题，必须靠实验或工具变量；
- **Nuisance Overfitting**：Cross-Fitting；
- **Dataset Shift**：定期重训与验证；
- **Weak Treatment Signal**：查实验 Power、Treatment 定义、Outcome Window。

## 7.10 与后续章节的接口

| 本章产出 | 后续展开 |
|---|---|
| τ̂(x) 排序与分桶校准 | 第 8 章六层评估与七道 Gate |
| 用户×券档增量矩阵 | 第 9 章拉格朗日、第 10 章稀疏匹配与 Pacing |
| 连续剂量/多维 CATE | 第 11 章多品类交叉弹性 |
| 动态反馈回路 | 第 14 章 Bandit/RL 在线纠偏 |

## 7.11 本章小结

1. Uplift 估计 $$\tau (x)=E[Y(1)-Y(0)\mid x]$$，Response 估计「谁会买」，二者目标不同。
2. S/T/X/R 是 Meta-Learner 框架；X 治 Treatment 不平衡，R 治正交稳健；Tree 重可解释与交互；Deep 重高维非线性；DML 是估计框架而非单一模型。
3. 选型先看 DGP 与业务 Policy，再看模型；纯 RCT 下轻量元学习常优于深度模型。
4. 工业落地必须用候选集 + 统一评估 + 多条件 Gate，且正视动态反馈循环。

## 7.12 习题与参考答案

**习题 7-1**：某活动 Treatment 比例为 5%:95%，在 S/T/X/R 中应优先考虑哪个？为什么？

> **参考答案**：优先 X-Learner（及 R/DML）。X-Learner 通过处理组/对照组互造伪标签跨组借信息，在少数 Treatment 样本下仍能利用多数对照组信息；S 易淹没 T 信号，T 样本劈半后处理组方差极大。

**习题 7-2**：TARNet、CFRNet、DragonNet 的递进关系是什么？CFRNet 能消除未观测混杂吗？

> **参考答案**：TARNet 共享表示+双头；CFRNet 加 IPM/MMD 表征平衡惩罚；DragonNet 加倾向头与 targeted regularization 提升双稳健性。CFRNet 只能改善可观测协变量平衡，不能消除未观测混杂。

**习题 7-3**：为什么纯 RCT 下深度 CATE 的表征平衡加成往往不明显？

> **参考答案**：RCT 已随机化切断 X→T，处理/对照组表征天然平衡；此时复杂平衡正则的边际收益很小，反而增加方差与工程成本，轻量元学习更实用。

---

