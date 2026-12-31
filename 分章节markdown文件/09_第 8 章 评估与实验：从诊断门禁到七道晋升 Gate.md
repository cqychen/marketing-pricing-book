# 第 8 章 评估与实验：从诊断门禁到七道晋升 Gate

> **本章目标**：把 Uplift 模型的评估从「一个 AUC/Qini 数字」升级为「诊断 → 六层评估 → 校准与不确定性 → 七道晋升 Gate → 线上实验」的工业体系。

## 8.1 建模前诊断 Gate：不过 Gate 不训练模型

实验诊断明确定义为 **MODEL TRAINING 的 GATE，不是附加报表**。顺序与阈值建议如下：

| Gate | 检查内容 | 工业阈值建议 | 失败处理 |
|---|---|---|---|
| Schema Check | 字段、时间戳、分流层、埋点、标签窗口 | 缺失率/时间戳异常=0 | 修数据链路 |
| SRM | 实验/对照样本比例是否偏离预设 | 卡方检验 $$p>0.05$$ | 查分流哈希/埋点丢失 |
| SMD | 协变量标准化均值差 | $$max\lvert SMD\rvert <0.1$$ | 查分流污染或重分层 |
| Propensity + Overlap | 倾向 AUC、共同支撑域 | 观测数据 AUC 不过高、2–98% 支撑充足 | 截断/限制人群/重实验 |
| Leakage | 时间顺序、未来信息、处理后再计算特征 | `available_time ≤ 决策时刻` | 修 PIT 特征 |

**稳健性检验清单**：DID 类需平行趋势、安慰剂、PSM-DID、SDID、DDD、异质性效应；观测类可用 IV、Heckman 二阶段、RDD、GMM、固定效应、稳健标准误、缩尾、替换变量/模型/时间窗口与数据源。

## 8.2 Uplift 评估指标：Cumulative Gain、Qini 与 AUUC

由于 ITE 无个体真值，评估方式是：按 $$\hat{\tau}(x)$$ 降序排列人群，看前 $$k$$ 人中实验组比对照组多出多少转化。

设排序到 $$k$$ 时实验/对照人数为 $$N_t(k), N_c(k)$$，转化数为 $$Y_t(k), Y_c(k)$$，响应率为 $$R_t(k)=Y_t(k)/N_t(k)$$、$$R_c(k)=Y_c(k)/N_c(k)$$。

- **Cumulative Gain**：

$$
f(k)=\big(R_t(k)-R_c(k)\big)\big(N_t(k)+N_c(k)\big)
$$

直观表示「覆盖前 k 人累计多带来多少转化」，T/C 均衡时表现稳定。

- **Qini 曲线**：

$$
g(k)=Y_t(k)-Y_c(k)\frac{N_c}{N_t}
$$

用全局人数比例把对照响应缩放到实验组规模，在 T/C 比例失衡（如 1:9）时更稳健；当分桶内 T/C 比例接近全局时，$$f(k)\approx g(k)\cdot N_t/(N_t+N_c)$$。

- **AUUC 与口径陷阱**：AUUC 是 Qini/Gain 曲线相对随机线的面积，但**同名数值不可跨库比较**：Raw AUUC 随样本量放大；scikit-uplift 式常把随机线归一化到 0；causalml 式把端点归一化后随机线约 0.5。工业汇报应同时给出曲线图、归一化口径与 Bootstrap CI，而不只报一个数字。

![图 8-1 Qini / Cumulative Gain 曲线](../figures/ch6_8/fig8_1_qini_gain_curves.png)

- **Decile 增益图**：把人群按 $$\hat{\tau}$$ 分 10 桶，画每桶 $$(R_t-R_c)$$，顶部高、底部转负，是业务方最容易读懂的图。
- **PEHE**：`sqrt(mean((τ̂_i−τ_i)²))`，仅用于仿真（真实业务没有 τ_i）。
- **八大坑**：必须诚实留出集；随机线由实际 T/C 比例决定；小桶噪声（每桶对照>30）；只管排序不管校准；不能替代线上实验；Overlap 坏了曲线就废；实验/对照不独立时 Qini 会自然膨胀（General Cumulative Gains / 镜像人群修正）；AUUC 跨库口径不可比。

## 8.3 六层评估与「先定 Policy，再定指标」

Uplift 评估可拆成六层，不能混成一个「模型效果」：

| 层级 | 评估对象 | 典型指标 | 用途 |
|---|---|---|---|
| L1 | 结果预测 | AUC / LogLoss |  nuisance 质量参考，不是决策指标 |
| L2 | 效果准确性 | CATE Error / PEHE | 仿真与模型诊断 |
| L3 | 处理排序 | Qini / AUUC / Gain | Top-K 分配核心 |
| L4 | 得分校准 | 分箱 predicted vs observed uplift | 阈值决策核心 |
| L5 | 策略价值 | Top-K / Budgeted Policy 净收益、ROI | 与业务目标对齐 |
| L6 | 线上真实增量 | A/B 增量与单位增量成本 | 最终判决 |

**先定义 Policy，再决定最重要的评估指标**：
- **Ranking Policy**（「每天只能奖 100 万人」）：排序质量最重要，看 Qini/AUUC 与 Top-K 价值；
- **Threshold Policy**（「预计增量 > 5% 才奖」）：阈值附近的校准最重要，L4 决定会不会把负增益用户误发券。

## 8.4 校准与不确定性

排序好不代表数值可信。若模型把真实增量 0.05 预测成 0.15，Ranking Policy 可能仍有效，但 Threshold Policy 会严重超发。校准评估方法：按 $$\hat{\tau}$$ 分 10–20 桶，桶内计算 `observed = mean(Y|T=1)−mean(Y|T=0)` 与 `predicted = mean(τ̂)`，画校准曲线并计算 MAE/ECE。

**不确定性**：必须报 Bootstrap 95% CI。两个模型离线 Qini 接近且 CI 大幅重叠时，**不能宣称谁更好**。离线指标只是候选筛选，线上实验才是最终判决。

## 8.5 七道 Model Promotion Gate

![图 8-2 七道模型晋升 Gate](../figures/ch6_8/fig8_2_promotion_gates.png)

| Gate | 判据 | 失败动作 |
|---|---|---|
| G1 Diagnostics PASS | SRM/SMD/Overlap/Leakage 全部通过 | 修实验/限制人群，不训练 |
| G2 Ranking 不退化 | Qini/AUUC 不低于基线 | 换模型/补特征 |
| G3 Calibration 可信 | 分箱 predicted≈observed | Platt/Isotonic 或重训 |
| G4 Policy Value 高于基线 | Top-K/阈值净收益更高 | 调阈值/策略形式 |
| G5 Bootstrap CI 下界为正 | 95% CI 下界 > 0 | 扩样本或降方差 |
| G6 Slice 无严重负效应 | 高价值/新客等切片无显著负增量 | 加人群围栏/排除 |
| G7 线上 AB 增量显著 | 增量显著且单位增量成本达标 | 灰度回滚/迭代 |

**核心原则**：晋升是多条件 Gate，不是离线榜单 TOP-1；离线最多证明 G1–G6，G7 必须由线上实验裁定。

## 8.6 可运行代码样例与实测结果

`examples/11_uplift_evaluation_gates.py` 构造两个排序几乎相同但校准不同的模型：ModelA 把得分放大 2.5 倍（排序好、校准差），ModelB 校准可信。实测输出：

```
=== 六层评估（关键层） ===
      Response | AUUC=0.308 | CAL_MAE=0.2669 | Top20净价值=432.6 | Threshold净价值=1074.9
    ModelA(过估) | AUUC=0.842 | CAL_MAE=0.1875 | Top20净价值=1444.4 | Threshold净价值=1572.9
    ModelB(校准) | AUUC=0.842 | CAL_MAE=0.0313 | Top20净价值=1444.4 | Threshold净价值=1586.6
ModelB 十分位真实增益: [ 0.329  0.381  0.188 -0.03   0.058  0.097  0.029  0.004 -0.082 -0.032]
[OK] Bootstrap 95% CI（Top20 策略净价值）=[902.9, 1938.9]
[Gate] ModelA: G1=PASS G2=PASS G3=FAIL G4=PASS G5=PASS G6=PASS G7=待线上AB
[Gate] ModelB: G1=PASS G2=PASS G3=PASS G4=PASS G5=PASS G6=PASS G7=待线上AB
[OK] 第 8 章评估与七道 Gate 样例全部通过
```

**读结果**：ModelA 与 ModelB 的 AUUC 与 Top20 净价值完全相同，但 ModelA 因 CAL_MAE=0.1875 在 G3 被拦截；这正说明「排序相同，阈值策略仍可能因校准失败而不可用」。ModelB 十分位增益从 +0.329 递减到 −0.082，顶部与底部清晰分层，符合业务直觉。

## 8.7 实验设计要点

1. **RCT 是黄金标准**：能直接读 ATE/CATE；必须 AA 校验、MDE/样本量估算、预注册指标与观察窗；
2. **样本量与 MDE**：营销指标（GMV/完单）长尾偏态，优先 CUPED（用实验前协变量降方差）、Bootstrap 或 Delta 法，而非盲目套 T 检验；
3. **簇随机化 / Switchback**：双边与 LBS 场景按城市/网格/时间片随机化，缓解 SUTVA 违反与跨边溢出（第 5 章）；
4. **护栏指标**：司机 TSH/收入、应答率、取消率、ETA、投诉率、毛利、留存、价格公平；
5. **跨周期与分层**：覆盖工作日/周末/节假日，分层检视防辛普森悖论；
6. **长期窗口**：补贴会改变未来行为，短期 ROI 与长期 LTV 可能冲突，需长期跟进。

## 8.8 失败案例：只看 AUUC 让 ModelA 上线

**背景**：某团队比较两个券模型，ModelA 与 ModelB 的 AUUC 几乎一致，ModelA 略高 0.002，于是选择 ModelA 用于「预计增量 > 5% 才发券」的阈值策略。

**后果**：ModelA 系统性高估增量约 2 倍，把大量真实增量仅 2–3% 的用户判为 >5%，预算迅速耗尽，实际增量 ROI 为负；线上 AB 未通过。

**诊断**：Ranking Policy 与 Threshold Policy 指标错位；缺少 G3 校准 Gate 与 G5 Bootstrap CI。

**修正**：按 Policy 类型定主指标；阈值策略强制检查阈值附近分箱校准；校准失败的模型先做 isotonic/Platt 或重训；上线前强制过 G1–G6，再小流量 AB 验 G7。

## 8.9 与后续章节的接口

| 本章能力 | 后续展开 |
|---|---|
| 增量矩阵与校准分数 | 第 9 章运筹、第 10 章发券 0-1 规划 |
| 簇/Switchback 与护栏 | 第 5 章双边实验、第 12 章履约联动 |
| 线上 AB 与反馈 | 第 13 章系统架构、第 14 章 Bandit/RL |
| 合规与公平 | 第 13、15 章风控与 LLM 合规审查 |

## 8.10 本章小结

1. 诊断 Gate 是训练前置条件，不过 Gate 不训练模型。
2. Qini/AUUC 评估排序，AUUC 口径不可跨库比较；分桶校准评估数值可信度；Decile 增益图最易沟通。
3. 六层评估必须对应业务 Policy：Ranking Policy 重排序，Threshold Policy 重校准。
4. 七道 Promotion Gate 是多条件门禁；离线只筛候选，线上 AB 才是最终判决。
5. 实验设计需处理 SRM、CUPED、簇/Switchback、护栏与长期窗口。

## 8.11 习题与参考答案

**习题 8-1**：模型 A 的 AUUC 比模型 B 高 0.002，但 CAL_MAE 0.18 vs 0.03。在「Top100 万人」和「预计增量>5% 才发」两种 Policy 下分别选谁？

> **参考答案**：Top100 万 Ranking Policy 可优先 A（但需看 CI 是否重叠）；Threshold Policy 必须选 B 或对 A 做校准，因为 A 会系统性高估阈值附近增量，造成超发。

**习题 8-2**：为什么 T/C 严重失衡时 Qini 比 Cumulative Gain 更稳？

> **参考答案**：Gain 中的局部响应率差 $$R_t(k)-R_c(k)$$ 易受分桶内 T/C 比例漂移影响；Qini 用全局 $$N_c/N_t$$ 缩放对照响应，减少局部比例扰动带来的偏差。

**习题 8-3**：两个模型离线 Qini 的 Bootstrap 95% CI 大幅重叠，能否宣称前者更好并全量上线？

> **参考答案**：不能。CI 重叠意味着排序差异不显著；应扩样本、降方差（CUPED）、简化模型或做小流量线上 AB，待 G5/G7 通过后再晋升。

---

