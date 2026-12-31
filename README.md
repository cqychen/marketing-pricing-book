# 互联网营销定价算法：从定价策略到智能决策

> 融合经典定价理论、双边市场实践与工业级因果—运筹闭环的系统讲义

作者：陈瑜庆 · 联系方式：chen_yu_qin_g@163.com

本仓库同步自本地书稿目录 `一些瞎想/营销算法面试/营销算法整体梳理书籍`，包含全书 Markdown 与 PDF、41 张原创配图、16 份可运行示例代码、PDF 导出工具以及审稿与验证记录。

## 内容概览

全书共 17 章 + 7 个附录，面向互联网营销/定价/增长算法工程师、策略产品经理，以及准备相关岗位面试的候选人。适用业务包括外卖、打车/同城货运、电商、即时零售、会员与订阅、广告与平台补贴，覆盖价格弹性建模、因果推断、供需预测、定价补贴、销量/单量/GMV 时序预测与备货/产能联动等核心能力。

主线结构：

1. **价值与价格结构（Ch1–3）**：定价的本质、价格水平与结构、差异化定价与价格瀑布
2. **弹性、预测与双边市场（Ch4–5、Ch11）**：价格弹性与需求预测、网络外部性与非对称价格、多品种交叉弹性
3. **因果与增量（Ch6–8）**：因果推断基础、Uplift/CATE 模型族、Qini/AUUC 与七道晋升 Gate
4. **运筹与决策（Ch9–11）**：预算与毛利约束优化、补贴券包与 PID Pacing、动态定价与多品类联合优化
5. **系统落地（Ch12–13、Ch16–17）**：供需预测与履约联动、工业系统架构与风控伦理、端到端综合案例、常用营销案例集
6. **在线学习与大模型（Ch14–15）**：强化学习与在线定价/补贴、LLM 在画像/文案/RAG/智能体中的应用边界

附录涵盖核心公式速查（A）、参考书目与资料来源（B）、配套代码运行方式（C）、符号表（D）、术语表（E）、主题索引（F）与出版前版权合规审读清单（G）。

## 目录结构

```text
.
├── 互联网营销定价算法：从定价策略到智能决策.md   # 全书正文（2705 行）
├── 互联网营销定价算法：从定价策略到智能决策.pdf   # 打印版 PDF（A4，含封面与 41 张配图）
├── 审稿意见与优化记录.md                          # 初稿审稿问题与 P0/P1 修订记录
├── 示例代码运行与验证报告.md                      # 16 份脚本逐条运行输出与修复记录
├── figures/                                       # 41 张原创配图，按章节分目录
│   ├── ch1_3/  ch4_5/  ch6_8/
│   └── ch9_10/  ch11_13/  ch14_16/
├── 分章节markdown文件/                            # 26 份按章节拆分、适配语雀导入的 Markdown
│                                                  # 公式统一为 $$ 块级 / $ 行内，图片指向 ../figures/
├── examples/                                      # 16 份可运行示例脚本（01–05、07–17）
└── tools/
    └── export_pdf.py                              # Markdown → PDF 导出脚本
```

### 分章节文件（语雀导入）

`分章节markdown文件/` 按章与附录拆分为 26 份独立文档，按以下顺序导入语雀即可还原全书结构：`00_总序与作者信息.md`、`01_目录.md`、`02`–`18`（第 1–17 章）、`附录A`–`附录G`。

针对语雀（KaTeX）渲染做了如下格式适配：

- 块级公式由 `\[ ... \]` 统一改为 `$$ ... $$`，行内公式由反引号代码改为 `$ ... $`；
- Unicode 数学符号与中文说明转为 LaTeX 命令与 `\text{...}`，例如 `→` → `\to`、`≤` → `\le`、`ε` → `\varepsilon`、中文 → `\text{中文}`；
- 表格中的 `|` 转义为 `\mid`，避免破坏 Markdown 表格；
- 图片路径改为 `../figures/...`；导入语雀时仍需将本地图片上传至语雀图床或替换为可访问的图片链接。

## 环境依赖与运行方式

示例代码仅需 Python 3.9+，依赖 `numpy`、`scipy`、`matplotlib`、`scikit-learn`（部分脚本仅需标准库或 numpy）。全部 16 份脚本已在 Python 3.12.7 环境实测通过，0 报错，内置断言全部通过；详见 `示例代码运行与验证报告.md`。

```bash
# 逐个运行示例（在仓库根目录执行）
for f in examples/*.py; do echo "=== $f ==="; python3 "$f" || exit 1; done

# 单独运行指定章节示例
python3 examples/01_cross_elasticity.py            # 多品种交叉弹性与 Nested Logit
python3 examples/09_causal_diagnostics_dml.py      # 诊断 Gate + IPW/AIPW/DML
python3 examples/11_uplift_evaluation_gates.py     # Qini/AUUC/校准/Bootstrap/七道 Gate
python3 examples/13_optimization_pacing.py         # λ 对偶、ILP、PID Pacing
python3 examples/15_multicategory_fulfillment_guardrails.py  # 多品类与履约护栏

# 重新生成配图（脚本编号对应图表所在章节）
python3 examples/07_figures_ch1_3.py
python3 examples/08_figures_and_examples_ch4_5.py
python3 examples/12_figures_ch6_8.py
python3 examples/14_figures_ch9_10.py
python3 examples/16_figures_ch11_13.py
python3 examples/17_figures_ch14_16.py
```

`examples/04_llm_pricing_assistant.py` 可纯本地运行，也支持设置环境变量接入兼容 OpenAI 协议的大模型服务。

重新导出 PDF（A4、中文字体、MathJax 公式、内嵌 41 张配图）另需 `markdown`、`playwright` 及本机 Chromium：

```bash
python3 tools/export_pdf.py
```

## 数据与使用说明

- 所有数值案例、样例数据与配图均为教学合成示例，不代表任何企业生产数据或实际收益。
- 正文与案例已泛化脱敏，不含具体公司名称或内部业务数据；定价策略强调合规边界（不做用户粒度涨价/杀熟、明码标价、极端天气溢价上限、反垄断协同定价与受保护属性公平性），正式上线仍需人工审批、灰度 AB、审计留痕与一键回滚。
- 本书以经典定价理论、因果推断与运筹优化公开文献为基础，结合互联网营销定价工程实践原创重构；引用来源见附录 B，版权与合规审读清单见附录 G。

## 同步说明

本仓库为书稿目录的 Git 镜像，默认分支 `main`。在本地书稿目录新增或修改内容后，执行：

```bash
git add -A && git commit -m "更新书稿" && git push
```
