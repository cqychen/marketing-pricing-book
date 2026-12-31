# 附录 C：配套示例代码与运行方式

所有样例位于同目录 `examples/`，仅依赖 Python 3.9+ 与 `numpy / scipy / matplotlib / scikit-learn`（MLE 用 scipy，配图用 matplotlib，其余仅需 numpy 或标准库；LLM 章节样例可纯本地运行，也支持设置环境变量接入兼容 OpenAI 协议的大模型服务）。脚本编号沿用初版编号，`06` 为预留编号，故 `01–05` 后接 `07–17`，共 16 份。全部脚本在 Python 3.12.7 实测通过；导出 PDF 的 `tools/export_pdf.py` 另需 `markdown` 与 `playwright`（及本机 Chromium）。

```bash
python3.12 examples/01_cross_elasticity.py
python3.12 examples/02_contextual_bandit.py
python3.12 examples/03_rl_pricing.py
python3.12 examples/04_llm_pricing_assistant.py
python3.12 examples/05_end_to_end_pricing.py
python3.12 examples/07_figures_ch1_3.py   # 生成 figures/ch1_3/*.png（9 张）
python3.12 examples/08_figures_and_examples_ch4_5.py  # 生成 figures/ch4_5/*.png（7 张）+ 数值验证
python3.12 examples/09_causal_diagnostics_dml.py      # 诊断 Gate + IPW/AIPW/DML
python3.12 examples/10_uplift_models.py               # Response/S/T/X/R/UpliftTree/Forest 对比
python3.12 examples/11_uplift_evaluation_gates.py     # Qini/AUUC/校准/Bootstrap/七道 Gate
python3.12 examples/12_figures_ch6_8.py               # 生成 figures/ch6_8/*.png（8 张）
python3.12 examples/13_optimization_pacing.py         # λ 对偶、0-1 匹配、竖条挑档、ILP 上界、PID Pacing
python3.12 examples/14_figures_ch9_10.py              # 生成 figures/ch9_10/*.png（6 张）
python3.12 examples/15_multicategory_fulfillment_guardrails.py  # 一口价/抢派/跷跷板/预测-产能/护栏
python3.12 examples/16_figures_ch11_13.py             # 生成 figures/ch11_13/*.png（6 张）
python3.12 examples/17_figures_ch14_16.py             # 生成 figures/ch14_16/*.png（5 张）
```

批量运行命令见附录 C，逐条输出见随书源码目录中的验证报告。打印版 PDF 已随书导出；如需重新生成，执行 `python3.12 tools/export_pdf.py`（A4、中文字体、MathJax 公式、41 张内嵌配图）。

