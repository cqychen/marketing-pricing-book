"""第 11–13 章出版配图生成脚本。

运行：python3.12 examples/16_figures_ch11_13.py
输出：figures/ch11_13/*.png（7 张 180 dpi 中文配图）
依赖：numpy, matplotlib
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.font_manager as fm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "figures", "ch11_13")
os.makedirs(OUT, exist_ok=True)

AVAILABLE = set(f.name for f in fm.fontManager.ttflist)
FONT = next((f for f in ["Arial Unicode MS", "Hiragino Sans GB", "STHeiti", "Songti SC"] if f in AVAILABLE), "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [FONT, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

BLUE, TEAL, ORANGE, RED, GREEN, GRAY, PURPLE, DARK, LIGHT = (
    "#1F5C99", "#1B9AAA", "#F28E2B", "#D1495B", "#2A9D8F", "#6C757D", "#7B2CBF", "#243447", "#EDF2F7"
)
SAVE_LIST = []


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=180, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    SAVE_LIST.append(name)
    print("saved", os.path.relpath(p, BASE))


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=DARK)


def box(ax, x, y, w, h, text, color=DARK, fontsize=9.5, text_color="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=color, edgecolor="none", alpha=0.95))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, fontsize=fontsize, fontweight="bold")


def arrow(ax, x1, y1, x2, y2, color=GRAY, lw=1.6):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=lw))


def fig11_1() -> None:
    """图11-1 一口价与抢派协同。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    # 左：一口价 vs 频繁调价信任折损
    t = np.arange(1, 31)
    stable = np.full(30, 1200 * 24.0)
    volatile = 1200 * (1.0 - 0.018 * (t - 1)) * (24 + 3 * np.sin(t))
    axes[0].plot(t, stable, color=BLUE, linewidth=2.4, label="一口价（稳定基准价）")
    axes[0].plot(t, volatile, color=ORANGE, linewidth=2.4, label="频繁逐单调价")
    axes[0].set_xlabel("天数")
    axes[0].set_ylabel("日 GMV（示意）")
    axes[0].set_title("一口价的长期信任收益", fontsize=11.2, fontweight="bold", color=DARK)
    axes[0].legend(frameon=False)
    clean(axes[0])
    # 右：抢派协同
    shortage = np.array([0.1, 0.4, 0.8])
    grab = np.array([0.88, 0.72, 0.45])
    dispatch = np.array([0.84, 0.82, 0.80])
    x = np.arange(3)
    axes[1].plot(x, grab, "-o", color=TEAL, linewidth=2.4, label="抢单成交率")
    axes[1].plot(x, dispatch, "-s", color=RED, linewidth=2.4, label="派单成交率")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["充裕", "中等", "紧张"])
    axes[1].set_xlabel("运力紧张度")
    axes[1].set_ylabel("成交率")
    axes[1].set_title("抢派协同：紧张时派单保成交", fontsize=11.2, fontweight="bold", color=DARK)
    axes[1].legend(frameon=False)
    clean(axes[1])
    fig.suptitle("图 11-1  一口价与抢派协同的机制", fontsize=13, fontweight="bold", color=DARK, y=1.02)
    fig.tight_layout()
    save(fig, "fig11_1_one_price_dispatch.png")


def fig11_2() -> None:
    """图11-2 多品类跷跷板与 Nested Logit 巢结构。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.2))
    ax1.axis("off")
    box(ax1, 0.28, 0.72, 0.44, 0.14, "巢 0：{快车, 特惠快车}\nρ₀=0.75（强替代）", BLUE, 9.5)
    box(ax1, 0.06, 0.42, 0.34, 0.14, "快车（锚）", TEAL, 10)
    box(ax1, 0.60, 0.42, 0.34, 0.14, "特惠快车", GREEN, 10)
    arrow(ax1, 0.30, 0.72, 0.23, 0.56, PURPLE)
    arrow(ax1, 0.70, 0.72, 0.77, 0.56, PURPLE)
    ax1.annotate("", xy=(0.58, 0.49), xytext=(0.42, 0.49), arrowprops=dict(arrowstyle="<->", color=RED, lw=2.2))
    ax1.text(0.50, 0.54, "跷跷板", ha="center", fontsize=9.5, color=RED)
    box(ax1, 0.28, 0.12, 0.44, 0.14, "巢 1：{专车} ｜ 巢 2：{不打车}\nρ=1（弱替代/外部选项）", GRAY, 9.2)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.set_title("Nested Logit 巢结构", fontsize=11.5, fontweight="bold", color=DARK)

    labels = ["基准价向量", "单看快车提价至36", "联合价向量(33,23,48)"]
    profits = [10080, 10224, 10592]
    bars = ax2.bar(labels, profits, color=[BLUE, ORANGE, GREEN], width=0.55)
    for b, v in zip(bars, profits):
        ax2.text(b.get_x() + b.get_width() / 2, v + 80, f"{v}", ha="center", fontsize=10, fontweight="bold", color=DARK)
    ax2.set_ylabel("总利润（合成样例）")
    ax2.set_ylim(9500, 11000)
    ax2.set_title("联合优化优于单品类提价", fontsize=11.5, fontweight="bold", color=DARK)
    clean(ax2)
    fig.suptitle("图 11-2  多品类跷跷板：用交叉弹性把替代内生化", fontsize=13, fontweight="bold", color=DARK, y=1.02)
    fig.tight_layout()
    save(fig, "fig11_2_seesaw_nested_logit.png")


def fig12_1() -> None:
    """图12-1 预测→备货/产能→定价反馈闭环。"""
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    ax.axis("off")
    boxes = [
        (0.03, 0.68, 0.22, 0.16, "多提前期分位数预测\nP10/P50/P90\nWAPE/Pinball/Bias", BLUE),
        (0.39, 0.68, 0.22, 0.16, "备货/产能规划\n报童 CR=Cu/(Cu+Co)\n鉴真产能上限 C_cap", GREEN),
        (0.75, 0.68, 0.22, 0.16, "履约机会成本\n空驶/超时/缺货\n调拨成本", ORANGE),
        (0.39, 0.30, 0.22, 0.16, "定价/补贴调节\n削峰/平峰券\n预约/限流/溢价", PURPLE),
        (0.75, 0.30, 0.22, 0.16, "线上反馈\n时效→转化\nPSI/漂移/重训", RED),
    ]
    for x, y, w, h, txt, col in boxes:
        box(ax, x, y, w, h, txt, col, 9.4)
    arrow(ax, 0.25, 0.76, 0.38, 0.76)
    arrow(ax, 0.61, 0.76, 0.74, 0.76)
    arrow(ax, 0.86, 0.68, 0.50, 0.46, RED)
    arrow(ax, 0.61, 0.38, 0.74, 0.38, PURPLE)
    arrow(ax, 0.86, 0.30, 0.86, 0.68, RED)
    ax.text(0.02, 0.04, "关键：处理会改变未来特征；预测分布须嵌入优化目标，而非先给 P50 再拍系数。",
            fontsize=9.4, color=DARK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 12-1  供需预测—产能—定价的预测—决策闭环", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig12_1_forecast_decision_loop.png")


def fig12_2() -> None:
    """图12-2 削峰与扩容减少排队、提升有效转化。"""
    labels = ["无动作", "削峰+扩容"]
    queue = [330, 130]
    revenue = [1273.8, 1321.1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.8))
    ax1.bar(labels, queue, color=[RED, GREEN], width=0.48)
    ax1.set_title("排队积压（件）", fontsize=11.2, fontweight="bold", color=DARK)
    ax1.set_ylabel("积压量")
    for i, v in enumerate(queue):
        ax1.text(i, v + 8, str(v), ha="center", fontweight="bold", color=DARK)
    clean(ax1)
    ax2.bar(labels, revenue, color=[ORANGE, BLUE], width=0.48)
    ax2.set_title("有效转化收入（排队降低转化率）", fontsize=11.2, fontweight="bold", color=DARK)
    ax2.set_ylabel("收入（示意）")
    ax2.set_ylim(1200, 1360)
    for i, v in enumerate(revenue):
        ax2.text(i, v + 3, f"{v:.1f}", ha="center", fontweight="bold", color=DARK)
    clean(ax2)
    fig.suptitle("图 12-2  预测接入产能与需求调节的闭环收益", fontsize=13, fontweight="bold", color=DARK, y=1.02)
    fig.tight_layout()
    save(fig, "fig12_2_peak_shaving.png")


def fig13_1() -> None:
    """图13-1 工业系统五层全景架构。"""
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    ax.axis("off")
    layers = [
        ("监控与风控层", "SRM/PSI/护栏/预算熔断/反套利/降级兜底", RED),
        ("应用服务层", "总预算/券上下限/分流/活动/灰度与 AB", PURPLE),
        ("模型服务层", "LR/GBDT/DL｜因果 Uplift｜运筹 ILP/λ｜RL/Bandit", ORANGE),
        ("数据服务层", "实时特征（价格/天气/供需）+ 离线特征（画像/交易）+ PIT 特征库", GREEN),
        ("业务目标层", "花钱花得值（增量 ROI）+ 花钱花得爽（一键启动/自动化）", BLUE),
    ]
    y = 0.82
    for name, body, col in layers:
        box(ax, 0.03, y, 0.24, 0.13, name, col, 10)
        ax.add_patch(FancyBboxPatch((0.30, y), 0.67, 0.13, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=LIGHT, edgecolor="#CBD5E1"))
        ax.text(0.635, y + 0.065, body, ha="center", va="center", fontsize=9.5, color=DARK)
        y -= 0.165
    ax.text(0.5, 0.01, "三模块分离：Estimator（效应多大）｜Policy（业务决策）｜Optimizer（资源约束）",
            ha="center", fontsize=9.6, fontweight="bold", color=DARK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 13-1  营销定价工业系统五层架构", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig13_1_system_architecture.png")


def fig13_2() -> None:
    """图13-2 上线 SOP 与风控闸门。"""
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    ax.axis("off")
    steps = ["口径与红线", "实验诊断 Gate", "弹性与预测", "CATE/Uplift", "六层评估", "求解与仿真", "AA/灰度/AB", "监控/熔断/重训"]
    w = 0.108
    gap = 0.018
    for i, s in enumerate(steps):
        x = 0.02 + i * (w + gap)
        col = RED if i in (1, 7) else (GREEN if i == 6 else BLUE)
        box(ax, x, 0.52, w, 0.20, s, col, 8.6)
        if i < len(steps) - 1:
            arrow(ax, x + w, 0.62, x + w + gap, 0.62, GRAY, 1.3)
    ax.text(0.5, 0.85, "上线 SOP：诊断 Gate 不是报表，是准入条件；G7 线上实验才是最终判决",
            ha="center", fontsize=11.8, fontweight="bold", color=DARK)
    box(ax, 0.08, 0.16, 0.84, 0.18, "红线：不杀熟｜明码标价｜反垄断协同｜受保护属性公平｜极端天气熔断｜反作弊｜预算硬熔断与降级兜底",
        DARK, 9.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 13-2  上线 SOP 与风控合规红线", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig13_2_sop_guardrails.png")


def main():
    fig11_1()
    fig11_2()
    fig12_1()
    fig12_2()
    fig13_1()
    fig13_2()
    assert len(SAVE_LIST) == 6
    for name in SAVE_LIST:
        assert os.path.getsize(os.path.join(OUT, name)) > 20_000
    print(f"[OK] 第 11–13 章配图生成完成，共 {len(SAVE_LIST)} 张，字体={FONT}")


if __name__ == "__main__":
    main()
