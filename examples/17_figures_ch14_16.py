"""第 14–16 章出版配图生成脚本。

运行：python3.12 examples/17_figures_ch14_16.py
输出：figures/ch14_16/*.png（6 张 180 dpi 中文配图）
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
OUT = os.path.join(BASE, "figures", "ch14_16")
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


def fig14_1() -> None:
    """图14-1：在线序贯决策闭环与三层谱系。"""
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.axis("off")
    box(ax, 0.03, 0.60, 0.18, 0.18, "Agent\n策略/求解", PURPLE, 10)
    box(ax, 0.32, 0.60, 0.20, 0.18, "环境\n用户/司机/竞品", BLUE, 10)
    box(ax, 0.64, 0.60, 0.32, 0.18, "状态 s_t / 奖励 r_t\n增量毛利 − 护栏惩罚", GREEN, 9.6)
    arrow(ax, 0.22, 0.69, 0.31, 0.69, PURPLE)
    arrow(ax, 0.53, 0.69, 0.63, 0.69, BLUE)
    arrow(ax, 0.80, 0.60, 0.12, 0.60, RED)
    ax.text(0.50, 0.84, "a_t：价格档 / 券档 / 补贴率 → 改变未来状态（反馈回路）",
            ha="center", fontsize=9.6, color=RED)
    for i, (name, desc, col) in enumerate([
        ("L1 无上下文", "UCB / Thompson：新臂探索", TEAL),
        ("L2 Contextual Bandit", "LinUCB / NeuralUCB：单步个性化，工业首选", BLUE),
        ("L3 深度 RL / Offline RL", "DQN / PPO / CQL：跨期状态与仿真预筛", ORANGE),
    ]):
        y = 0.34 - i * 0.11
        box(ax, 0.12, y, 0.24, 0.09, name, col, 9)
        ax.add_patch(FancyBboxPatch((0.38, y), 0.50, 0.09, boxstyle="round,pad=0.005,rounding_size=0.015",
                                    facecolor=LIGHT, edgecolor="#CBD5E1"))
        ax.text(0.63, y + 0.045, desc, ha="center", va="center", fontsize=9, color=DARK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 14-1  在线序贯决策闭环与方法谱系", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig14_1_rl_loop.png")


def fig14_2() -> None:
    """图14-2：Bandit 与 Pacing 正交分层。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.axis("off")
    box(ax, 0.04, 0.60, 0.28, 0.18, "在线 Pacing λ(t)\n时间轨道 + PID + 熔断\n负责整体预算节奏", RED, 9.5)
    box(ax, 0.42, 0.60, 0.54, 0.18, "可行动作集\nA_t = { (u,j) : ΔGMV_uj − λ(t)·E_cost_uj > 0 }\n硬约束过滤：毛利/公平/频控", BLUE, 9.3)
    arrow(ax, 0.33, 0.69, 0.41, 0.69)
    box(ax, 0.42, 0.22, 0.54, 0.18, "Contextual Bandit / RL\n只在 A_t 内探索价格档/券档\n避免探索烧穿预算", GREEN, 9.5)
    arrow(ax, 0.69, 0.60, 0.69, 0.41, BLUE)
    arrow(ax, 0.90, 0.22, 0.18, 0.69, PURPLE)
    ax.text(0.20, 0.24, "线上增量\n与花费反馈", ha="center", fontsize=9.2, color=PURPLE)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 14-2  Bandit/RL 与在线 Pacing 的两层正交架构", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig14_2_bandit_pacing.png")


def fig15_1() -> None:
    """图15-1：LLM 能力边界与校验层。"""
    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    ax.axis("off")
    box(ax, 0.02, 0.60, 0.30, 0.22, "LLM 可做\n非结构化抽取 / 语义画像\n合规文案 / RAG 问答\nAgent SOP 编排", BLUE, 9.6)
    box(ax, 0.38, 0.60, 0.30, 0.22, "LLM 绝不可直接做\n输出最终价格数字\n替代实验估 CATE\n决定预算与券面额\n绕过审批执行", RED, 9.6)
    box(ax, 0.74, 0.60, 0.24, 0.22, "数值决策\n因果 Uplift\n运筹求解器\nλ(t) Pacing", GREEN, 9.6)
    box(ax, 0.16, 0.18, 0.68, 0.20, "程序校验层（必经）\nSchema 强约束｜合规词表｜价格/折扣上下界｜预算与毛利校验｜审计留痕｜硬熔断",
        DARK, 9.5)
    arrow(ax, 0.17, 0.60, 0.30, 0.39, GRAY)
    arrow(ax, 0.53, 0.60, 0.55, 0.39, GRAY)
    arrow(ax, 0.86, 0.60, 0.80, 0.39, GRAY)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 15-1  LLM 在定价系统中的能力边界与校验层", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig15_1_llm_boundary.png")


def fig15_2() -> None:
    """图15-2：多智能体 SOP 编排。"""
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    ax.axis("off")
    agents = [
        ("监控 Agent", "价格/库存/舆情异常\nSRM / 预算漂移", RED),
        ("分析 Agent", "诊断 Gate / Qini\nCATE / 历史 AB", BLUE),
        ("策略 Agent", "调用求解器生成候选\n+ λ 轨迹（不自行改价）", PURPLE),
        ("合规 Agent", "规则 + RAG 审查\n通过/驳回理由", ORANGE),
        ("审批/执行 Agent", "灰度 / AB / 熔断\n回滚与留痕", GREEN),
    ]
    for i, (name, body, col) in enumerate(agents):
        x = 0.015 + i * 0.198
        box(ax, x, 0.55, 0.175, 0.16, name, col, 9.6)
        ax.add_patch(FancyBboxPatch((x, 0.28), 0.175, 0.23, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=LIGHT, edgecolor="#CBD5E1"))
        ax.text(x + 0.0875, 0.395, body, ha="center", va="center", fontsize=8.8, color=DARK)
        if i < len(agents) - 1:
            arrow(ax, x + 0.175, 0.63, x + 0.198, 0.63, GRAY, 1.4)
    ax.text(0.5, 0.10, "工具白名单 + 权限边界 + 审计日志；高频确定性计算仍由代码完成。",
            ha="center", fontsize=9.6, color=DARK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 15-2  LLM 多智能体 SOP 编排", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig15_2_agent_sop.png")


def fig16_1() -> None:
    """图16-1：端到端综合案例的七层链路。"""
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    ax.axis("off")
    layers = [
        ("① 信号层", "LLM 事件抽取 → hype_index；PIT 实时供需与价格敏感度", BLUE),
        ("② 预测层", "多提前期单量/GMV 分位数 + Nested Logit P(k|r,x)", TEAL),
        ("③ 因果层", "随机空白桶 → CATE / ΔGMV_uj；诊断 Gate 通过后入模", GREEN),
        ("④ 优化层", "价格向量格点枚举 + 券档 0-1 稀疏匹配；拉格朗日 λ 拆分解耦", ORANGE),
        ("⑤ 在线层", "λ(t) PID Pacing + Bandit 在可行集内探索", PURPLE),
        ("⑥ 评估层", "六层评估 + 七道 Gate + 仿真回放 + 小流量 AB", RED),
        ("⑦ 护栏层", "品类 mix / 倒挂率=0 / 反套利 / 价格公平 / 熔断兜底", DARK),
    ]
    y = 0.88
    for name, body, col in layers:
        box(ax, 0.03, y, 0.18, 0.10, name, col, 9.5)
        ax.add_patch(FancyBboxPatch((0.23, y), 0.74, 0.10, boxstyle="round,pad=0.005,rounding_size=0.015",
                                    facecolor=LIGHT, edgecolor="#CBD5E1"))
        ax.text(0.60, y + 0.05, body, ha="center", va="center", fontsize=9.2, color=DARK)
        y -= 0.125
    ax.text(0.5, 0.01, "案例运行结论：联合优化优于单品类、LinUCB regret 低于随机、Pacing 预算偏差 <2%、LLM 合规拦截通过。",
            ha="center", fontsize=9.2, color=DARK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("图 16-1  端到端综合案例：从信号到护栏的七层链路", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig16_1_end_to_end_pipeline.png")


def main():
    fig14_1()
    fig14_2()
    fig15_1()
    fig15_2()
    fig16_1()
    assert len(SAVE_LIST) == 5
    for name in SAVE_LIST:
        assert os.path.getsize(os.path.join(OUT, name)) > 20_000
    print(f"[OK] 第 14–16 章配图生成完成，共 {len(SAVE_LIST)} 张，字体={FONT}")


if __name__ == "__main__":
    main()
