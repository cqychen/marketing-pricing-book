"""第 9–10 章出版配图生成脚本。

运行：python3.12 examples/14_figures_ch9_10.py
输出：figures/ch9_10/*.png（7 张 180 dpi 中文配图）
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
OUT = os.path.join(BASE, "figures", "ch9_10")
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


def fig9_1() -> None:
    """图9-1：全局耦合约束与拉格朗日拆解。"""
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    ax.axis("off")
    box(ax, 0.03, 0.66, 0.24, 0.18, "全局目标\nΣ GMV_i(r_i)\ns.t. Σ Profit_i ≥ Π₀", BLUE, 9.6)
    box(ax, 0.38, 0.66, 0.24, 0.18, "引入 λ≥0\nL = Σ GMV_i\n+λ(Σ Profit_i−Π₀)", PURPLE, 9.6)
    box(ax, 0.73, 0.66, 0.24, 0.18, "固定 λ 后\n按询价可分\n逐单 argmax", GREEN, 9.6)
    arrow(ax, 0.28, 0.75, 0.37, 0.75)
    arrow(ax, 0.63, 0.75, 0.72, 0.75)
    ax.text(0.5, 0.50, "score_i(r) = E[GMV_i(r)] + λ · E[Profit_i(r)]", ha="center", fontsize=12.5, fontweight="bold", color=DARK)
    box(ax, 0.18, 0.20, 0.28, 0.16, "λ 小 → 偏 GMV\n低价/高补贴冲量", ORANGE, 9.6)
    box(ax, 0.54, 0.20, 0.28, 0.16, "λ 大 → 偏毛利\n提价/收紧补贴", TEAL, 9.6)
    ax.text(0.5, 0.08, "λ 是优化层的影子价格（业务权衡参数），不是模型参数；扫描 λ 后按全局毛利约束选解。",
            ha="center", fontsize=9.3, color=RED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 9-1  拉格朗日对偶：把全局耦合约束拆成逐单独立决策", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig9_1_lagrangian_decomposition.png")


def fig9_2() -> None:
    """图9-2：λ 扫描 GMV–Profit 前沿。"""
    lam = np.linspace(0, 6, 61)
    # 示意：λ 增大 → 毛利上升、GMV 下降
    profit = 1800 + 900 * (1 - np.exp(-lam / 1.2))
    gmv = 6000 - 1400 * (1 - np.exp(-lam / 1.2))
    baseline = 2350
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    ax.plot(lambda_:=(profit), gmv, color=BLUE, linewidth=2.8, label="可行前沿（每个 λ 对应一个策略）")
    ax.axhline(baseline, color=RED, linestyle="--", linewidth=1.7, label=f"毛利基线 Π₀={baseline}")
    idx = np.argmax(np.where(profit >= baseline, gmv, -np.inf))
    ax.scatter([profit[idx]], [gmv[idx]], color=GREEN, s=90, zorder=5)
    ax.annotate(f"满足毛约束的最大 GMV 解\nλ≈{lam[idx]:.2f}", xy=(profit[idx], gmv[idx]),
                xytext=(profit[idx] + 120, gmv[idx] - 260), fontsize=9.6, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.set_xlabel("总毛利 Profit")
    ax.set_ylabel("总 GMV")
    ax.set_title("图 9-2  λ 扫描的 GMV–毛利前沿", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, loc="upper right")
    clean(ax)
    save(fig, "fig9_2_lambda_frontier.png")


def fig9_3() -> None:
    """图9-3：求解路线谱系。"""
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.axis("off")
    rows = [
        ("精确 ILP", "HiGHS/SCIP/Gurobi", "小中型最优解 / 上界", PURPLE),
        ("增益 ROI 贪心", "紧预算近优、快、可解释", "百万级工程首选 / Candidate Generator", GREEN),
        ("拉格朗日对偶", "统一 λ + 二分/分段 λ", "百万级全局约束，可能有对偶间隙", BLUE),
        ("分桶降维 + 并行", "用户/商品聚类 + Spark", "超大规模特征与打分", ORANGE),
        ("在线 λ(t) + 熔断", "时间轨道 + PID + 硬上限", "实时流量与核销扰动", RED),
    ]
    for i, (name, mech, when, col) in enumerate(rows):
        y = 0.82 - i * 0.15
        box(ax, 0.02, y, 0.22, 0.115, name, col, 9.8)
        ax.add_patch(FancyBboxPatch((0.26, y), 0.32, 0.115, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=LIGHT, edgecolor="#CBD5E1"))
        ax.text(0.42, y + 0.057, mech, ha="center", va="center", fontsize=9.2, color=DARK)
        ax.add_patch(FancyBboxPatch((0.60, y), 0.38, 0.115, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor="white", edgecolor="#CBD5E1"))
        ax.text(0.79, y + 0.057, when, ha="center", va="center", fontsize=9.2, color=DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 1)
    ax.set_title("图 9-3  运筹求解路线谱系：精度、规模与实时性的取舍", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig9_3_solver_landscape.png")


def fig10_1() -> None:
    """图10-1：用户×券档矩阵与竖条挑档。"""
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    users = ["用户A", "用户B", "用户C", "用户D", "用户E"]
    coupons = ["0档(不发)", "3元", "8元", "15元"]
    # ROI 矩阵（示意，0档为-）
    roi = np.array([[0, 1.4, 2.1, 1.5], [0, 0.9, 1.7, 2.2], [0, 0.4, 0.8, 0.5],
                    [0, 1.1, 1.3, 0.9], [0, 0.2, 0.6, 0.7]])
    im = ax.imshow(roi, cmap="YlGnBu", vmin=0, vmax=2.4)
    ax.set_xticks(range(4))
    ax.set_xticklabels(coupons)
    ax.set_yticks(range(5))
    ax.set_yticklabels(users)
    for i in range(5):
        for j in range(4):
            txt = "—" if j == 0 else f"{roi[i,j]:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=10.5,
                    color="white" if roi[i, j] > 1.5 else DARK, fontweight="bold")
    # 竖条冠军
    best_j = roi.argmax(axis=1)
    for i, j in enumerate(best_j):
        ax.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, edgecolor=RED, linewidth=2.8))
    ax.set_title("图 10-1  用户×券档稀疏匹配：竖条内比定面额，冠军跨人比定人群", fontsize=12.4, fontweight="bold", color=DARK, pad=12)
    ax.text(0.5, -0.17, "红框=每人 ROI 冠军档；预算不足时按冠军 ROI 跨用户降序分配；0 档必须存在。",
            transform=ax.transAxes, ha="center", fontsize=9.2, color=RED)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("增益 ROI = ΔGMV / E_cost")
    save(fig, "fig10_1_vertical_strip_roi.png")


def fig10_2() -> None:
    """图10-2：紧预算 vs 宽预算：贪心与 ILP 差距。"""
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    labels = ["紧预算", "宽预算"]
    greedy = [818.2, 818.2]
    ilp = [837.6, 1366.7]
    x = np.arange(2)
    ax.bar(x - 0.18, greedy, 0.35, color=ORANGE, label="竖条挑档（固定ROI冠军）")
    ax.bar(x + 0.18, ilp, 0.35, color=BLUE, label="ILP 精确上界")
    for i in range(2):
        ax.text(x[i] - 0.18, greedy[i] + 25, f"{greedy[i]:.0f}", ha="center", fontsize=10, fontweight="bold", color=DARK)
        ax.text(x[i] + 0.18, ilp[i] + 25, f"{ilp[i]:.0f}", ha="center", fontsize=10, fontweight="bold", color=DARK)
    ax.text(0, 950, "97.7%\n近优", ha="center", fontsize=9.8, color=GREEN, fontweight="bold")
    ax.text(1, 950, "59.9%\n欠花", ha="center", fontsize=9.8, color=RED, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("ΔGMV")
    ax.set_ylim(0, 1600)
    ax.set_title("图 10-2  紧预算贪心近优，宽预算固定 ROI 冠军欠花（需 λ/ILP 提档）", fontsize=12.2, fontweight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, loc="upper left")
    clean(ax)
    save(fig, "fig10_2_greedy_vs_ilp.png")


def fig10_3() -> None:
    """图10-3：在线 PID Pacing 三层结构。"""
    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    ax.axis("off")
    box(ax, 0.03, 0.62, 0.22, 0.18, "① 时间基准轨道\nspent_target(t)=B·t/T", BLUE, 9.6)
    box(ax, 0.33, 0.62, 0.22, 0.18, "② PID 低通滤波\nλ(t)=λ+KP·gap+KI·∫+KD·Δ", PURPLE, 9.4)
    box(ax, 0.63, 0.62, 0.22, 0.18, "③ 硬熔断\nspent ≤ 1.02×B\n+5–10%缓冲", RED, 9.6)
    arrow(ax, 0.26, 0.71, 0.32, 0.71)
    arrow(ax, 0.56, 0.71, 0.62, 0.71)
    ax.text(0.5, 0.45, "偏差 gap=(spent−target)/B：花太快 → λ↑ 收紧；钱多时间少 → λ↓ 加速；核销超预期 → λ↑ 刹车",
            ha="center", fontsize=9.8, color=DARK)
    box(ax, 0.18, 0.18, 0.64, 0.14, "可行动作集 = { (u,j) : ΔGMV_uj − λ(t)·E_cost_uj > 0 }  →  Bandit 在可行集内探索", GREEN, 9.6)
    ax.text(0.5, 0.06, "故意迟钝的 PID 平滑流量脉冲与核销方差；硬熔断兜底；多次到达顺序 shuffle 评估花费分布。",
            ha="center", fontsize=9.2, color=GRAY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 10-3  在线 λ(t) Pacing：时间轨道 + PID + 硬熔断三层结构", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig10_3_pid_pacing.png")


def main():
    fig9_1()
    fig9_2()
    fig9_3()
    fig10_1()
    fig10_2()
    fig10_3()
    assert len(SAVE_LIST) == 6
    for name in SAVE_LIST:
        assert os.path.getsize(os.path.join(OUT, name)) > 20_000
    print(f"[OK] 第 9–10 章配图生成完成，共 {len(SAVE_LIST)} 张，字体={FONT}")


if __name__ == "__main__":
    main()
