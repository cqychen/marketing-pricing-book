"""第 6–8 章出版配图生成脚本。

运行：python3.12 examples/12_figures_ch6_8.py
输出：figures/ch6_8/*.png（8 张 180 dpi 中文配图）
依赖：numpy, matplotlib
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib.font_manager as fm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "figures", "ch6_8")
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


def arrow(ax, x1, y1, x2, y2, color=DARK, lw=1.8, style="->"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, color=color, lw=lw))


def box(ax, x, y, w, h, text, color=DARK, fontsize=9.5, text_color="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor=color, edgecolor="none", alpha=0.95))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, fontsize=fontsize, fontweight="bold")


def fig6_1() -> None:
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    ax.axis("off")
    # 观测混杂 DAG
    ax.text(0.05, 0.90, "观测数据（存在混杂）：不能把 P(Y|T) 当成 P(Y|do(T))", fontsize=11.5, fontweight="bold", color=DARK)
    for (x, y, lab, col) in [(0.18, 0.48, "X / U\n混杂变量", PURPLE), (0.50, 0.65, "T\n发券/调价", ORANGE), (0.82, 0.48, "Y\n成交/GMV", BLUE)]:
        ax.add_patch(Circle((x, y), 0.085, facecolor=col, edgecolor="white", linewidth=2))
        ax.text(x, y, lab, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    arrow(ax, 0.26, 0.53, 0.43, 0.62, PURPLE)
    arrow(ax, 0.26, 0.43, 0.74, 0.43, PURPLE)
    arrow(ax, 0.58, 0.60, 0.76, 0.52, ORANGE)
    ax.text(0.50, 0.32, "X 同时影响 T 与 Y ⇒ 朴素比较含 Selection Bias", ha="center", fontsize=9.4, color=RED)
    # RCT 图
    ax.text(0.05, 0.22, "随机实验（RCT）：T 与 X 独立，随机化切断混杂路径", fontsize=11.5, fontweight="bold", color=DARK)
    box(ax, 0.22, 0.06, 0.16, 0.10, "随机分流", GREEN)
    arrow(ax, 0.39, 0.11, 0.55, 0.11, GREEN)
    box(ax, 0.56, 0.13, 0.14, 0.07, "T=1", ORANGE, 9)
    box(ax, 0.56, 0.03, 0.14, 0.07, "T=0", BLUE, 9)
    ax.text(0.80, 0.11, "E[Y(1)-Y(0)]\n= ATE 无偏", ha="center", va="center", fontsize=9.5, color=DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 6-1  因果 DAG：关联、干预与随机化断点", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig6_1_causal_dag.png")


def fig6_2() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0))
    strata = ["轻症", "重症"]
    t_rate = [0.50, 0.10]
    c_rate = [0.55, 0.15]
    x = np.arange(2)
    axes[0].bar(x - 0.18, t_rate, 0.35, color=ORANGE, label="实验组")
    axes[0].bar(x + 0.18, c_rate, 0.35, color=BLUE, label="对照组")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(strata)
    axes[0].set_ylim(0, 0.7)
    axes[0].set_ylabel("转化率")
    axes[0].set_title("分层：每层实验组都更差", fontsize=11.5, fontweight="bold", color=DARK)
    axes[0].legend(frameon=False)
    clean(axes[0])
    overall_t, overall_c = 0.46, 0.19
    axes[1].bar([0, 1], [overall_t, overall_c], color=[ORANGE, BLUE], width=0.48)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["实验组(90%轻症)", "对照组(90%重症)"])
    axes[1].set_ylim(0, 0.7)
    axes[1].set_title("总体：实验组反而更好（辛普森悖论）", fontsize=11.5, fontweight="bold", color=DARK)
    axes[1].text(0.5, 0.60, "结构失衡制造假象", ha="center", fontsize=9.5, color=RED)
    clean(axes[1])
    fig.suptitle("图 6-2  辛普森悖论：分层结论与总体结论可以完全相反", fontsize=13, fontweight="bold", color=DARK, y=1.02)
    fig.tight_layout()
    save(fig, "fig6_2_simpson_paradox.png")


def fig6_3() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 400)
    t_resid = rng.normal(0, 0.4, 400)
    y_resid = 1.2 * t_resid + rng.normal(0, 0.25, 400)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))
    axes[0].scatter(x, t_resid, s=18, alpha=0.55, color=ORANGE)
    axes[0].axhline(0, color=GRAY, linewidth=1)
    axes[0].set_xlabel("协变量 X")
    axes[0].set_ylabel("处理残差 T−ê(X)")
    axes[0].set_title("正交化：处理残差与 X 无关", fontsize=11, fontweight="bold", color=DARK)
    axes[1].scatter(t_resid, y_resid, s=18, alpha=0.55, color=BLUE)
    k = np.linalg.lstsq(t_resid.reshape(-1, 1), y_resid, rcond=None)[0][0]
    xs = np.linspace(t_resid.min(), t_resid.max(), 50)
    axes[1].plot(xs, k * xs, color=RED, linewidth=2.2, label=f"斜率 θ̂={k:.2f}")
    axes[1].set_xlabel("T−ê(X)")
    axes[1].set_ylabel("Y−m̂(X)")
    axes[1].set_title("残差对残差回归得到去偏效应", fontsize=11, fontweight="bold", color=DARK)
    axes[1].legend(frameon=False)
    for ax in axes:
        clean(ax)
    fig.suptitle("图 6-3  DML/Robinson 直觉：先剔除 X 能解释的部分，再估计因果斜率", fontsize=12.8, fontweight="bold", color=DARK, y=1.02)
    fig.tight_layout()
    save(fig, "fig6_3_dml_orthogonality.png")


def fig7_1() -> None:
    fig, ax = plt.subplots(figsize=(9.4, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="#CBD5E1", linewidth=1.2)
    ax.axvline(0.5, color="#CBD5E1", linewidth=1.2)
    quads = [
        (0.03, 0.53, "Sure Thing\nY(0)=1, Y(1)=1\nUplift=0｜不发券", BLUE),
        (0.53, 0.53, "Persuadable\nY(0)=0, Y(1)=1\nUplift=+1｜重点发", GREEN),
        (0.03, 0.03, "Lost Cause\nY(0)=0, Y(1)=0\nUplift=0｜不发券", GRAY),
        (0.53, 0.03, "Do-Not-Disturb\nY(0)=1, Y(1)=0\nUplift=−1｜严禁触达", RED),
    ]
    for x, y, txt, col in quads:
        box(ax, x, y, 0.44, 0.42, txt, col, 10.2)
    ax.set_xlabel("Y(0)：不干预时是否转化  →")
    ax.set_ylabel("Y(1)：干预后是否转化  →")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("图 7-1  Response 四象限：为什么不能用响应概率排序发券", fontsize=13, fontweight="bold", color=DARK, pad=12)
    ax.text(0.5, -0.06, "横纵轴仅示意四类行为；连续 GMV 场景同理，用 ΔY=Y(1)−Y(0) 排序。", ha="center", fontsize=9, color=GRAY)
    save(fig, "fig7_1_response_four_quadrants.png")


def fig7_2() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    ax.axis("off")
    cols = [(0.02, "Meta-Learner", BLUE, "S / T / X / R\n任意 ML 底座\n工业首选基线"),
            (0.27, "Tree-Based", GREEN, "Uplift Tree / Forest\nCTS / Honest Tree\n分裂最大化 τ 异质性"),
            (0.52, "Deep CATE", PURPLE, "TARNet → CFRNet → DragonNet\n共享表征 + 双头 + 平衡\n百万级高维非线性"),
            (0.77, "估计框架", ORANGE, "DML / IPW / AIPW\nCross-Fitting + 正交得分\n要置信区间/签字")]
    for x, title, col, body in cols:
        box(ax, x, 0.62, 0.21, 0.14, title, col, 10.5)
        ax.add_patch(FancyBboxPatch((x, 0.20), 0.21, 0.38, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    facecolor=LIGHT, edgecolor="#CBD5E1"))
        ax.text(x + 0.105, 0.39, body, ha="center", va="center", fontsize=9.2, color=DARK)
    ax.text(0.5, 0.91, "先定 DGP（RCT/观测、T/C 比例、高维程度、Top-K vs CATE 精度），再选模型族",
            ha="center", fontsize=11.2, fontweight="bold", color=DARK)
    ax.text(0.5, 0.08, "没有永远最好的 Uplift Model：工业实践是维护候选集 + 统一评估 + 多条件 Gate",
            ha="center", fontsize=9.8, color=RED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 7-2  Uplift 模型族与选型路径", fontsize=13, fontweight="bold", color=DARK, pad=10)
    save(fig, "fig7_2_uplift_model_families.png")


def fig7_3() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ax.axis("off")
    box(ax, 0.34, 0.72, 0.32, 0.16, "根节点\nn=1200, τ=0.04\n(T/C 混杂)", GRAY, 9.6)
    arrow(ax, 0.42, 0.72, 0.24, 0.48, BLUE)
    arrow(ax, 0.58, 0.72, 0.76, 0.48, BLUE)
    ax.text(0.43, 0.63, "x₀>0, x₃>0\n最大化 (τ_L−τ_R)²", ha="center", fontsize=9.2, color=BLUE)
    box(ax, 0.06, 0.25, 0.36, 0.18, "左叶：高增量人群\nY_t−Y_c=+0.28\n重点发券", GREEN, 9.8)
    box(ax, 0.58, 0.25, 0.36, 0.18, "右叶：低/负增量人群\nY_t−Y_c=−0.03\n不发 / 观察", RED, 9.8)
    ax.text(0.5, 0.10, "Uplift Tree 不是把 Y 分纯，而是把处理效应 τ(x) 分得尽可能不均；Honest 样本分离防过拟合。",
            ha="center", fontsize=9.4, color=DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 7-3  Uplift Tree 的异质性分裂", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig7_3_uplift_tree_split.png")


def fig8_1() -> None:
    rng = np.random.default_rng(8)
    n = 1000
    tau = np.where(rng.random(n) < 0.25, 0.30, np.where(rng.random(n) < 0.2, -0.05, 0.02))
    T = rng.binomial(1, 0.5, n)
    p0 = 0.25 + 0.25 * rng.random(n)
    Y = rng.binomial(1, np.clip(p0 + T * tau, 0.01, 0.99))
    full = np.argsort(-tau)
    good = np.argsort(-(tau + rng.normal(0, 0.06, n)))
    resp = np.argsort(-p0)

    def curve(order):
        ts, ys = T[order], Y[order]
        nt, nc = ts.sum(), (1 - ts).sum()
        return np.concatenate([[0.0], np.cumsum(ys * ts) - np.cumsum(ys * (1 - ts)) * (nc / nt)])

    cg, cgood, cres = curve(full), curve(good), curve(resp)
    x = np.linspace(0, 100, n + 1)
    rand = np.linspace(0, cg[-1], n + 1)
    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    ax.plot(x, cg, color=PURPLE, linewidth=2.2, linestyle="--", label="Oracle（真 τ 排序上界）")
    ax.plot(x, cgood, color=GREEN, linewidth=2.6, label="Uplift 模型")
    ax.plot(x, cres, color=ORANGE, linewidth=2.2, label="Response 模型（错误基线）")
    ax.plot(x, rand, color=GRAY, linewidth=1.6, linestyle=":", label="随机排序")
    ax.fill_between(x, rand, cgood, color=GREEN, alpha=0.10)
    ax.set_xlabel("覆盖人群比例（按模型得分降序，%）")
    ax.set_ylabel("累计增量转化（Qini / Gain）")
    ax.set_title("图 8-1  Qini / Cumulative Gain 曲线：面积越大，排序带来的增量越高", fontsize=12.6, fontweight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, loc="upper left")
    clean(ax)
    save(fig, "fig8_1_qini_gain_curves.png")


def fig8_2() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.axis("off")
    gates = [
        ("G1\nDiagnostics\nSRM/SMD/Overlap/Leakage", BLUE),
        ("G2\nRanking\nAUUC/Qini 不退化", TEAL),
        ("G3\nCalibration\n分箱预测≈真实", GREEN),
        ("G4\nPolicy Value\nTop-K/阈值净收益↑", ORANGE),
        ("G5\nBootstrap CI\n95%下界>0", PURPLE),
        ("G6\nSlice\n高价值/新客无严重负效应", RED),
        ("G7\n线上 AB\n增量显著且成本达标", DARK),
    ]
    for i, (txt, col) in enumerate(gates):
        x = 0.01 + i * 0.142
        box(ax, x, 0.42, 0.128, 0.32, txt, col, 8.6)
        if i < len(gates) - 1:
            arrow(ax, x + 0.128, 0.58, x + 0.142, 0.58, GRAY, 1.3)
    ax.text(0.5, 0.87, "Model Promotion Gate：多条件门禁，而非离线榜单 TOP-1", ha="center", fontsize=12.5, fontweight="bold", color=DARK)
    ax.text(0.5, 0.20, "任一 Gate 失败 → 修实验/修特征/换模型/限制人群；离线仅筛候选，G7 线上实验才是最终判决。",
            ha="center", fontsize=9.8, color=RED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 8-2  七道模型晋升 Gate", fontsize=13, fontweight="bold", color=DARK, pad=10)
    save(fig, "fig8_2_promotion_gates.png")


def main():
    fig6_1()
    fig6_2()
    fig6_3()
    fig7_1()
    fig7_2()
    fig7_3()
    fig8_1()
    fig8_2()
    assert len(SAVE_LIST) == 8
    for name in SAVE_LIST:
        assert os.path.getsize(os.path.join(OUT, name)) > 20_000
    print(f"[OK] 第 6–8 章配图生成完成，共 {len(SAVE_LIST)} 张，字体={FONT}")


if __name__ == "__main__":
    main()
