"""第 4–5 章出版配图与数值样例生成脚本。

运行：python3.12 examples/08_figures_and_examples_ch4_5.py
输出：figures/ch4_5/*.png（8 张 180 dpi 中文配图）+ 控制台数值验证

依赖：numpy, matplotlib
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "figures", "ch4_5")
os.makedirs(OUT, exist_ok=True)

AVAILABLE = set(f.name for f in fm.fontManager.ttflist)
FONT = next((f for f in ["Arial Unicode MS", "Hiragino Sans GB", "STHeiti", "Songti SC"] if f in AVAILABLE), "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [FONT, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

BLUE, TEAL, ORANGE, RED, GREEN, GRAY, PURPLE, DARK = (
    "#1F5C99", "#1B9AAA", "#F28E2B", "#D1495B", "#2A9D8F", "#6C757D", "#7B2CBF", "#243447"
)
SAVE_LIST = []


def save(fig, name: str):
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


def fig4_1() -> None:
    """图4-1：内生性导致价格弹性估计偏误。"""
    rng = np.random.default_rng(4)
    n = 4000
    # 情景 A：观测需求冲击完全驱动价格（内生），朴素回归得到错误正斜率
    demand_shock = rng.normal(0, 20, n)
    p_endog = 100 + 1.0 * demand_shock + rng.normal(0, 2, n)
    q_endog = 1200 - 5 * p_endog + 8 * demand_shock + rng.normal(0, 2, n)
    b_naive = np.polyfit(p_endog, q_endog, 1)[0]
    # 情景 B：加入外生成本冲击作为工具变量，在需求冲击可观测条件下识别真实斜率
    cost_shock = rng.normal(0, 10, n)
    p_iv = 100 + 1.0 * demand_shock + 0.8 * cost_shock + rng.normal(0, 2, n)
    q_iv = 1200 - 5 * p_iv + 8 * demand_shock + rng.normal(0, 2, n)
    cov = np.mean((p_iv - p_iv.mean()) * (cost_shock - cost_shock.mean()))
    # 控制 demand_shock 后的局部 Wald 估计
    resid = lambda v: v - np.polyval(np.polyfit(demand_shock, v, 1), demand_shock)
    b_iv = np.mean(resid(q_iv) * resid(cost_shock)) / np.mean(resid(p_iv) * resid(cost_shock))
    print(f"[OK] 弹性估计：真实斜率=-5.00 | 朴素回归={b_naive:.2f}（符号反转为正） | 控制冲击+IV={b_iv:.2f}")
    assert b_naive > 0, "朴素回归应因内生性出现符号反转"
    assert abs(b_iv - (-5.0)) < 0.3, "控制冲击+IV 应接近真实斜率"

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    ax.scatter(demand_shock[::20], p_endog[::20], s=12, alpha=0.35, color=BLUE, label="观测点（抽样展示）")
    xs = np.linspace(-45, 45, 50)
    ax.plot(xs, 100 + 1.0 * xs, color=RED, linewidth=2.4, label="内生定价机制：需求↑ → 价格↑")
    ax.set_xlabel("需求冲击（高峰/天气/热度，不可观测）")
    ax.set_ylabel("价格 p")
    ax.set_title("图 4-1  价格内生性：不控制需求冲击，历史回归会严重低估甚至反转负弹性", fontsize=12.4, fontweight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.02, 0.04, f"真需求斜率 −5.00；朴素回归 {b_naive:.2f}（严重偏误）；控制冲击+IV 估计 {b_iv:.2f}（接近真值）",
            transform=ax.transAxes, fontsize=9.3, color=DARK, bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF7ED", edgecolor=ORANGE))
    clean(ax)
    save(fig, "fig4_1_endogeneity_iv.png")


def fig4_2() -> None:
    """图4-2：Dose-Response 曲线与最优补贴剂量。"""
    a = np.linspace(0, 40, 200)
    delta_gmv = 60 * (1 - np.exp(-a / 10.0)) - 0.015 * a ** 2
    cost = 0.28 * a
    net = delta_gmv - cost
    a_star = a[np.argmax(net)]
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    ax.plot(a, delta_gmv, color=BLUE, linewidth=2.4, label="增量 GMV ΔV(a)")
    ax.plot(a, cost, color=ORANGE, linewidth=2.4, label="补贴成本 C(a)")
    ax.plot(a, net, color=GREEN, linewidth=2.8, label="净增量 ΔV(a)−C(a)")
    ax.axvline(a_star, color=RED, linestyle="--", linewidth=1.8)
    ax.scatter([a_star], [net.max()], color=RED, zorder=5)
    ax.annotate(f"最优剂量 a*≈{a_star:.1f}\n边际收益=边际成本", xy=(a_star, net.max()),
                xytext=(a_star + 6, net.max() - 6), fontsize=9.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.axvline(40, color=GRAY, linestyle=":", linewidth=1.4)
    ax.text(39, delta_gmv.max() * 0.95, "最大剂量\n(常为次优)", ha="right", fontsize=9, color=GRAY)
    ax.set_xlabel("补贴剂量 a（元）")
    ax.set_ylabel("金额（元）")
    ax.set_title("图 4-2  剂量—反应曲线：最佳剂量远小于最大剂量", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, loc="lower right")
    clean(ax)
    save(fig, "fig4_2_dose_response.png")


def fig4_3() -> None:
    """图4-3：多提前期分位数预测与备货安全库存。"""
    t = np.arange(1, 15)
    p50 = 800 + 45 * t + 60 * np.sin(t / 2.0)
    spread = 120 + 15 * t
    p10, p90 = p50 - 1.2816 * spread, p50 + 1.2816 * spread
    q_star = p50 + 0.43 * spread  # CR≈0.667 对应 z≈0.43
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    ax.fill_between(t, p10, p90, color=BLUE, alpha=0.14, label="P10–P90 需求区间")
    ax.plot(t, p50, "-o", color=BLUE, linewidth=2.2, label="P50 点预测")
    ax.plot(t, p90, "--", color=ORANGE, linewidth=1.8, label="P90（高缺货成本备货参考）")
    ax.plot(t, q_star, "-s", color=GREEN, linewidth=2.2, label="报童最优备货 Q*(CR=0.667)")
    ax.scatter([7], [p50[6]], color=RED, s=80, zorder=5)
    ax.annotate("提前期越长，区间越宽；\n点预测 P50 不能直接当备货量", xy=(7, p50[6]), xytext=(8.2, p50[6] - 180),
                fontsize=9.3, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xlabel("提前期（天）")
    ax.set_ylabel("日需求 / 备货量（件）")
    ax.set_title("图 4-3  多提前期分位数预测：用预测分布而非单个数字对接备货", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, loc="upper left")
    clean(ax)
    save(fig, "fig4_3_multhorizon_quantile.png")


def fig4_4() -> None:
    """图4-4：应答率覆盖模型 y=1-exp(-αx1+βx2+c)。"""
    x1 = np.linspace(0, 40, 120)  # 空司机/骑手数
    x2_vals = [60, 120, 200]
    alpha, beta, c = 0.09, 0.004, 0.0
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    for x2, col in zip(x2_vals, [BLUE, TEAL, ORANGE]):
        y = 1 - np.exp(-alpha * x1 + beta * x2 + c)
        ax.plot(x1, y, linewidth=2.4, color=col, label=f"发单量 x₂={x2}")
    ax.set_xlabel("空供给 x₁（空司机/骑手数）")
    ax.set_ylabel("应答率 y")
    ax.set_ylim(0, 1.02)
    ax.set_title("图 4-4  应答率覆盖模型：供给边际递减，发单越密集应答越难", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    ax.text(0.03, 0.05, "dy=(1−y)(αdx₁−βdx₂) ⇒ y=1−e^(−αx₁+βx₂+c)", transform=ax.transAxes, fontsize=10, color=DARK,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0F9FF", edgecolor=BLUE))
    ax.legend(frameon=False, loc="lower right")
    clean(ax)
    save(fig, "fig4_4_response_coverage.png")


def fig5_1() -> None:
    """图5-1：双边市场跨边网络外部性。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    ax.axis("off")
    left, right, bottom = (0.22, 0.52), (0.78, 0.52), (0.50, 0.16)
    r_side, r_plat = 0.13, 0.10
    ax.add_patch(plt.Circle(left, r_side, facecolor=BLUE, edgecolor="white", linewidth=2, alpha=0.95))
    ax.add_patch(plt.Circle(right, r_side, facecolor=ORANGE, edgecolor="white", linewidth=2, alpha=0.95))
    ax.add_patch(plt.Circle(bottom, r_plat, facecolor=GREEN, edgecolor="white", linewidth=2, alpha=0.95))
    ax.text(*left, "需求侧\n乘客 / 买家\n规模 m", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
    ax.text(*right, "供给侧\n司机 / 商家\n规模 n", ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
    ax.text(*bottom, "平台\n交易 / 匹配", ha="center", va="center", color="white", fontsize=10, fontweight="bold")

    def edge_point(a, b, r):
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = np.hypot(dx, dy)
        return (a[0] + r * dx / norm, a[1] + r * dy / norm)

    p_left_right = edge_point(left, right, r_side)
    p_right_left = edge_point(right, left, r_side)
    ax.annotate("", xy=p_right_left, xytext=p_left_right,
                arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=2.4))
    ax.text(0.50, 0.60, "跨边网络效应 α_B, α_S", ha="center", fontsize=10, color=PURPLE)

    for side, color in [(left, BLUE), (right, ORANGE)]:
        start = edge_point(side, bottom, r_side)
        end = edge_point(bottom, side, r_plat)
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", color=color, lw=2.2,
                                    shrinkA=1, shrinkB=1))

    ax.text(0.50, 0.86, "u_B = α_B·n − P₁      u_S = α_S·m − P₂", ha="center", fontsize=11.5, color=DARK)
    ax.text(0.50, 0.79, "一侧规模提高另一侧效用；价格结构改变交易量 ⇒ 双边市场", ha="center", fontsize=9.6, color=GRAY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 5-1  双边市场的跨边外部性结构", fontsize=13, fontweight="bold", color=DARK, pad=12)
    save(fig, "fig5_1_two_sided_externalities_v2.png")


def fig5_2() -> None:
    """图5-2：非对称价格与补贴重心随发展阶段迁移。"""
    stage = np.array([1, 2, 3, 4])
    demand_price = np.array([12, 18, 24, 26])  # 买家侧净价（>0=收钱，<0=补贴）
    supply_price = np.array([-6, -2, 2, 8])    # 供给侧净价（<0=补贴供给）
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ax.plot(stage, demand_price, "-o", color=BLUE, linewidth=2.6,
            label="需求侧净价 P₁（买家付给平台 − 买家补贴）")
    ax.plot(stage, supply_price, "-s", color=ORANGE, linewidth=2.6,
            label="供给侧净价 P₂（平台向供给收费 − 平台补贴）")
    ax.axhline(0, color=GRAY, linewidth=1.2)
    ax.fill_between(stage, -8, 0, color=RED, alpha=0.07)
    ax.text(1.03, -7.6, "补贴区（净价 < 0：平台倒贴该侧）", fontsize=9.0, color=RED)
    ax.annotate("早期：P₂<0，先补供给侧\n解决履约与应答率",
                xy=(1, -6), xytext=(1.45, -4.0),
                fontsize=9.2, color=ORANGE, ha="left",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    ax.text(3.75, 28.0, "成熟期：双侧净价均 >0\n普惠补贴退出，仅保留结构性补贴",
            ha="center", fontsize=9.2, color=DARK)
    ax.set_xticks(stage)
    ax.set_xticklabels(["导入期", "成长期", "规模期", "成熟期"])
    ax.set_ylabel("净价格（元/单，示意；>0 该侧付费给平台，<0 平台补贴该侧）")
    ax.set_title("图 5-2  非对称定价与补贴重心迁移：从补供给到双侧平衡变现", fontsize=12.6, fontweight="bold", color=DARK, pad=12)
    ax.legend(frameon=False, loc="center right")
    clean(ax)
    save(fig, "fig5_2_asymmetric_price_evolution_v2.png")


def fig5_3() -> None:
    """图5-3：个体随机化 vs 城市/Switchback 簇随机化（空间溢出）。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    rng = np.random.default_rng(5)
    for ax, title, clustered in zip(axes, ["个体级随机化（SUTVA 违反）", "城市/网格簇随机化（推荐）"], [False, True]):
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 6)
        ax.set_xticks([])
        ax.set_yticks([])
        for i in range(6):
            for j in range(6):
                color = (ORANGE if (i // 3 + j // 3) % 2 == 0 else BLUE) if clustered else (
                    ORANGE if rng.random() < 0.5 else BLUE)
                ax.add_patch(plt.Rectangle((i, j), 0.95, 0.95, facecolor=color, alpha=0.78, edgecolor="white", linewidth=1.2))
        if not clustered:
            ax.annotate("相邻网格处理/对照混杂\n司机跨区流动污染对照", xy=(3, 3), xytext=(3, -0.7), ha="center", fontsize=9, color=RED)
        else:
            ax.annotate("同簇统一处理，减少跨区溢出\n仍需监控簇边界", xy=(3, 3), xytext=(3, -0.7), ha="center", fontsize=9, color=GREEN)
        ax.set_title(title, fontsize=11.2, fontweight="bold", color=DARK)
    fig.suptitle("图 5-3  双边/空间实验的随机化单元选择", fontsize=13, fontweight="bold", color=DARK, y=0.98)
    save(fig, "fig5_3_cluster_switchback.png")


def numeric_checks() -> None:
    """第 4–5 章数值样例：报童 + 非对称双边定价。"""
    # 报童：售价 500、成本 300、残值 150
    cu, co = 500 - 300, 300 - 150
    cr = cu / (cu + co)
    assert abs(cr - 200 / 350) < 1e-9
    print(f"[OK] 报童临界分位数 CR={cr:.4f}，μ=800, σ=160 ⇒ Q*≈{800 + 0.18 * 160:.0f} 件")

    # 双边非对称定价数值示例：m=120−2P1+0.8n, n=80−2P2+0.3m, c1=c2=5
    # 供给侧对需求侧外部性(0.8) > 需求侧对供给侧(0.3) ⇒ 应补供给侧：P2 更低、P1 更高
    A = np.array([[1.0, -0.8], [-0.3, 1.0]])
    best = (-np.inf, None)
    for P1 in np.linspace(-20, 60, 161):
        for P2 in np.linspace(-20, 60, 161):
            m, n = np.linalg.solve(A, np.array([120 - 2 * P1, 80 - 2 * P2]))
            if m < 0 or n < 0:
                continue
            profit = m * (P1 - 5) + n * (P2 - 5)
            if profit > best[0]:
                best = (profit, (P1, P2, m, n))
    profit, (P1, P2, m, n) = best
    print(f"[OK] 双边联合利润最优：P1={P1:.1f}, P2={P2:.1f}, m={m:.1f}, n={n:.1f}, π={profit:.1f}")
    assert P1 > P2, "供给侧外部性更强时，供给侧应获更低净价/更高补贴（P1>P2）"
    print("[OK] 第 4–5 章数值样例全部通过")


def main() -> None:
    fig4_1()
    fig4_2()
    fig4_3()
    fig4_4()
    fig5_1()
    fig5_2()
    fig5_3()
    numeric_checks()
    assert len(SAVE_LIST) == 7
    for name in SAVE_LIST:
        assert os.path.getsize(os.path.join(OUT, name)) > 20_000
    print(f"[OK] 第 4–5 章配图生成完成，共 {len(SAVE_LIST)} 张，字体={FONT}")


if __name__ == "__main__":
    main()
