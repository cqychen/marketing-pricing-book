"""第 1–3 章出版配图生成脚本。

运行：python3.12 examples/07_figures_ch1_3.py
输出：figures/ch1_3/*.png（9 张 180 dpi 矢量感 PNG）

依赖：numpy, matplotlib
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch
import matplotlib.font_manager as fm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "figures", "ch1_3")
os.makedirs(OUT, exist_ok=True)

# 选择系统中可用的中文字体（优先 Arial Unicode MS：同时覆盖中文与 U+2212 减号）
FONT_CANDIDATES = ["Arial Unicode MS", "Hiragino Sans GB", "STHeiti", "Songti SC"]
AVAILABLE = set(f.name for f in fm.fontManager.ttflist)
FONT = next((f for f in FONT_CANDIDATES if f in AVAILABLE), "DejaVu Sans")
plt.rcParams["font.sans-serif"] = [FONT, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

BLUE = "#1F5C99"
TEAL = "#1B9AAA"
ORANGE = "#F28E2B"
RED = "#D1495B"
GREEN = "#2A9D8F"
GRAY = "#6C757D"
LIGHT = "#EDF2F7"
DARK = "#243447"
PURPLE = "#7B2CBF"
SAVE_LIST = []


def save(fig, name: str) -> None:
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    SAVE_LIST.append(name)
    print("saved", os.path.relpath(path, BASE))


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=DARK)
    ax.set_facecolor("white")


def fig1_1() -> None:
    """图1-1：价值—价格—利润阶梯（EVE 分解）。"""
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    labels = ["参考价\n(最佳替代品)", "+ 正品鉴别\n差异化价值", "+ 履约确定性\n价值", "− 等待与\n不确定性折损", "= 总经济价值\nEVE"]
    vals = [899, 180, 90, -60, 1109]
    bottoms = [0, 899, 1079, 1019, 0]
    colors = [BLUE, GREEN, TEAL, RED, ORANGE]
    for i, (lab, v, b, c) in enumerate(zip(labels, vals, bottoms, colors)):
        ax.bar(i, v, bottom=b, color=c, width=0.62, alpha=0.92)
        ax.text(i, b + v / 2, f"{v:+d}" if i in (1, 2, 3) else f"{v}",
                ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        ax.text(i, -28, lab, ha="center", va="top", fontsize=9.5, color=DARK)
    ax.axhline(120, color=GRAY, linestyle="--", linewidth=1.4)
    ax.text(4.45, 120, "价格地板\n(变动成本≈120)", va="center", fontsize=9, color=GRAY)
    ax.axhline(999, color=PURPLE, linestyle="--", linewidth=1.4)
    ax.text(4.45, 999, "当前成交价\n(999)", va="center", fontsize=9, color=PURPLE)
    ax.axhline(1109, color=ORANGE, linestyle=":", linewidth=1.4)
    ax.text(4.45, 1109, "价值天花板\nEVE=1109", va="center", fontsize=9, color=ORANGE)
    ax.set_xticks([])
    ax.set_ylim(-120, 1280)
    ax.set_xlim(-0.6, 5.35)
    ax.set_ylabel("金额（元）")
    ax.set_title("图 1-1  价值定价的阶梯分解：价格锚定感知价值，而非成本加成", fontsize=13, fontweight="bold", color=DARK, pad=14)
    ax.text(-0.55, -105, "示例：限量球鞋；数值为教学用合成样例。", fontsize=8.5, color=GRAY)
    clean_ax(ax)
    save(fig, "fig1_1_value_price_ladder.png")


def fig1_2() -> None:
    """图1-2：提价 1% 的利润杠杆敏感度热图。"""
    margins = np.linspace(0.10, 0.80, 8)
    elas = np.linspace(-0.2, -3.0, 8)
    M, E = np.meshgrid(margins, elas)
    # dπ/π ≈ (1/m)·(1+ε)·dP/P
    impact = (1.0 / M) * (1.0 + E) * 100.0  # 百分比
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    im = ax.imshow(impact, origin="lower", cmap="RdBu_r", vmin=-6, vmax=6,
                   extent=[margins.min() * 100, margins.max() * 100, elas.min(), elas.max()], aspect="auto")
    for i in range(len(elas)):
        for j in range(len(margins)):
            val = impact[i, j]
            ax.text(margins[j] * 100, elas[i], f"{val:+.1f}%",
                    ha="center", va="center", fontsize=8.2,
                    color="white" if abs(val) > 3.2 else DARK)
    ax.axhline(-1.0, color="white", linewidth=1.8, linestyle="--", alpha=0.9)
    ax.text(79, -1.0, "ε=-1：利润近似不变线", va="center", ha="right", color="white", fontsize=9)
    ax.set_xlabel("毛利率（%）= (p−c)/p")
    ax.set_ylabel("需求价格弹性 ε（负值，越往下越敏感）")
    ax.set_title("图 1-2  提价 1% 对利润的近似影响：低毛利且缺乏弹性时杠杆最大", fontsize=13, fontweight="bold", color=DARK, pad=14)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("利润相对变化（%）")
    clean_ax(ax)
    save(fig, "fig1_2_profit_lever_heatmap.png")


def fig2_1() -> None:
    """图2-1：战略定价金字塔。"""
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    layers = [
        ("价格水平\n具体定多高 / 动态系数", ORANGE, 4.4),
        ("定价政策\n管理预期与行为：一口价/不杀熟", PURPLE, 5.2),
        ("价格与价值沟通\n让客户理解为什么值这个价", TEAL, 6.0),
        ("价格结构\n计量单位 × 区隔机制", GREEN, 6.8),
        ("价值创造\n为谁创造什么差异化价值", BLUE, 7.6),
    ]
    y = 0
    for i, (txt, color, w) in enumerate(layers):
        bottom_left = (10 - w) / 2
        bottom_right = 10 - bottom_left
        top_w = w + 0.55 if i < len(layers) - 1 else w
        top_left = (10 - top_w) / 2
        top_right = 10 - top_left
        poly = Polygon([(bottom_left, y), (bottom_right, y), (top_right, y + 0.9), (top_left, y + 0.9)],
                       closed=True, facecolor=color, edgecolor="white", linewidth=2, alpha=0.93)
        ax.add_patch(poly)
        ax.text(5, y + 0.45, txt, ha="center", va="center", color="white", fontsize=10.2, fontweight="bold")
        y += 0.95
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.1)
    ax.axis("off")
    ax.set_title("图 2-1  Nagle 战略定价金字塔：先结构与价值，再谈价格水平", fontsize=13.5, fontweight="bold", color=DARK, pad=12)
    ax.text(5, -0.25, "多数定价失效不是“算错一个价”，而是跳过价值创造与价格结构直接调价。", ha="center", fontsize=9.2, color=GRAY)
    save(fig, "fig2_1_strategic_pricing_pyramid.png")


def fig2_2() -> None:
    """图2-2：价格结构 = 计量单位 × 区隔机制。"""
    fig, ax = plt.subplots(figsize=(10.4, 5.8))
    ax.axis("off")
    col_x = [0.02, 0.27, 0.52, 0.77]
    col_w = 0.21
    headers = ["业务形态", "计量单位（价值随什么增长）", "区隔机制（自愿选择门槛）", "典型组合"]
    for x, h in zip(col_x, headers):
        ax.add_patch(FancyBboxPatch((x, 0.86), col_w, 0.10, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=DARK, edgecolor="none"))
        ax.text(x + col_w / 2, 0.91, h, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    rows = [
        ("网约车/外卖", "起步价 + 里程 + 时长", "时段 / 品类 / 会员 / 预约", "快车—特惠—专车价差带"),
        ("得物/潮品", "单品成交价 + 鉴别/加急费", "成色 / 尺码稀缺度 /  task", "普通发货 vs 极速鉴别"),
        ("SaaS/会员", "席位 / 用量 / 周期", "提前付费 / 年付 / 功能层级", "Freemium + 订阅 + 超额用量"),
        ("零售电商", "件数 / 重量 / 套餐", "满减 /  bundle / 新客 / 平峰", "阶梯价 + 组合券包"),
        ("即时零售", "SKU 价 + 配送费 + 时效", "门店 / 时效承诺 / 会员免运", "EDLP + 会员运费券"),
    ]
    for r, row in enumerate(rows):
        y = 0.73 - r * 0.145
        for c, val in enumerate(row):
            bg = LIGHT if r % 2 == 0 else "white"
            ax.add_patch(FancyBboxPatch((col_x[c], y), col_w, 0.12, boxstyle="round,pad=0.008,rounding_size=0.01",
                                        facecolor=bg, edgecolor="#CBD5E1", linewidth=0.7))
            ax.text(col_x[c] + col_w / 2, y + 0.06, val, ha="center", va="center", fontsize=9.2, color=DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 1)
    ax.set_title("图 2-2  价格结构的设计空间：计量单位决定“按什么收”，区隔决定“谁为何付更多”", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    ax.text(0.5, 0.01, "区隔必须可验证、客户自愿选择、低成本执行，否则会退化为不可解释的差别待遇。", ha="center", fontsize=9, color=GRAY)
    save(fig, "fig2_2_price_structure_fencing.png")


def fig2_3() -> None:
    """图2-3：捆绑销售提升总支付意愿（保留价格示例）。"""
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    groups = ["分开定价\n(max 700+100)", "纯捆绑\n(950)"]
    totals = [1600, 1900]
    detail = ["A: X=900,Y=100；B: X=700,Y=250\nX定价700 → 两人买；Y定价100 → 两人买",
              "A 总保留价 1000 ≥ 950；B 总保留价 950 = 950\n两人都买，总收入 = 2×950"]
    colors = [BLUE, GREEN]
    bars = ax.bar(groups, totals, color=colors, width=0.5, alpha=0.92)
    for b, t, d in zip(bars, totals, detail):
        ax.text(b.get_x() + b.get_width() / 2, t + 35, f"{t} 元", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=DARK)
        ax.text(b.get_x() + b.get_width() / 2, 950, d, ha="center", va="center", fontsize=9, color=DARK,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E1", alpha=0.92))
    ax.set_ylim(0, 2350)
    ax.set_ylabel("总收入（元）")
    ax.set_title("图 2-3  当保留价格负相关时，捆绑可把两个买家的支付意愿“拉平”", fontsize=12.8, fontweight="bold", color=DARK, pad=14)
    ax.text(0.5, -0.13, "X=球鞋，Y=养护包；A 更看重球鞋，B 更看重养护包。数值为教学用合成样例。",
            transform=ax.transAxes, ha="center", fontsize=8.8, color=GRAY)
    clean_ax(ax)
    save(fig, "fig2_3_bundling_reservation.png")


def fig2_4() -> None:
    """图2-4：EDLP vs Hi-Lo：价格周期与需求提前/延后。"""
    weeks = np.arange(1, 13)
    hi_lo_price = np.where(np.isin(weeks, [3, 7, 11]), 79, 109)
    edlp_price = np.full_like(weeks, 94, dtype=float)
    # 需求对价格做滞后与促销弹性响应
    base = 100 + 0.8 * weeks
    hi_lo_q = base + np.where(np.isin(weeks, [3, 7, 11]), 55, -12)
    edlp_q = base + 8
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.4), sharex=True)
    ax1.plot(weeks, edlp_price, "-o", color=BLUE, linewidth=2.2, label="EDLP 每日低价")
    ax1.plot(weeks, hi_lo_price, "-s", color=ORANGE, linewidth=2.2, label="Hi-Lo 高低价")
    ax1.set_ylabel("标价（元）")
    ax1.legend(frameon=False, loc="upper left")
    ax1.set_title("图 2-4  EDLP 与 Hi-Lo：低价定位公司通常坚持稳定低价而非频繁促销", fontsize=12.6, fontweight="bold", color=DARK)
    clean_ax(ax1)
    ax2.plot(weeks, edlp_q, "-o", color=BLUE, linewidth=2.2, label="EDLP 需求")
    ax2.plot(weeks, hi_lo_q, "-s", color=ORANGE, linewidth=2.2, label="Hi-Lo 需求")
    ax2.axvspan(2.6, 3.4, color=ORANGE, alpha=0.12)
    ax2.axvspan(6.6, 7.4, color=ORANGE, alpha=0.12)
    ax2.axvspan(10.6, 11.4, color=ORANGE, alpha=0.12)
    ax2.set_ylabel("周销量（件）")
    ax2.set_xlabel("周次")
    ax2.legend(frameon=False, loc="upper left")
    ax2.text(6.5, 55, "用户学会等待促销 → 需求被跨期搬运", ha="center", fontsize=9.2, color=GRAY)
    clean_ax(ax2)
    fig.tight_layout()
    save(fig, "fig2_4_edlp_vs_hilo.png")


def fig3_1() -> None:
    """图3-1：三种价格歧视与互联网形态。"""
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    ax.axis("off")
    cols = [0.02, 0.34, 0.67]
    w = 0.30
    blocks = [
        ("一级：个体定价", "按每个买家的支付意愿", "理论极限：完全抽取消费者剩余",
         "互联网合规形态：个性化让利\n（千人千券、会员权益）\n禁止用户粒度涨价/杀熟", BLUE),
        ("二级：非线性定价", "按数量/版本/组合自愿选择", "用户自我筛选，需防套利",
         "阶梯券、套餐、订阅、捆绑\n满减、偏好的尺码/服务打包", GREEN),
        ("三级：群体定价", "按可观测且合理的群体特征", "群体内同质、群体间可区隔",
         "新客价、学生价、平峰价\n区域价、品类价差带", ORANGE),
    ]
    for x, (title, defn, mech, ex, color) in zip(cols, blocks):
        ax.add_patch(FancyBboxPatch((x, 0.70), w, 0.24, boxstyle="round,pad=0.012,rounding_size=0.02",
                                    facecolor=color, edgecolor="none", alpha=0.95))
        ax.text(x + w / 2, 0.82, title, ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        ys = [0.61, 0.46, 0.27]
        texts = [defn, mech, ex]
        for y, t in zip(ys, texts):
            ax.add_patch(FancyBboxPatch((x, y), w, 0.145 if y != 0.27 else 0.22,
                                        boxstyle="round,pad=0.01,rounding_size=0.015",
                                        facecolor=LIGHT, edgecolor="#CBD5E1", linewidth=0.8))
            ax.text(x + w / 2, y + (0.072 if y != 0.27 else 0.11), t, ha="center", va="center",
                    fontsize=9.3, color=DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 1)
    ax.set_title("图 3-1  三级价格歧视：互联网企业应以“可解释让利 + 自愿区隔”为主", fontsize=13, fontweight="bold", color=DARK, pad=12)
    ax.text(0.5, 0.03, "合规底线：同 SKU 同时空基准价一致；差异化通过公开规则与可解释权益实现。", ha="center", fontsize=9, color=GRAY)
    save(fig, "fig3_1_price_discrimination_3degrees.png")


def waterfall(ax, labels, amounts, title, color_pos=TEAL, color_neg=RED, color_total=BLUE):
    """labels 与 amounts 等长；首项为起始总量，中间为增量，末项为最终总量。"""
    assert len(labels) == len(amounts)
    start = float(amounts[0])
    running = start
    bottoms, heights, colors, texts = [0.0], [start], [color_total], [f"{start:.0f}"]
    for i in range(1, len(amounts) - 1):
        d = float(amounts[i])
        bottoms.append(min(running, running + d))
        heights.append(abs(d))
        colors.append(color_pos if d >= 0 else color_neg)
        texts.append(f"{d:+.0f}")
        running += d
    bottoms.append(0.0)
    heights.append(running)
    colors.append(ORANGE)
    texts.append(f"{running:.0f}")
    for i, (h, b, c, t) in enumerate(zip(heights, bottoms, colors, texts)):
        ax.bar(i, h, bottom=b, color=c, width=0.58, alpha=0.92)
        ax.text(i, b + h + 12, t, ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=DARK)
        ax.text(i, -35, labels[i], ha="center", va="top", fontsize=8.6, color=DARK)
    ax.set_xticks([])
    ax.set_ylim(-110, max(start * 1.25, 1050))
    ax.set_title(title, fontsize=11.2, fontweight="bold", color=DARK, pad=10)
    clean_ax(ax)


def fig3_2() -> None:
    """图3-2：双边价格瀑布（买家实付 vs 卖家到手）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    waterfall(
        ax1,
        ["挂牌价", "会员折扣", "平台券", "买家实付\nPocket Price"],
        [899, -30, -80, 789],
        "买家侧：挂牌价 → 实付口袋价",
    )
    waterfall(
        ax2,
        ["买家实付", "平台佣金\n8%", "履约/鉴别成本", "卖家到手\nTake-home"],
        [789, -63, -35, 691],
        "卖家侧：成交额 → 到手收入",
    )
    fig.suptitle("图 3-2  价格瀑布与双侧漏损：只盯 GMV 会掩盖补贴、佣金与履约的真实穿透", fontsize=13, fontweight="bold", color=DARK, y=1.02)
    fig.text(0.5, -0.02, "平台现金贡献 = 佣金 63 − 履约 35 = 28 元；需与补贴成本合并核算净增量毛利。", ha="center", fontsize=9, color=GRAY)
    fig.tight_layout()
    save(fig, "fig3_2_two_sided_price_waterfall.png")


def fig3_3() -> None:
    """图3-3：生命周期 × 围栏/权益矩阵。"""
    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    ax.axis("off")
    cols = [0.02, 0.22, 0.42, 0.62, 0.82]
    w = 0.17
    headers = ["生命周期", "核心目标", "围栏/区隔", "权益工具", "主指标"]
    for x, h in zip(cols, headers):
        ax.add_patch(FancyBboxPatch((x, 0.86), w, 0.10, boxstyle="round,pad=0.01,rounding_size=0.015",
                                    facecolor=DARK, edgecolor="none"))
        ax.text(x + w / 2, 0.91, h, ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
    rows = [
        ("拉新", "降低首次尝试门槛", "新客/首单", "首单券/新人包", "增量首单/激活率"),
        ("促活", "提升频率与场景覆盖", "平峰/品类/任务", "随单立减/多单任务", "增量频次/GMV"),
        ("忠诚", "锁定高价值关系", "会员/周期", "会员权益/券包", "LTV/复购率"),
        ("沉默", "低成本唤醒", "沉默天数/偏好", "定向召回券", "增量召回率"),
        ("流失", "挽留与归因复盘", "流失风险分层", "大额召回/问卷", "增量回流/ROI"),
    ]
    for r, row in enumerate(rows):
        y = 0.72 - r * 0.14
        for c, val in enumerate(row):
            bg = LIGHT if r % 2 == 0 else "white"
            ax.add_patch(FancyBboxPatch((cols[c], y), w, 0.12, boxstyle="round,pad=0.008,rounding_size=0.01",
                                        facecolor=bg, edgecolor="#CBD5E1", linewidth=0.7))
            ax.text(cols[c] + w / 2, y + 0.06, val, ha="center", va="center", fontsize=8.9, color=DARK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 1)
    ax.set_title("图 3-3  生命周期 × 围栏 × 权益：差异化的落点是“可解释的让利结构”", fontsize=12.8, fontweight="bold", color=DARK, pad=12)
    ax.text(0.5, 0.015, "所有人群/权益必须由随机空白桶验证增量；不得按用户粒度上调基准价。", ha="center", fontsize=9, color=GRAY)
    save(fig, "fig3_3_segmentation_fencing_matrix.png")


def main() -> None:
    fig1_1()
    fig1_2()
    fig2_1()
    fig2_2()
    fig2_3()
    fig2_4()
    fig3_1()
    fig3_2()
    fig3_3()
    # 简单验收：文件非空、数量正确
    assert len(SAVE_LIST) == 9
    for name in SAVE_LIST:
        p = os.path.join(OUT, name)
        assert os.path.getsize(p) > 20_000, f"图片过小或为空: {name}"
    print(f"[OK] 第 1–3 章配图生成完成，共 {len(SAVE_LIST)} 张，字体={FONT}")


if __name__ == "__main__":
    main()
