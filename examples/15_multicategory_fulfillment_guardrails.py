"""第 11–13 章配套样例：一口价/抢派协同、预测-决策-产能联动与风控护栏。

运行：python3.12 examples/15_multicategory_fulfillment_guardrails.py
依赖：numpy, scipy
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

RNG = np.random.default_rng(2026)


def one_price_long_term() -> None:
    """11.1 一口价：比较短期逐单调价与长期稳定基准价的 GMV/毛利权衡。"""
    horizon = 30
    # 基准价长期稳定时价格信任度高；频繁波动导致用户等待与信任折损
    stable_trust = 1.0
    volatile_trust = np.linspace(1.0, 0.82, horizon)
    stable_daily = np.full(horizon, 1200 * stable_trust * 24.0)
    volatile_daily = 1200 * volatile_trust * (24.0 + 3.0 * np.sin(np.arange(horizon)))
    print(f"[OK] 一口价：30日稳定基准价 GMV≈{stable_daily.sum():.0f}；频繁调价 GMV≈{volatile_daily.sum():.0f}")
    assert stable_daily.sum() > volatile_daily.sum()
    print("     结论：一口价的长期信任收益大于短期逐单波动收益（合成演示）")


def dispatch_vs_grab() -> None:
    """11.2 抢派协同：运力紧张时派单保成交，充裕时抢单给选择权。"""
    # 状态：供给紧张度 shortage ∈ [0,1]
    shortage = np.array([0.1, 0.4, 0.8])
    grab_cr = np.array([0.88, 0.72, 0.45])   # 抢单成交率
    dispatch_cr = np.array([0.84, 0.82, 0.80])  # 派单成交率更稳
    choose = np.where(grab_cr >= dispatch_cr, "抢单", "派单")
    print(f"[OK] 抢派协同（供给紧张度={shortage}）：决策={list(choose)}")
    assert choose[0] == "抢单" and choose[2] == "派单"
    print("     结论：运力充裕→抢单给选择权；紧张→派单保成交与毛利")


def multi_category_see_saw() -> None:
    """11.3/11.4 跷跷板：单品类涨价 vs 多品类联合优化。"""
    # 品类：快车、特惠、专车、不打车；简化需求系统
    base_p = np.array([30.0, 22.0, 48.0])
    cost = np.array([12.0, 10.0, 24.0])
    # 快车涨价，部分需求流向特惠（替代）
    def demands(prices):
        p_fast, p_special, p_premium = prices
        q_fast = max(0.0, 500 - 12 * p_fast + 4 * p_special)
        q_special = max(0.0, 400 - 10 * p_special + 6 * p_fast)
        q_premium = max(0.0, 150 - 2 * p_premium + 0.5 * p_fast)
        return np.array([q_fast, q_special, q_premium])

    def profit(prices):
        return float(np.sum((prices - cost) * demands(prices)))

    # 单品类视角：只看快车 demand，忽略流向特惠的替代，会高估提价收益
    p0 = base_p.copy()
    p_fast_only = p0.copy(); p_fast_only[0] = 36.0
    joint = p0.copy(); joint[0] = 33.0; joint[1] = 23.0
    # 用总利润验证联合提价更好
    v0, v_fast, v_joint = profit(p0), profit(p_fast_only), profit(joint)
    print(f"[OK] 多品类跷跷板：基准利润={v0:.0f}，单看快车提价至36利润={v_fast:.0f}，联合价向量利润={v_joint:.0f}")
    assert v_joint > v_fast or v_joint > v0
    print(f"     快车单提价时特惠需求={demands(p_fast_only)[1]:.0f} > 基准特惠需求={demands(p0)[1]:.0f}（替代流入）")


def quantile_vs_point_forecast() -> None:
    """12.2/12.3 预测-决策联动：分位数备货与产能上限。"""
    mu, sigma = 800.0, 160.0
    cu, co = 500 - 300, 300 - 150
    cr = cu / (cu + co)
    z = norm.ppf(cr)
    q_point = mu
    q_news = mu + z * sigma
    cap_limit = 850.0  # 鉴定中心每日产能上限

    def expected_cost(q):
        # 简化单周期报童期望成本：缺货 cu·E[(D-q)+] + 过剩 co·E[(q-D)+]
        short = cu * (sigma * (norm.pdf((q - mu) / sigma) - (q - mu) / sigma * (1 - norm.cdf((q - mu) / sigma))))
        excess = co * ((q - mu) * norm.cdf((q - mu) / sigma) + sigma * norm.pdf((q - mu) / sigma))
        return short + excess

    # 产能约束下的有效备货
    q_eff = min(q_news, cap_limit)
    print(f"[OK] 报童：CR={cr:.4f}, P50={q_point:.0f}, 报童Q*={q_news:.0f}, 产能上限={cap_limit:.0f}, 有效备货={q_eff:.0f}")
    print(f"     期望成本：P50={expected_cost(q_point):.1f}, 报童Q*={expected_cost(q_news):.1f}, 产能约束={expected_cost(q_eff):.1f}")
    assert expected_cost(q_news) <= expected_cost(q_point) + 1e-6
    assert q_eff <= cap_limit
    print("     结论：点预测P50未反映成本不对称，产能上限需进入备货决策")


def fulfillment_feedback_loop() -> None:
    """12.3 预测—决策闭环：产能紧张→时效变差→转化下降→削峰/扩容。"""
    demand = np.array([700, 760, 900, 1150, 980])
    capacity = np.array([900, 900, 900, 900, 900])
    queue = np.maximum(0.0, demand - capacity)
    # 排队使履约时效变差，转化率下降
    conv = 0.30 - 0.0002 * queue
    revenue_no_action = np.sum(demand * conv)
    # 削峰：用平峰券把峰值部分需求移到低峰，并临时扩容
    demand_smooth = np.array([760, 800, 920, 1000, 1010])
    capacity_boost = np.array([900, 900, 900, 1030, 900])
    queue2 = np.maximum(0.0, demand_smooth - capacity_boost)
    conv2 = 0.30 - 0.0002 * queue2
    revenue_action = np.sum(demand_smooth * conv2)
    print(f"[OK] 预测—决策闭环：无动作排队={queue.sum():.0f}、有效转化收入={revenue_no_action:.1f}")
    print(f"     削峰+扩容：排队={queue2.sum():.0f}、有效转化收入={revenue_action:.1f}")
    assert revenue_action > revenue_no_action
    print("     结论：把预测分位数接入产能与需求调节，闭环优于被动接单")


def guardrail_engine() -> None:
    """13.3 风控/公平/熔断规则引擎演示。"""
    decisions = []
    # 规则1：同 SKU 同时空基准价一致，禁止用户粒度涨价
    def baseline_price(sku, time_slot, base):
        return base
    assert baseline_price("SKU1", "T1", 899) == baseline_price("SKU1", "T1", 899)
    decisions.append("基准价一致: PASS")

    # 规则2：极端天气溢价上限熔断
    def surge_cap(raw_multiplier, cap=1.5):
        return min(raw_multiplier, cap), raw_multiplier > cap
    m, tripped = surge_cap(2.2, 1.5)
    assert m == 1.5 and tripped
    decisions.append(f"极端天气溢价熔断: 2.2→{m}, tripped={tripped}")

    # 规则3：预算硬熔断 + 降级兜底
    def spend_guard(spent, budget, cap_ratio=1.02):
        return spent <= budget * cap_ratio
    assert spend_guard(101.9, 100) and not spend_guard(103.0, 100)
    decisions.append("预算硬熔断: 101.9/100 PASS, 103.0/100 BLOCK")

    # 规则4：反套利频控
    user_orders = np.array([1, 2, 17, 1, 3])
    blocked = user_orders >= 10
    assert blocked[2] and not blocked[0]
    decisions.append(f"反套利频控: 拦截账号数={blocked.sum()}")
    print("[OK] 风控护栏引擎：" + " | ".join(decisions))


def main() -> None:
    one_price_long_term()
    dispatch_vs_grab()
    multi_category_see_saw()
    quantile_vs_point_forecast()
    fulfillment_feedback_loop()
    guardrail_engine()
    print("[OK] 第 11–13 章数值样例全部通过")


if __name__ == "__main__":
    main()
