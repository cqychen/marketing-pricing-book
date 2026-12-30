"""第 15 章配套样例：LLM 定价助手（事件抽取 / 文案合规 / 轻量 RAG）。

运行：python3.12 examples/04_llm_pricing_assistant.py
依赖：仅 Python 标准库；默认离线模拟模式（也可通过 OPENAI_API_KEY 接入兼容 API）。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

SYSTEM_PROMPT = (
    "你是电商定价合规助手。只输出 JSON，不要输出其他文本。"
    "字段：event_type ∈ {launch, price_drop, stockout, rumor, none}；"
    "price_hint(float or null)；sentiment ∈ {positive, neutral, negative}；"
    "compliance_verdict ∈ {pass, reject}；reason(string)。"
)
POLICY_DOCS = {
    "P-01": "禁止使用“最低价”“全网第一”“保价 forever”等绝对化或无法兑现的承诺。",
    "P-02": "禁止在灾害、极端天气或突发公共事件期间对刚需品使用涨价营销措辞。",
    "P-03": "同一 SKU 同一时刻不得对不同用户展示不同基准价；差异化仅可通过可解释的优惠券/权益实现。",
    "P-04": "促销划线价必须来自真实历史成交价，不得虚构原价。",
}
FORBIDDEN_PATTERNS = ["最低价", "全网第一", "保价", "绝对", "稳赚", "不限量"]
EVENT_KEYWORDS = {
    "launch": ["发售", "上新", "联名", "补货"],
    "price_drop": ["降价", "打折", "满减", "优惠券"],
    "stockout": ["售罄", "缺货", "断货", "抢不到"],
    "rumor": ["黄牛", "溢价", "炒价", "搬砖"],
}


@dataclass
class ExtractionResult:
    event_type: str
    price_hint: float | None
    sentiment: str
    evidence: str


def call_llm(payload: str) -> str:
    """可选：接入 OpenAI 兼容 API；无 key 时走本地规则模拟，保证出版样例零依赖可运行。"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return ""
    try:
        import urllib.request

        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        body = json.dumps(
            {
                "model": model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": payload},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
    except Exception as exc:  # 离线兜底，保证样例稳定
        print(f"[warn] 在线 LLM 调用失败，回退本地规则引擎: {exc}")
        return ""


def extract_event(text: str) -> ExtractionResult:
    """结构化抽取：价格/发售/舆情事件 → 定价特征（PIT 版本化后写入特征库）。"""
    raw = call_llm(f"从以下文本抽取定价事件，返回 JSON：{text}")
    if raw:
        parsed = json.loads(raw)
        return ExtractionResult(
            parsed.get("event_type", "none"),
            parsed.get("price_hint"),
            parsed.get("sentiment", "neutral"),
            "llm",
        )
    event_type = "none"
    for etype, kws in EVENT_KEYWORDS.items():
        if any(k in text for k in kws):
            event_type = etype
            break
    m = re.search(r"(\d+(?:\.\d+)?)\s*元", text)
    price_hint = float(m.group(1)) if m else None
    sentiment = "negative" if any(k in text for k in ["抢不到", "黄牛", "炒价"]) else "neutral"
    return ExtractionResult(event_type, price_hint, sentiment, "local-rule")


def rag_retrieve(query: str) -> list[tuple[str, str]]:
    """轻量关键词 RAG 检索（生产替换为向量库 + BM25 混合检索）。"""
    return [(pid, doc) for pid, doc in POLICY_DOCS.items() if any(k in query for k in doc[3:7])] or list(
        POLICY_DOCS.items()
    )[:2]


def compliance_check(text: str) -> tuple[str, list[str]]:
    """生成文案的合规校验层：程序硬拦截 + 政策引用，LLM 输出不得绕过。"""
    hits = [p for p in FORBIDDEN_PATTERNS if p in text]
    docs = rag_retrieve(text)
    return ("reject" if hits else "pass"), [f"{pid}: {doc}" for pid, doc in docs] + [
        f"命中违规词: {hits}" for h in hits
    ]


def generate_copy(segment: str, offer: str, forbidden: bool = False) -> str:
    """按人群生成可解释的让利文案（示例模板；生产可接 LLM + 合规校验）。"""
    if forbidden:
        return f"{segment}专属：全网最低价，限时保价！"
    return f"{segment}专属礼遇：{offer}，限时可用，规则透明。"


def main() -> None:
    texts = [
        "某联名球鞋明日 10 点发售，参考发售价 899 元，社区大量用户反馈抢不到、黄牛溢价严重。",
        "竞品同款今日降价至 199 元并叠加满减券。",
    ]
    for t in texts:
        res = extract_event(t)
        print(f"[OK] 事件抽取({res.evidence}) -> {res.event_type}, price_hint={res.price_hint}, sentiment={res.sentiment}")
        assert res.event_type in EVENT_KEYWORDS
        # 业务联动：舆情/黄牛风险上升时收紧补贴围栏（演示）
        arbitrage_risk = 0.8 if res.event_type == "rumor" or res.sentiment == "negative" else 0.2
        print(f"     策略联动 -> arbitrage_risk={arbitrage_risk:.2f}, 补贴围栏={'收紧' if arbitrage_risk > 0.5 else '常规'}")

    good = generate_copy("价格敏感新客", "满 300 减 30")
    bad = generate_copy("价格敏感新客", "满 300 减 30", forbidden=True)
    verdict_good, refs_good = compliance_check(good)
    verdict_bad, refs_bad = compliance_check(bad)
    print(f"[OK] 合规文案: {verdict_good} | {good}")
    print(f"[OK] 违规文案: {verdict_bad} | {bad} | {refs_bad[-1]}")
    assert verdict_good == "pass" and verdict_bad == "reject"
    assert any("P-01" in r for r in refs_bad)
    print("[OK] LLM 定价助手链路（抽取→策略联动→RAG 合规校验）全部通过")


if __name__ == "__main__":
    main()
