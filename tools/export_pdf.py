"""将书籍 Markdown 渲染为打印友好的 PDF（A4，中文字体，MathJax 公式，内嵌图片）。

运行：python3.12 tools/export_pdf.py
依赖：markdown, playwright（Chromium 已安装）
"""

from __future__ import annotations

import base64
import mimetypes
import os
import re
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "互联网营销定价算法：从定价策略到智能决策.md"
OUT_HTML = BASE / "tools" / "print_build.html"
OUT_PDF = BASE / "互联网营销定价算法：从定价策略到智能决策.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
@page :first { margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }

.cover {
  width: 210mm; height: 296mm; padding: 34mm 26mm 26mm 26mm;
  display: flex; flex-direction: column; background: #ffffff;
  break-after: page; page-break-after: always;
}
.cover-rule { width: 24mm; height: 2.5pt; background: #1f5c99; margin-bottom: 12mm; }
.cover-kicker { font-size: 10pt; letter-spacing: 1.6pt; color: #1f5c99; font-weight: 700; }
.cover-title {
  font-size: 29pt; line-height: 1.35; color: #14324f; font-weight: 700;
  margin: 8mm 0 6mm 0; text-align: left;
}
.cover-subtitle { font-size: 11.5pt; line-height: 1.6; color: #475569; margin: 0; max-width: 130mm; }
.cover-spacer { flex: 1; }
.cover-meta {
  border-top: 0.6pt solid #cbd5e1; padding-top: 7mm;
  font-size: 11pt; line-height: 1.8; color: #1f2937;
}
.cover-meta .cover-contact { color: #475569; font-size: 10pt; }
.cover-foot { margin-top: 10mm; font-size: 8.5pt; color: #94a3b8; letter-spacing: 0.4pt; }

body {
  font-family: "Arial Unicode MS", "Hiragino Sans GB", "Songti SC", sans-serif;
  font-size: 10.2pt; line-height: 1.58; color: #1f2937;
}
h1, h2, h3, h4 { color: #14324f; font-weight: 700; line-height: 1.28; }
h1 {
  font-size: 24pt; margin: 0 0 14pt 0; text-align: center;
  padding: 26mm 8mm 6mm 8mm; border-bottom: 2pt solid #1f5c99;
}
h1 + blockquote { background: #f1f6fb; padding: 10pt 14pt; margin: 0 0 18pt 0; border-left: 3pt solid #1f5c99; }
h2 {
  font-size: 16pt; margin: 0 0 12pt 0; padding: 8pt 10pt;
  background: #1f5c99; color: #ffffff; border-radius: 3pt;
  break-before: page; page-break-before: always;
}
h3 { font-size: 12.4pt; margin: 16pt 0 7pt 0; border-left: 3pt solid #1b9aaa; padding-left: 7pt; }
h4 { font-size: 11pt; margin: 12pt 0 6pt 0; }
p { margin: 0 0 7pt 0; text-align: justify; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #f8fafc; border-left: 2pt solid #94a3b8; color: #334155; }
ul, ol { margin: 6pt 0 8pt 0; padding-left: 18pt; }
li { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 9pt 0 12pt 0; font-size: 8.8pt; break-inside: avoid; }
th, td { border: 0.6pt solid #cbd5e1; padding: 4pt 5pt; vertical-align: top; text-align: left; }
th { background: #e8f0f8; color: #14324f; font-weight: 700; }
tr:nth-child(even) td { background: #fafcfe; }
code { font-family: "Menlo", "Courier New", monospace; font-size: 8.5pt; background: #f1f5f9; padding: 0.5pt 2pt; border-radius: 2pt; }
pre { background: #f1f5f9; border: 0.6pt solid #cbd5e1; padding: 7pt 9pt; font-size: 8.2pt; line-height: 1.36; white-space: pre-wrap; word-break: break-all; break-inside: avoid; }
pre code { background: none; padding: 0; }
img { display: block; max-width: 100%; height: auto; margin: 10pt auto; break-inside: avoid; }
.math-display { margin: 8pt 0 10pt 0; text-align: center; break-inside: avoid; }
hr { border: none; border-top: 0.6pt solid #cbd5e1; margin: 14pt 0; }
a { color: #1f5c99; text-decoration: none; }
strong { color: #0f172a; }
"""

MATH_SCRIPT = """
<script>
window.MathJax = {
  tex: {
    inlineMath: [['\\\\(', '\\\\)']],
    displayMath: [['\\\\[', '\\\\]']],
    processEscapes: true
  },
  svg: { fontCache: 'global' }
};
</script>
<script id="MathJax-script" src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
"""


def protect_math(md: str) -> tuple[str, dict[str, str]]:
    """把 LaTeX 公式块替换为占位符，避免 Markdown 转义反斜杠。"""
    store: dict[str, str] = {}

    def repl_display(m):
        key = f"@@MATHDISPLAY{len(store)}@@"
        store[key] = m.group(1).strip()
        return key

    out = re.sub(r"\\\[(.*?)\\\]", repl_display, md, flags=re.S)

    def repl_inline(m):
        key = f"@@MATHINLINE{len(store)}@@"
        store[key] = m.group(1).strip()
        return key

    out = re.sub(r"\\\((.*?)\\\)", repl_inline, out, flags=re.S)
    return out, store


def restore_math(html: str, store: dict[str, str]) -> str:
    for key, tex in store.items():
        if key.startswith("@@MATHDISPLAY"):
            block = '<div class="math-display">' + "\\" + "[" + tex + "\\" + "]" + "</div>"
        else:
            block = "\\" + "(" + tex + "\\" + ")"
        html = html.replace(key, block)
    return html


def embed_images(html: str) -> str:
    def repl(m):
        src = m.group(1)
        if src.startswith("data:"):
            return m.group(0)
        p = BASE / src
        if not p.exists():
            return m.group(0)
        mime = mimetypes.guess_type(str(p))[0] or "image/png"
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{data}"'

    return re.sub(r'src="([^"]+)"', repl, html)


COVER_HTML = """
<section class="cover">
  <div class="cover-rule"></div>
  <div class="cover-kicker">互联网营销 · 定价算法 · 系统讲义</div>
  <h1 class="cover-title">互联网营销定价算法<br>从定价策略到智能决策</h1>
  <p class="cover-subtitle">融合经典定价理论、双边市场实践与工业级因果—运筹闭环</p>
  <div class="cover-spacer"></div>
  <div class="cover-meta">
    <div>陈瑜庆 著</div>
    <div class="cover-contact">chen_yu_qin_g@163.com</div>
  </div>
  <div class="cover-foot">教学合成示例 · 原创重构讲义</div>
</section>
"""


def main() -> None:
    md = SRC.read_text(encoding="utf-8")
    protected, store = protect_math(md)
    body = markdown.markdown(
        protected,
        extensions=["tables", "fenced_code", "attr_list", "sane_lists", "toc"],
    )
    body = restore_math(body, store)
    body = embed_images(body)
    html = (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<title>互联网营销定价算法：从定价策略到智能决策</title>"
        + MATH_SCRIPT
        + f"<style>{CSS}</style></head><body>"
        + COVER_HTML
        + body
        + "</body></html>"
    )
    OUT_HTML.write_text(html, encoding="utf-8")
    print("HTML:", OUT_HTML, "bytes", OUT_HTML.stat().st_size)

    with sync_playwright() as p:
        chrome_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        exec_path = chrome_path if os.path.exists(chrome_path) else p.chromium.executable_path
        browser = p.chromium.launch(headless=True, executable_path=exec_path)
        page = browser.new_page()
        page.goto(OUT_HTML.as_uri(), wait_until="load", timeout=60_000)
        page.wait_for_function(
            "() => window.MathJax && window.MathJax.startup && window.MathJax.startup.promise",
            timeout=60_000,
        )
        page.evaluate(
            "async () => { await window.MathJax.startup.promise; if (window.MathJax.typesetPromise) await window.MathJax.typesetPromise(); }"
        )
        math_count = page.evaluate("() => document.querySelectorAll('mjx-container').length")
        img_count = page.evaluate("() => Array.from(document.images).filter(i => i.complete && i.naturalWidth > 0).length")
        print(f"MathJax rendered formulas: {math_count} | loaded images: {img_count}")
        assert math_count >= 40, "MathJax 公式渲染不足"
        assert img_count == 41, "配图加载数量不等于 41"
        page.wait_for_timeout(800)
        page.pdf(
            path=str(OUT_PDF),
            format="A4",
            print_background=True,
            display_header_footer=True,
            header_template="<div></div>",
            footer_template=(
                '<div style="width:100%;font-size:8px;color:#64748b;text-align:center;'
                'font-family:Arial Unicode MS,sans-serif;">第 <span class="pageNumber"></span> / '
                '<span class="totalPages"></span> 页</div>'
            ),
            margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
        )
        browser.close()
    print("PDF:", OUT_PDF, "bytes", OUT_PDF.stat().st_size)
    OUT_HTML.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
