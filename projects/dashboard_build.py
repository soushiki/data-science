"""Shared page build for the three dashboards: prerender the script's output into the empty and data-v elements."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

PRERENDER = Path(__file__).resolve().with_name("dashboard_prerender.mjs")
SCRIPT = re.compile(r"<script>(?:(?!</script>).)*?const D =", re.DOTALL)


def prerender(html: str) -> dict[str, dict[str, dict]]:
    """Run the page's script in Node. Returns {boxes: {element id: {en, es, ratio}}, values: {data-v name: {en, es}}}."""
    try:
        run = subprocess.run(["node", str(PRERENDER)], input=json.dumps({"html": html}),
                             capture_output=True, encoding="utf-8")
    except FileNotFoundError:
        raise RuntimeError("prerender: Node.js is needed to build the page, but 'node' is not on PATH") from None
    if run.returncode:
        raise RuntimeError(f"prerender failed (node exit {run.returncode}):\n{run.stderr}")
    return json.loads(run.stdout)


def _both(tag: str, en: str, es: str) -> str:
    return "".join(f'<{tag} data-l="{lang}" class="pre">{inner}</{tag}>' for lang, inner in (("en", en), ("es", es)))


def fill(html: str, rendered: dict[str, dict[str, dict]]) -> str:
    """Put text in both languages, or the chart size, into the empty element with each id, and each data-v value."""
    script = SCRIPT.search(html)
    if not script:
        raise ValueError('no <script> with "const D =" in the template')
    body, rest = html[:script.start()], html[script.start():]
    for key, item in rendered["boxes"].items():
        empty = re.compile(rf'<(\w+)([^>]*\sid="{re.escape(key)}"[^>]*)></\1>')
        found = list(empty.finditer(body))
        if len(found) != 1:
            raise ValueError(f'id="{key}" matches {len(found)} empty elements, expected one')
        tag, attrs = found[0][1], found[0][2]
        ratio, inner = item["ratio"], ""
        if isinstance(ratio, str):
            if "style=" in attrs:
                raise ValueError(f'chart host id="{key}" already has a style attribute')
            attrs += f' data-pre style="aspect-ratio:{ratio}"'
        else:
            attrs += " data-pre"
            if ratio:  # the two languages draw different sizes
                item = {lang: f'<div style="aspect-ratio:{r}"></div>' for lang, r in ratio.items()}
            inner = _both("span" if tag == "p" else "div", item["en"], item["es"])
        body = f"{body[:found[0].start()]}<{tag}{attrs}>{inner}</{tag}>{body[found[0].end():]}"
    left = [m[2] for m in re.finditer(r'<(\w+)[^>]*\sid="([^"]+)"[^>]*></\1>', body) if m[2] != "tip" and "data-pre" not in m[0]]
    if left:
        raise ValueError(f"elements left empty by the render script: {', '.join(left)}")
    body = _fill_values(body, rendered["values"])
    return body + rest


def _fill_values(body: str, values: dict[str, dict[str, str]]) -> str:
    """Put each value into every empty element with its data-v name."""
    missing = set(re.findall(r'\sdata-v="([^"]*)"', body)) - set(values)
    if missing:
        raise ValueError(f"data-v elements with no value: {', '.join(sorted(missing))}")
    for name, item in values.items():
        empty = re.compile(rf'(<(\w+)[^>]*\sdata-v="{re.escape(name)}"[^>]*>)(</\2>)')
        en, es = item["en"], item["es"]
        text = en if en == es else _both("span", en, es)
        body, count = empty.subn(lambda m: m[1] + text + m[3], body)
        if not count:
            raise ValueError(f'data-v="{name}" matches no empty element')
    left = [m[2] for m in re.finditer(r'<(\w+)[^>]*\sdata-v="([^"]*)"[^>]*></\1>', body)]
    if left:
        raise ValueError(f"data-v elements left empty: {', '.join(left)}")
    return body


def render_page(html: str) -> str:
    """html: the template with the data already inlined."""
    return fill(html, prerender(html))
