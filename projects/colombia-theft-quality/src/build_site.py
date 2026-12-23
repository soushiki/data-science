"""Stage 6: inline the report data into site/template.html -> docs/colombia-theft-quality/index.html."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from src.config import QUALITY_REPORT, REPORTS

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "site" / "template.html"
PRERENDER = ROOT / "site" / "prerender.mjs"
RENDER = re.compile(r'<script id="render">(.*?)</script>\n', re.DOTALL)
# GitHub Pages serves the repo-level docs/ folder. When the reports folder is moved (the tests do
# this with THEFT_REPORTS_DIR), the page goes next to the report so a test never overwrites docs/.
if os.environ.get("THEFT_REPORTS_DIR"):
    OUT = REPORTS / "site" / "index.html"
else:
    OUT = ROOT.parents[1] / "docs" / ROOT.name / "index.html"


def page_data(rep: dict) -> dict:
    """Only the keys the page uses. No source row numbers."""
    return {
        "totals": rep["totals"],
        "per_source": rep["per_source"],
        "window": rep["window"],
        "rejected_by_rule": {r: {"total": v["total"]} for r, v in rep["rejected_by_rule"].items()},
        "rules": {r: {"name_en": v["name_en"], "name_es": v["name_es"]} for r, v in rep["rules"].items()},
        "examples": [{k: e[k] for k in ("fuente", "columna", "valor")}
                     for rows in rep["examples"].values() for e in rows],
        "flags": {r: {"column": v["column"], "total": v["total"],
                      "per_source": {s: {"pct_of_kept": d["pct_of_kept"]} for s, d in v["per_source"].items()}}
                  for r, v in rep["flags"].items()},
        "series": rep["series"],
        "map_changes": rep["map_changes"]["total"],
        "name_mismatch": rep["name_mismatch"],
        "notes": rep["notes"],
        "manifest": [{"id": m["id"], "name": m["name"], "rows": m["rows"],
                      "date": m["downloaded_at_utc"][:10]} for m in rep["manifest"]],
        "run_seconds": rep["run_seconds"],
        "pandera_version": rep["pandera_version"],
    }


def prerender(code: str, data: dict) -> dict[str, str]:
    """Run the render script in Node. Returns {element id: inner HTML}."""
    try:
        run = subprocess.run(["node", str(PRERENDER)], input=json.dumps({"code": code, "data": data}),
                             capture_output=True, encoding="utf-8")
    except FileNotFoundError:
        raise RuntimeError("prerender: Node.js is needed to build the page, but 'node' is not on PATH") from None
    if run.returncode:
        raise RuntimeError(f"prerender failed (node exit {run.returncode}):\n{run.stderr}")
    return json.loads(run.stdout)


def fill(html: str, rendered: dict[str, str]) -> str:
    """Put each rendered string into the empty element with that id."""
    for key, inner in rendered.items():
        attr = f'id="{key}"'
        found = len(re.findall(rf"\s{re.escape(attr)}", html))
        if found != 1:
            raise ValueError(f"{attr} found {found} times in the template, expected once")
        empty = re.compile(rf"(<(\w+)[^>]*\s{re.escape(attr)}[^>]*>)(</\2>)")
        if not empty.search(html):
            raise ValueError(f"the element with {attr} is not empty in the template")
        html = empty.sub(lambda m: m[1] + inner + m[3], html)
    left = [m[2] for m in re.finditer(r'<(\w+)[^>]*\sid="([^"]+)"[^>]*></\1>', html)]
    if left:
        raise ValueError(f"elements left empty by the render script: {', '.join(left)}")
    return html


def build() -> Path:
    rep = json.loads(QUALITY_REPORT.read_text(encoding="utf-8"))
    template = TEMPLATE.read_text(encoding="utf-8")
    scripts = RENDER.findall(template)
    if len(scripts) != 1:
        raise ValueError(f'expected one <script id="render"> in the template, found {len(scripts)}')
    html = fill(RENDER.sub("", template), prerender(scripts[0], page_data(rep)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
