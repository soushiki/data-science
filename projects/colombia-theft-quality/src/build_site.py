"""Stage 6: inline the report data into site/template.html -> docs/colombia-theft-quality/index.html."""
from __future__ import annotations

import json
import os
from pathlib import Path

from src.config import QUALITY_REPORT, REPORTS

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "site" / "template.html"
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


def build() -> Path:
    rep = json.loads(QUALITY_REPORT.read_text(encoding="utf-8"))
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(page_data(rep), separators=(",", ":"), ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
