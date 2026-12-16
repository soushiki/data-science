"""Render site/og-card.html to docs/colombia-theft-quality/og-image.png (1200x627 link preview).

Needs Playwright with installed Chrome:  python -m src.render_og
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "site" / "og-card.html"
OUT = ROOT.parents[1] / "docs" / "colombia-theft-quality" / "og-image.png"


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1200, "height": 627})
        page.goto(CARD.as_uri(), wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=str(OUT), clip={"x": 0, "y": 0, "width": 1200, "height": 627})
        browser.close()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
