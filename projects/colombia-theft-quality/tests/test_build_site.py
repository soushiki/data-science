import re

import pytest

from src import build_site


def test_build_writes_every_section_into_the_html(tmp_path, monkeypatch):
    monkeypatch.setattr(build_site, "OUT", tmp_path / "index.html")
    html = build_site.build().read_text(encoding="utf-8")
    assert 'id="render"' not in html and "__DATA__" not in html and "const D" not in html
    assert "function setLang" in html
    assert not re.findall(r'<(\w+)[^>]*\sid="[^"]+"[^>]*></\1>', html)


def test_prerender_rejects_other_dom_use():
    for code in ("document.querySelectorAll('a')",
                 "document.getElementById('a').setAttribute('x', 'y')",
                 "document.getElementById('a').className = 'x'"):
        with pytest.raises(RuntimeError, match="prerender"):
            build_site.prerender(code, {})


@pytest.mark.parametrize("template", [
    "<p></p>",                              # id missing
    '<p id="a"></p><p id="a"></p>',         # id twice
    '<p id="a">text</p>',                   # not empty
    '<p id="a"></p><p id="b"></p>',         # b stays empty
])
def test_fill_rejects_a_template_that_does_not_match(template):
    with pytest.raises(ValueError):
        build_site.fill(template, {"a": "x"})
