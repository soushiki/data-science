"""Run the whole pipeline on tests/fixtures into a temporary folder (SQLite, or the database in
DATABASE_URL, which is Postgres in CI). Needs the fixtures from tests/build_fixtures.py."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import sqlalchemy as sa

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SOURCES = ["9vha-vh9n", "6sqw-8cg5", "d4fr-sbn2"]
HAND_MADE = {  # fila_origen in 9vha-vh9n.csv -> rules that must reject it (see fixtures/README.md)
    2001: {"R1"}, 2002: {"R1"}, 2003: {"R2"}, 2004: {"R3"}, 2005: {"R3"},
    2006: {"R4"}, 2007: {"R4"}, 2008: {"R5"}, 2009: {"R6"}, 2010: {"R6"}}


def run_pipeline(tmp_path: Path, db_url: str) -> None:
    env = {**os.environ, "THEFT_RAW_DIR": str(FIXTURES), "THEFT_PROCESSED_DIR": str(tmp_path / "processed"),
           "THEFT_REPORTS_DIR": str(tmp_path / "reports"), "DATABASE_URL": db_url}
    r = subprocess.run([sys.executable, str(ROOT / "run_all.py"), "--skip-fetch"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def counts(engine) -> dict:
    with engine.connect() as c:
        out = {"hurtos": c.execute(sa.text("SELECT COUNT(*) FROM hurtos")).scalar(),
               "rechazos": c.execute(sa.text("SELECT COUNT(*) FROM rechazos")).scalar(),
               "reglas": c.execute(sa.text("SELECT COUNT(*) FROM reglas")).scalar()}
        for s in SOURCES:
            out[s] = c.execute(sa.text("SELECT COUNT(*) FROM hurtos WHERE fuente = :s"), {"s": s}).scalar()
    return out


@pytest.mark.skipif(not (FIXTURES / "9vha-vh9n.csv").exists(), reason="fixtures not built")
def test_pipeline_on_fixtures_twice(tmp_path):
    url = os.environ.get("DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.sqlite').as_posix()}"
    engine = sa.create_engine(url)

    run_pipeline(tmp_path, url)
    first = counts(engine)
    state = json.loads((tmp_path / "processed" / "run_state.json").read_text("utf-8"))
    for s in SOURCES:
        st = state["sources"][s]
        assert st["read"] == st["kept"] + st["rejected"]          # read = kept + rejected
        assert st["read"] == (2010 if s == "9vha-vh9n" else 2000)
        assert first[s] == st["kept"]
    assert first["reglas"] == 11 and first["hurtos"] > 5000

    with engine.connect() as c:
        rows = c.execute(sa.text("SELECT fila_origen, regla FROM rechazos WHERE fuente = '9vha-vh9n' "
                                 "AND fila_origen > 2000")).fetchall()
        got = {}
        for fila, regla in rows:
            got.setdefault(fila, set()).add(regla)
        assert {f: r for f, r in got.items() if f in HAND_MADE} == HAND_MADE
        assert c.execute(sa.text("SELECT COUNT(*) FROM ejecuciones")).scalar() == 1

    report = json.loads((tmp_path / "reports" / "quality_report.json").read_text("utf-8"))
    assert report["totals"]["read"] == report["totals"]["kept"] + report["totals"]["rejected"]
    assert "usable_pct" in report["totals"] and report["totals"]["usable"] <= report["totals"]["kept"]
    nm = report["name_mismatch"]["kinds"]
    assert sum(k["rows"] for k in nm.values()) == report["flags"]["F4"]["total"]
    assert "valor" in report["examples"]["R1"][0] and "fecha_hecho" not in report["examples"]["R1"][0]

    run_pipeline(tmp_path, url)                                    # idempotent: same counts
    assert counts(engine) == first
    with engine.connect() as c:
        assert c.execute(sa.text("SELECT COUNT(*) FROM ejecuciones")).scalar() == 1
