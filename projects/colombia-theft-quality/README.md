# How much of Colombia's police theft data can you use as-is?

A reproducible pipeline over Colombia's three national theft datasets (Policía Nacional, datos.gov.co). It downloads them, maps them to one schema, validates every row with pandera, and writes the clean rows, the rejected rows and the reasons to a database (SQLite by default, Postgres in CI). The EN/ES dashboard is at <https://soushiki.github.io/data-science/colombia-theft-quality/>.

## Run

```
python -m venv .venv            # Python 3.15 on this PC; pandera 0.36 installs and imports there
.venv/Scripts/pip install -r requirements.txt
python run_all.py               # fetch -> standardize -> validate -> load -> report -> site
python run_all.py --refresh     # download again
python -m pytest                # tests on tests/fixtures (no network)
```

`DATABASE_URL` selects the database (see `.env.example`). Empty means `data/processed/hurtos.sqlite`. Postgres needs `pip install -r requirements-ci.txt`.

## Stages

1. `src/fetch_data.py`: 4 datasets to `data/raw/<id>.csv` plus `manifest.json` (id, URL, UTC time, bytes, rows, sha256).
2. `src/standardize.py`: chunked `dtype=str` reads, label maps, nothing dropped.
3. `src/validate.py`: pandera schema, reject rules R1-R6, flag rules F1-F5. Rule text: `src/rules.py`.
4. `src/db.py`: SQLAlchemy Core, tables `hurtos`, `rechazos`, `reglas`, `ejecuciones`; dropped and recreated each run.
5. `src/report.py`: `reports/quality_report.json` (dashboard data) and `reports/REJECTED.md`.
6. `src/build_site.py`: renders the report data into `site/template.html` at build time (needs Node.js on PATH) and writes `docs/colombia-theft-quality/index.html`.

After every run the check read = kept + rejected must hold for each source, or the run stops.

## Speed

Measured on this PC (SQLite, 1,346,224 rows, download excluded): standardize 6 s + validate 7 s + load 25 s = **about 38 s** (target: under 4 minutes). The first download takes several minutes because the server builds the file on request.

## Data

| id | content | rows |
|---|---|---:|
| `9vha-vh9n` | motorcycles + vehicles | 668,251 |
| `6sqw-8cg5` | homes + businesses | 633,804 |
| `d4fr-sbn2` | livestock + financial entities + road piracy | 44,169 |
| `gdxc-w37w` | DANE DIVIPOLA (reference) | 1,122 |

Public data, no names. The report holds only totals by rule, source, year and department; rejected-row examples show `fuente`, `fila_origen`, `columna` and `valor` only.
