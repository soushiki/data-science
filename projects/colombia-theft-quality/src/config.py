"""Shared paths and constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The three directories can be moved with environment variables (the tests use this to run
# the whole pipeline on tests/fixtures into a temporary folder).
RAW_DIR = Path(os.environ.get("THEFT_RAW_DIR") or ROOT / "data" / "raw")
PROCESSED = Path(os.environ.get("THEFT_PROCESSED_DIR") or ROOT / "data" / "processed")
MANIFEST = RAW_DIR / "manifest.json"
STATE = PROCESSED / "run_state.json"
REPORTS = Path(os.environ.get("THEFT_REPORTS_DIR") or ROOT / "reports")
QUALITY_REPORT = REPORTS / "quality_report.json"
REJECTED_MD = REPORTS / "REJECTED.md"

DEFAULT_DB_URL = f"sqlite:///{(PROCESSED / 'hurtos.sqlite').as_posix()}"


def database_url() -> str:
    """DATABASE_URL from the environment; empty value falls back to local SQLite."""
    return os.environ.get("DATABASE_URL") or DEFAULT_DB_URL


# Publisher window (brief section 2)
DATE_MIN = "2010-01-01"
DATE_MAX = "2026-10-31"
PARTIAL_YEAR = 2026

DIVIPOLA_ID = "gdxc-w37w"
SOURCES = {
    "9vha-vh9n": "Hurto motocicletas + automotores",
    "6sqw-8cg5": "Hurto residencias + entidades comerciales",
    "d4fr-sbn2": "Hurto abigeato + entidades financieras + piratería terrestre",
}
DATASETS = {**SOURCES, DIVIPOLA_ID: "DANE DIVIPOLA municipios"}
SOURCE_COLUMNS = ["departamento", "municipio", "codigo_dane", "armas_medios",
                  "fecha_hecho", "genero", "grupo_etario", "tipo_de_hurto", "cantidad"]

CHUNK = 200_000
BATCH = 50_000
