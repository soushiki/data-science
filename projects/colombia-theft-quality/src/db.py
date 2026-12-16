"""Stage 4: load into a database through SQLAlchemy Core (SQLite by default, Postgres in CI)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import pandas as pd
import sqlalchemy as sa

from src.config import BATCH, MANIFEST, SOURCES, STATE, database_url
from src.rules import RULES
from src.validate import KEPT_COLUMNS, kept_path, rejected_path

metadata = sa.MetaData()
hurtos = sa.Table(
    "hurtos", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("fuente", sa.String(9)), sa.Column("fila_origen", sa.Integer),
    sa.Column("fecha", sa.Date), sa.Column("cod_dpto", sa.String(2)),
    sa.Column("cod_mpio", sa.String(5)), sa.Column("cod_centro", sa.String(3)),
    sa.Column("municipio", sa.String(80)), sa.Column("municipio_fuente", sa.String(80)),
    sa.Column("es_capital", sa.Boolean), sa.Column("tipo_de_hurto", sa.String(40)),
    sa.Column("armas_medios", sa.String(60)), sa.Column("genero", sa.String(20)),
    sa.Column("grupo_etario", sa.String(30)), sa.Column("cantidad", sa.Integer),
    sa.Column("f_genero", sa.Boolean), sa.Column("f_edad", sa.Boolean),
    sa.Column("f_arma", sa.Boolean), sa.Column("f_municipio", sa.Boolean),
    sa.Column("f_repetida", sa.Boolean))
rechazos = sa.Table(
    "rechazos", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("fuente", sa.String(9)), sa.Column("fila_origen", sa.Integer),
    sa.Column("regla", sa.String(3)), sa.Column("columna", sa.String(40)),
    sa.Column("valor", sa.String(80)))
reglas = sa.Table(
    "reglas", metadata,
    sa.Column("regla", sa.String(3), primary_key=True), sa.Column("tipo", sa.String(6)),
    sa.Column("descripcion_en", sa.Text), sa.Column("descripcion_es", sa.Text))
ejecuciones = sa.Table(
    "ejecuciones", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("inicio", sa.String(25)), sa.Column("fin", sa.String(25)),
    sa.Column("segundos", sa.Float), sa.Column("pandera_version", sa.String(20)),
    sa.Column("filas_por_fuente", sa.Text), sa.Column("manifest_sha256", sa.Text))

INDEXES = [("ix_hurtos_fecha", "hurtos", "fecha"), ("ix_hurtos_cod_mpio", "hurtos", "cod_mpio"),
           ("ix_hurtos_tipo_de_hurto", "hurtos", "tipo_de_hurto")]


def get_engine(url: str | None = None) -> sa.Engine:
    return sa.create_engine(url or database_url())


def _insert(engine: sa.Engine, table: sa.Table, df: pd.DataFrame) -> None:
    """Insert in batches of BATCH rows, one transaction per table."""
    with engine.begin() as conn:
        for start in range(0, len(df), BATCH):
            part = df.iloc[start:start + BATCH]
            conn.execute(table.insert(), part.to_dict("records"))


def load_frames(engine: sa.Engine, kept: pd.DataFrame, rech: pd.DataFrame) -> None:
    """Drop and recreate the tables, insert, then create the indexes (idempotent)."""
    metadata.drop_all(engine)
    metadata.create_all(engine)
    k = kept[KEPT_COLUMNS].copy()
    k["fecha"] = k["fecha"].dt.date
    for c in ("es_capital", "f_genero", "f_edad", "f_arma", "f_municipio", "f_repetida"):
        k[c] = k[c].astype(bool)
    k["fila_origen"] = k["fila_origen"].astype(int)
    r = rech[["fuente", "fila_origen", "regla", "columna", "valor"]].copy()
    r["fila_origen"] = r["fila_origen"].astype(int)
    _insert(engine, hurtos, k)
    _insert(engine, rechazos, r)
    with engine.begin() as conn:
        conn.execute(reglas.insert(), [
            {"regla": rid, "tipo": v[0], "descripcion_en": v[3], "descripcion_es": v[4]}
            for rid, v in RULES.items()])
        for name, table, col in INDEXES:
            conn.execute(sa.text(f"CREATE INDEX {name} ON {table} ({col})"))


def record_run(engine: sa.Engine, run: dict) -> None:
    with engine.begin() as conn:
        conn.execute(ejecuciones.insert(), [run])


def main() -> None:
    t0 = time.time()
    state = json.loads(STATE.read_text("utf-8"))
    kept = pd.concat([pd.read_pickle(kept_path(s)) for s in SOURCES], ignore_index=True)
    rech = pd.concat([pd.read_pickle(rejected_path(s)) for s in SOURCES], ignore_index=True)
    manifest = json.loads(MANIFEST.read_text("utf-8"))["datasets"]
    engine = get_engine()
    load_frames(engine, kept, rech)
    print(f"loaded {len(kept):,} hurtos and {len(rech):,} rechazos into {engine.url.render_as_string()}")
    seconds = state["seconds"]["standardize"] + state["seconds"]["validate"] + (time.time() - t0)
    record_run(engine, {
        "inicio": state["started_at"], "fin": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "segundos": round(seconds, 1), "pandera_version": state["pandera_version"],
        "filas_por_fuente": json.dumps({s: {"read": v["read"], "kept": v["kept"], "rejected": v["rejected"]}
                                        for s, v in state["sources"].items()}),
        "manifest_sha256": json.dumps({m["id"]: m["sha256"] for m in manifest})})
    state["seconds"]["load"] = round(time.time() - t0, 1)
    state["run_seconds_pipeline"] = round(seconds, 1)
    STATE.write_text(json.dumps(state, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
