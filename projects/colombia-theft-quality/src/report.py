"""Stage 5: write reports/quality_report.json (dashboard data) and reports/REJECTED.md."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
import sqlalchemy as sa

from src.config import (DATE_MAX, DATE_MIN, MANIFEST, PARTIAL_YEAR, QUALITY_REPORT, REJECTED_MD,
                        REPORTS, SOURCES, STATE)
from src.db import get_engine, hurtos, rechazos
from src.rules import DPTO_NAME, FLAG_COLUMN, RULES
from src.series import find_breaks, monthly_counts
from src.validate import fold, load_divipola

MAX_EXAMPLES = 20


def _pct(n: int, total: int) -> float:
    return round(100 * n / total, 2) if total else 0.0


def _flag_counts(engine: sa.Engine) -> dict:
    """Flagged rows per source and flag (SQL aggregate, portable)."""
    cols = [sa.func.sum(sa.case((hurtos.c[c].is_(True), 1), else_=0)).label(c)
            for c in FLAG_COLUMN.values()]
    q = sa.select(hurtos.c.fuente, sa.func.count().label("kept"), *cols).group_by(hurtos.c.fuente)
    with engine.connect() as conn:
        return {r.fuente: r._asdict() for r in conn.execute(q)}


def _usable_counts(engine: sa.Engine) -> dict:
    """Kept rows per source with gender, age group and weapon all known (F1-F3 false)."""
    ok = sa.and_(hurtos.c.f_genero.is_(False), hurtos.c.f_edad.is_(False), hurtos.c.f_arma.is_(False))
    q = sa.select(hurtos.c.fuente, sa.func.sum(sa.case((ok, 1), else_=0)).label("n")).group_by(hurtos.c.fuente)
    with engine.connect() as conn:
        return {r.fuente: int(r.n or 0) for r in conn.execute(q)}


def _name_mismatch(engine: sa.Engine) -> dict:
    """F4 pairs (source name, official name, code) split into other spelling / other place."""
    q = (sa.select(hurtos.c.municipio_fuente, hurtos.c.municipio, hurtos.c.cod_mpio, sa.func.count().label("n"))
         .where(hurtos.c.f_municipio.is_(True))
         .group_by(hurtos.c.municipio_fuente, hurtos.c.municipio, hurtos.c.cod_mpio))
    with engine.connect() as conn:
        rows = conn.execute(q).fetchall()
    div = load_divipola()
    by_name = defaultdict(set)
    for code, nom in zip(div["cod_mpio"], fold(div["nom_mpio"])):
        by_name[nom].add(code)
    kinds = {"other_spelling": {"pairs": 0, "rows": 0}, "other_place": {"pairs": 0, "rows": 0}}
    found = []
    for src_name, official, code, n in rows:
        key = str(fold(pd.Series([src_name or ""])).iloc[0])
        # A short form of the official name ("San Pedro" for SAN PEDRO DE LOS MILAGROS) is the
        # same place even when another municipality carries that short name.
        same_place = str(fold(pd.Series([official or ""])).iloc[0]).startswith(key)
        kind = "other_place" if by_name.get(key, set()) - {code} and not same_place else "other_spelling"
        kinds[kind]["pairs"] += 1
        kinds[kind]["rows"] += int(n)
        found.append((kind, -int(n), src_name, official, code))
    found.sort(key=lambda t: (t[0], t[1], t[2] or ""))
    pairs = [{"source_name": f[2], "official_name": f[3], "cod_dpto": f[4][:2],
              "dpto_name": DPTO_NAME.get(f[4][:2], "unknown"), "kind": f[0]} for f in found]
    return {"kinds": kinds, "pairs": pairs}


def _series(engine: sa.Engine) -> list[dict]:
    q = sa.select(hurtos.c.fuente, hurtos.c.tipo_de_hurto, hurtos.c.fecha,
                  sa.func.count().label("n")).group_by(hurtos.c.fuente, hurtos.c.tipo_de_hurto, hurtos.c.fecha)
    with engine.connect() as conn:
        daily = pd.DataFrame(conn.execute(q).fetchall(), columns=["fuente", "tipo", "fecha", "n"])
    daily["fecha"] = pd.to_datetime(daily["fecha"])
    out = []
    for (fuente, tipo), g in daily.groupby(["fuente", "tipo"]):
        counts = monthly_counts(g["fecha"].repeat(g["n"]))
        full = counts.reindex(pd.period_range(counts.index.min(), counts.index.max(), freq="M"),
                              fill_value=0)
        out.append({"fuente": fuente, "tipo_de_hurto": tipo,
                    "months": [str(m) for m in full.index], "counts": [int(v) for v in full],
                    "breaks": find_breaks(counts)})
    return out


def _examples(engine: sa.Engine) -> dict:
    out = {}
    with engine.connect() as conn:
        for rule in RULES:
            if RULES[rule][0] != "reject":
                continue
            q = (sa.select(rechazos.c.fuente, rechazos.c.fila_origen, rechazos.c.columna, rechazos.c.valor)
                 .where(rechazos.c.regla == rule).order_by(rechazos.c.id).limit(5000))
            df = pd.DataFrame(conn.execute(q).fetchall(),
                              columns=["fuente", "fila_origen", "columna", "valor"])
            df = df.drop_duplicates(["fuente", "columna", "valor"]).head(MAX_EXAMPLES)
            out[rule] = df.to_dict("records")
    return out


def build_report(engine: sa.Engine, state: dict, manifest: list[dict], run_seconds: float) -> dict:
    flags = _flag_counts(engine)
    usable = _usable_counts(engine)
    with engine.connect() as conn:
        rej = pd.DataFrame(conn.execute(
            sa.select(rechazos.c.fuente, rechazos.c.regla, sa.func.count().label("n"))
            .group_by(rechazos.c.fuente, rechazos.c.regla)).fetchall(), columns=["fuente", "regla", "n"])

    per_source, totals = {}, defaultdict(int)
    for s, name in SOURCES.items():
        st = state["sources"][s]
        per_source[s] = {"name": name, "read": st["read"], "kept": st["kept"],
                         "rejected": st["rejected"], "flagged": st["flagged"], "clean": st["clean"],
                         "kept_pct": _pct(st["kept"], st["read"]),
                         "clean_pct": _pct(st["clean"], st["read"]),
                         "usable": usable.get(s, 0), "usable_pct": _pct(usable.get(s, 0), st["read"])}
        for k in ("read", "kept", "rejected", "flagged", "clean"):
            totals[k] += st[k]
    totals["usable"] = sum(usable.get(s, 0) for s in SOURCES)
    totals = dict(totals, kept_pct=_pct(totals["kept"], totals["read"]),
                  clean_pct=_pct(totals["clean"], totals["read"]),
                  usable_pct=_pct(totals["usable"], totals["read"]))

    rejected_by_rule = {}
    for rule, v in RULES.items():
        if v[0] != "reject":
            continue
        per = {s: int(rej[(rej.fuente == s) & (rej.regla == rule)]["n"].sum()) for s in SOURCES}
        rejected_by_rule[rule] = {"total": sum(per.values()), "per_source": per}

    flag_fields = {}
    for rule, col in FLAG_COLUMN.items():
        flag_fields[rule] = {"column": col, "total": 0, "per_source": {}}
        for s in SOURCES:
            n = int(flags.get(s, {}).get(col, 0) or 0)
            kept = per_source[s]["kept"]
            flag_fields[rule]["per_source"][s] = {"count": n, "pct_of_kept": _pct(n, kept)}
            flag_fields[rule]["total"] += n
        flag_fields[rule]["pct_of_kept"] = _pct(flag_fields[rule]["total"], totals["kept"])

    year, dpto = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for s in SOURCES:
        for y, d, rejected, n in state["sources"][s]["year_dpto"]:
            year[y][int(rejected)] += n
            dpto[d][int(rejected)] += n
    by_year = [{"year": y, "kept": v[0], "rejected": v[1]}
               for y, v in sorted(year.items(), key=lambda kv: (kv[0] == "unknown", kv[0]))]
    by_dpto = [{"cod_dpto": d, "name": DPTO_NAME.get(d, "unknown"), "kept": v[0], "rejected": v[1]}
               for d, v in sorted(dpto.items(), key=lambda kv: (kv[0] == "unknown", kv[0]))]

    map_changes = {s: state["sources"][s]["map_changes"] for s in SOURCES}
    map_total = defaultdict(int)
    for m in map_changes.values():
        for k, n in m.items():
            map_total[k] += n

    name_mismatch = _name_mismatch(engine)
    assert sum(k["rows"] for k in name_mismatch["kinds"].values()) == flag_fields["F4"]["total"]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": {"en": "How much of Colombia's police theft data can you use as-is?",
                     "es": "¿Cuánto de los datos de hurto de la Policía se puede usar tal cual?"},
        "window": {"from": DATE_MIN, "to": DATE_MAX, "partial_year": PARTIAL_YEAR,
                   "partial_note": "2026 covers January to October only."},
        "totals": totals, "per_source": per_source,
        "rejected_by_rule": rejected_by_rule, "flags": flag_fields,
        "by_year": by_year, "by_department": by_dpto,
        "series": _series(engine),
        "name_mismatch": name_mismatch,
        "map_changes": {"total": dict(map_total), "per_source": map_changes},
        "manifest": manifest, "run_seconds": round(run_seconds, 1),
        "pandera_version": state.get("pandera_version"),
        "rules": {r: {"tipo": v[0], "name_en": v[1], "name_es": v[2],
                      "description_en": v[3], "description_es": v[4]} for r, v in RULES.items()},
        "examples": _examples(engine),
        "notes": {"repeated_rows": RULES["F5"][3]},
    }


def rejected_markdown(rep: dict) -> str:
    lines = ["# Rejected and flagged rows", "",
             f"Generated {rep['generated_at']}. {rep['totals']['read']:,} rows read, "
             f"{rep['totals']['kept']:,} kept, {rep['totals']['rejected']:,} rejected.", "",
             f"{rep['totals']['usable']:,} rows ({rep['totals']['usable_pct']} %) are usable as-is: "
             "kept, with gender, age group and weapon all known.", "",
             "| source | rule | rows | action |", "|---|---|---:|---|"]
    for rule, v in rep["rejected_by_rule"].items():
        for s, n in v["per_source"].items():
            if n:
                lines.append(f"| {s} | {rule} {rep['rules'][rule]['name_en']} | {n:,} | rejected, not in `hurtos` |")
    for rule, v in rep["flags"].items():
        for s, d in v["per_source"].items():
            if d["count"]:
                lines.append(f"| {s} | {rule} {rep['rules'][rule]['name_en']} | {d['count']:,} | kept, flag `{v['column']}` |")
    lines += ["", rep["notes"]["repeated_rows"], ""]
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    state = json.loads(STATE.read_text("utf-8"))
    manifest = json.loads(MANIFEST.read_text("utf-8"))["datasets"]
    run_seconds = state.get("run_seconds_pipeline", 0) + 0
    rep = build_report(get_engine(), state, manifest, run_seconds)
    REPORTS.mkdir(parents=True, exist_ok=True)
    QUALITY_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False), "utf-8")
    REJECTED_MD.write_text(rejected_markdown(rep), "utf-8")
    t = rep["totals"]
    print(f"report: read {t['read']:,} kept {t['kept']:,} rejected {t['rejected']:,} flagged {t['flagged']:,}")
    print(f"        {sum(len(s['breaks']) for s in rep['series'])} series breaks")
    state["seconds"]["report"] = round(time.time() - t0, 1)
    STATE.write_text(json.dumps(state, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
