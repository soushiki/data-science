"""Stage 3: pandera validation. Reject rules (R1-R6) via a DataFrameSchema, flag rules (F1-F5)."""
from __future__ import annotations

import json
import time
import unicodedata
from collections import Counter
from importlib.metadata import version

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from src.config import (CHUNK, DATE_MAX, DATE_MIN, DIVIPOLA_ID, PROCESSED, RAW_DIR, SOURCES,
                        STATE)
from src.rules import DEPARTAMENTOS, DPTO_NAME, FLAG_COLUMN, REJECT_RULES
from src.standardize import std_path

DATE_RE = r"^\d{2}/\d{2}/\d{4}$"
UNKNOWN = "SIN DATO"
KEPT_COLUMNS = ["fuente", "fila_origen", "fecha", "cod_dpto", "cod_mpio", "cod_centro",
                "municipio", "municipio_fuente", "es_capital", "tipo_de_hurto", "armas_medios",
                "genero", "grupo_etario", "cantidad", "f_genero", "f_edad", "f_arma",
                "f_municipio", "f_repetida"]


def kept_path(source: str):
    return PROCESSED / f"kept_{source}.pkl"


def rejected_path(source: str):
    return PROCESSED / f"rej_{source}.pkl"


def load_divipola() -> pd.DataFrame:
    """DIVIPOLA reference: cod_mpio (5 digits), cod_dpto (2 digits), nom_mpio."""
    d = pd.read_csv(RAW_DIR / f"{DIVIPOLA_ID}.csv", dtype=str, keep_default_na=False)
    return divipola_frame(d)


DIVIPOLA_HEADERS = {"codigo departamento": "cod_dpto", "codigo municipio": "cod_mpio",
                    "nombre municipio": "nom_mpio"}


def divipola_frame(d: pd.DataFrame) -> pd.DataFrame:
    d = d.rename(columns=lambda c: DIVIPOLA_HEADERS.get(
        unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode().strip().lower(), c))
    d = d[["cod_mpio", "cod_dpto", "nom_mpio"]].apply(lambda s: s.str.strip())
    d["cod_mpio"] = d["cod_mpio"].str.zfill(5)
    d["cod_dpto"] = d["cod_dpto"].str.zfill(2)
    return d.drop_duplicates("cod_mpio").reset_index(drop=True)


def fold(s: pd.Series) -> pd.Series:
    """Accent-fold + upper case, computed once per distinct value."""
    s = s.astype(str)
    uniq = s.unique()
    m = {u: unicodedata.normalize("NFKD", u).encode("ascii", "ignore").decode().upper().strip()
         for u in uniq}
    return s.map(m)


def _parse_dates(fecha: pd.Series) -> pd.Series:
    ok = fecha.str.match(DATE_RE)
    parsed = pd.to_datetime(fecha.where(ok, ""), format="%d/%m/%Y", errors="coerce")
    return parsed


def _int_ge1(cant: pd.Series) -> pd.Series:
    return cant.str.fullmatch(r"\d+") & (pd.to_numeric(cant.where(cant.str.fullmatch(r"\d+"), "0"),
                                                       errors="coerce").fillna(0) >= 1)


def build_schema(valid_mpio: set[str]) -> pa.DataFrameSchema:
    """One schema for the reject rules. Each check is named 'R<n>' and returns a bool Series."""
    mpio_index = pd.Index(sorted(valid_mpio))

    def r1(df): return df["_fecha"].notna()

    def r2(df):  # a date that did not parse is R1's business, not R2's
        return df["_fecha"].isna() | ((df["_fecha"] >= DATE_MIN) & (df["_fecha"] <= DATE_MAX))

    def r3(df): return df["codigo_dane"].str.fullmatch(r"\d{8}") & (df["codigo_dane"] != "00000000")

    def r4(df):  # rows that fail R3 are not judged again here
        fmt_ok = r3(df)
        code = df["codigo_dane"].where(fmt_ok, "00000")
        in_mpio = code.str[:5].isin(mpio_index)
        label_ok = df["cod_dpto_label"] != ""
        same = code.str[:2] == df["cod_dpto_label"]
        return ~fmt_ok | (in_mpio & label_ok & same)

    def r5(df): return (df["departamento"] != "") & (df["municipio"] != "")

    def r6(df): return _int_ge1(df["cantidad"])

    checks = [pa.Check(f, name=n, error=n) for n, f in
              [("R1", r1), ("R2", r2), ("R3", r3), ("R4", r4), ("R5", r5), ("R6", r6)]]
    return pa.DataFrameSchema(checks=checks, strict=False, coerce=False)


def _culprit(rule: str, rows: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(columna, valor) of the failing value for each failed row."""
    if rule in ("R1", "R2"):
        return pd.Series("fecha_hecho", index=rows.index), rows["fecha_hecho"]
    if rule == "R3":
        return pd.Series("codigo_dane", index=rows.index), rows["codigo_dane"]
    if rule == "R4":
        bad_label = rows["cod_dpto_label"] == ""
        col = pd.Series("codigo_dane", index=rows.index).where(~bad_label, "departamento")
        return col, rows["codigo_dane"].where(~bad_label, rows["departamento"])
    if rule == "R5":
        dep, mun = rows["departamento"] == "", rows["municipio"] == ""
        col = pd.Series("municipio", index=rows.index)
        col = col.where(~dep, "departamento").where(~(dep & mun), "departamento|municipio")
        return col, pd.Series("", index=rows.index)
    return pd.Series("cantidad", index=rows.index), rows["cantidad"]


def validate_chunk(df: pd.DataFrame, divipola: pd.DataFrame, schema: pa.DataFrameSchema | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Validate a standardized frame.

    Returns (kept, rechazos, fecha) where `kept` has the KEPT_COLUMNS minus f_repetida
    (F5 needs the whole source; see `validate_source`), `rechazos` has one row per failed
    reject rule per source row, and `fecha` is the parsed date of every input row.
    """
    schema = schema or build_schema(set(divipola["cod_mpio"]))
    df = df.copy()
    df["cod_dpto_label"] = df["cod_dpto_label"].astype(str)
    for c in ("departamento", "municipio", "codigo_dane", "fecha_hecho", "cantidad"):
        df[c] = df[c].astype(str)
    df["_fecha"] = _parse_dates(df["fecha_hecho"])
    try:
        schema.validate(df, lazy=True)
        failures = pd.DataFrame(columns=["check", "index"])
    except SchemaErrors as e:
        failures = e.failure_cases[["check", "index"]].dropna(subset=["index"])
    failures = failures.drop_duplicates()
    parts = []
    for rule in REJECT_RULES:
        idx = failures.loc[failures["check"] == rule, "index"].astype(int)
        if idx.empty:
            continue
        rows = df.loc[idx]
        col, val = _culprit(rule, rows)
        parts.append(pd.DataFrame({"fuente": rows["fuente"].astype(str), "fila_origen": rows["fila_origen"],
                                   "regla": rule, "columna": col, "valor": val.astype(str).str[:80]}))
    rechazos = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["fuente", "fila_origen", "regla", "columna", "valor"])

    kept_mask = ~df.index.isin(failures["index"].astype(int))
    k = df[kept_mask]
    code = k["codigo_dane"]
    mp = divipola.set_index("cod_mpio")["nom_mpio"]
    nom = code.str[:5].map(mp)
    kept = pd.DataFrame({
        "fuente": k["fuente"].astype(str), "fila_origen": k["fila_origen"], "fecha": k["_fecha"],
        "cod_dpto": code.str[:2], "cod_mpio": code.str[:5], "cod_centro": code.str[5:],
        "municipio": nom, "municipio_fuente": k["municipio"], "es_capital": k["es_capital"],
        "tipo_de_hurto": k["tipo_de_hurto"].astype(str), "armas_medios": k["armas_medios"].astype(str),
        "genero": k["genero"].astype(str), "grupo_etario": k["grupo_etario"].astype(str),
        "cantidad": k["cantidad"].astype(int)})
    kept["f_genero"] = kept["genero"] == UNKNOWN
    kept["f_edad"] = kept["grupo_etario"] == UNKNOWN
    kept["f_arma"] = kept["armas_medios"] == UNKNOWN
    kept["f_municipio"] = (fold(k["municipio"]) != fold(nom)).to_numpy()
    return kept, rechazos, df["_fecha"]


def validate_source(df: pd.DataFrame, divipola: pd.DataFrame) -> dict:
    """Validate one whole source in chunks. Returns kept, rechazos and the per-row tallies."""
    schema = build_schema(set(divipola["cod_mpio"]))
    kept_parts, rej_parts, fechas = [], [], []
    for start in range(0, len(df), CHUNK):
        k, r, f = validate_chunk(df.iloc[start:start + CHUNK], divipola, schema)
        kept_parts.append(k)
        rej_parts.append(r)
        fechas.append(f)
    kept = pd.concat(kept_parts, ignore_index=True)
    rech = pd.concat(rej_parts, ignore_index=True)
    fecha = pd.concat(fechas, ignore_index=True)
    # F5: identical to an earlier row of the same source on all 9 source columns
    dup = pd.Series(df["row_hash"].to_numpy()).duplicated().to_numpy()
    kept["f_repetida"] = dup[(kept["fila_origen"] - 1).to_numpy()]

    # tallies for the report (rejected rows have no date/department in `kept`)
    is_rej = np.zeros(len(df), dtype=bool)
    is_rej[rech["fila_origen"].drop_duplicates().to_numpy(dtype=np.int64) - 1] = True
    year = fecha.dt.year.astype("Int64")
    dep = df["cod_dpto_label"].astype(str)
    tally = pd.DataFrame({"year": year, "dpto": dep.where(dep != "", None), "rejected": is_rej})
    return {"kept": kept, "rechazos": rech, "tally": tally, "read": len(df)}


def main() -> None:
    t0 = time.time()
    divipola = load_divipola()
    state = json.loads(STATE.read_text("utf-8"))
    for source in SOURCES:
        df = pd.read_pickle(std_path(source))
        res = validate_source(df, divipola)
        kept, rech, tally = res["kept"], res["rechazos"], res["tally"]
        rejected = int(tally["rejected"].sum())
        assert res["read"] == len(kept) + rejected, (
            f"{source}: read {res['read']} != kept {len(kept)} + rejected {rejected}")
        kept.to_pickle(kept_path(source))
        rech.to_pickle(rejected_path(source))
        by = tally.assign(year=tally["year"].astype(object).where(tally["year"].notna(), "unknown"),
                          dpto=tally["dpto"].fillna("unknown"))
        grp = by.groupby(["year", "dpto", "rejected"]).size().reset_index(name="n")
        state["sources"][source].update({
            "kept": len(kept), "rejected": rejected,
            "flagged": int(kept[["f_genero", "f_edad", "f_arma", "f_municipio", "f_repetida"]].any(axis=1).sum()),
            "clean": int((~kept[["f_genero", "f_edad", "f_arma", "f_municipio", "f_repetida"]].any(axis=1)).sum()),
            "year_dpto": [[str(y), str(d), bool(r), int(n)] for y, d, r, n in grp.itertuples(index=False)]})
        print(f"{source}: read {res['read']:,} = kept {len(kept):,} + rejected {rejected:,}")
    state["pandera_version"] = version("pandera")
    state["seconds"]["validate"] = round(time.time() - t0, 1)
    STATE.write_text(json.dumps(state, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
