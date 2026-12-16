"""Stage 2: read the raw CSVs in chunks and apply the label maps. Nothing is dropped."""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from src.config import CHUNK, PROCESSED, RAW_DIR, SOURCE_COLUMNS, SOURCES, STATE
from src.rules import DEPARTAMENTOS

PREFIX = "ARTÍCULO 239. "
WEAPON_MERGE = {"ARMAS BLANCAS": "ARMA BLANCA / CORTOPUNZANTE",
                "CORTOPUNZANTES": "ARMA BLANCA / CORTOPUNZANTE",
                "CORTANTES": "ARMA BLANCA / CORTOPUNZANTE",
                "PUNZANTES": "ARMA BLANCA / CORTOPUNZANTE",
                "NO REPORTADO": "SIN DATO", "": "SIN DATO"}
GENDER_MAP = {"": "SIN DATO", "NO REPORTA": "SIN DATO"}
AGE_MAP = {"": "SIN DATO"}
CT = r"\s*\(CT\)$"
CATEGORICAL = ["departamento", "armas_medios", "genero", "grupo_etario", "tipo_de_hurto",
               "cod_dpto_label", "fuente"]


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    """The files have headers like 'CODIGO DANE'; the schema uses 'codigo_dane'."""
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def std_path(source: str):
    return PROCESSED / f"std_{source}.pkl"


def _count_map(counts: Counter, column: str, before: pd.Series, mapping: dict) -> pd.Series:
    """Apply `mapping` to `before` and count each changed label."""
    for old, new in mapping.items():
        n = int((before == old).sum())
        if n:
            counts[f"{column}|{old or '(blank)'} -> {new}"] += n
    return before.replace(mapping)


def standardize_chunk(raw: pd.DataFrame, fuente: str, first_row: int) -> tuple[pd.DataFrame, Counter]:
    """Clean one chunk. `first_row` is the 1-based number of the chunk's first data row."""
    counts: Counter = Counter()
    df = raw[SOURCE_COLUMNS].apply(lambda s: s.str.strip())
    out = pd.DataFrame(index=df.index)
    # hash of the 9 raw (stripped) columns, used by F5 in the validate stage
    out["row_hash"] = pd.util.hash_pandas_object(df, index=False).to_numpy()
    out["fuente"] = fuente
    out["fila_origen"] = range(first_row, first_row + len(df))
    for c in SOURCE_COLUMNS:
        out[c] = df[c]

    has_prefix = out["tipo_de_hurto"].str.startswith(PREFIX)
    counts["tipo_de_hurto|prefix 'ARTÍCULO 239. ' removed"] += int(has_prefix.sum())
    out["tipo_de_hurto"] = out["tipo_de_hurto"].str.removeprefix(PREFIX)

    out["armas_medios"] = _count_map(counts, "armas_medios", out["armas_medios"], WEAPON_MERGE)
    out["genero"] = _count_map(counts, "genero", out["genero"], GENDER_MAP)
    out["grupo_etario"] = _count_map(counts, "grupo_etario", out["grupo_etario"], AGE_MAP)

    is_ct = out["municipio"].str.contains(r"\(CT\)\s*$", regex=True)
    counts["municipio|' (CT)' removed -> es_capital"] += int(is_ct.sum())
    out["es_capital"] = is_ct.to_numpy()
    out["municipio"] = out["municipio"].str.replace(CT, "", regex=True)

    code = out["departamento"].map(DEPARTAMENTOS)
    counts["departamento|label mapped to cod_dpto"] += int(code.notna().sum())
    counts["departamento|label not in table"] += int(code.isna().sum())
    out["cod_dpto_label"] = code.fillna("")
    return out, counts


def main() -> None:
    t0 = time.time()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    summary = {}
    for source in SOURCES:
        counts: Counter = Counter()
        parts, first = [], 1
        for raw in pd.read_csv(RAW_DIR / f"{source}.csv", dtype=str, keep_default_na=False,
                               chunksize=CHUNK):
            part, c = standardize_chunk(normalize_headers(raw), source, first)
            parts.append(part)
            counts.update(c)
            first += len(raw)
        df = pd.concat(parts, ignore_index=True)
        for col in CATEGORICAL:
            df[col] = df[col].astype("category")
        df.to_pickle(std_path(source))
        summary[source] = {"read": first - 1, "map_changes": dict(counts)}
        print(f"{source}: {first - 1:,} rows standardized")
    STATE.write_text(json.dumps({
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": summary, "seconds": {"standardize": round(time.time() - t0, 1)}},
        indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
