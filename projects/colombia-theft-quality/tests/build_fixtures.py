"""Cut the test fixtures from the real downloads (public data).

Run once after `python run_all.py`:  python tests/build_fixtures.py
Writes 2,000 rows per theft source (seeded random sample, original order), the whole DIVIPOLA
file, 10 hand-made rows at the end of 9vha-vh9n.csv, and a manifest for the fixture folder.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "tests" / "fixtures"
SOURCES = ["9vha-vh9n", "6sqw-8cg5", "d4fr-sbn2"]
N, SEED = 2000, 42

GOOD = {"departamento": "ANTIOQUIA", "municipio": "MEDELLÍN (CT)", "codigo_dane": "05001000",
        "armas_medios": "ARMA DE FUEGO", "fecha_hecho": "15/03/2020", "genero": "MASCULINO",
        "grupo_etario": "ADULTOS", "tipo_de_hurto": "ARTÍCULO 239. HURTO AUTOMOTORES", "cantidad": "1"}
HAND_MADE = [  # (change to the good row, rule it must hit)
    ({"fecha_hecho": "31/02/2020"}, "R1"), ({"fecha_hecho": "2020-02-01"}, "R1"),
    ({"fecha_hecho": "15/11/2026"}, "R2"),
    ({"codigo_dane": "00000000"}, "R3"), ({"codigo_dane": "0500100"}, "R3"),
    ({"codigo_dane": "99999000"}, "R4"), ({"departamento": "BOLÍVAR"}, "R4"),
    ({"municipio": ""}, "R5"),
    ({"cantidad": "0"}, "R6"), ({"cantidad": "1.5"}, "R6")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {m["id"]: m for m in json.loads((RAW / "manifest.json").read_text("utf-8"))["datasets"]}
    for src in SOURCES:
        df = pd.read_csv(RAW / f"{src}.csv", dtype=str, keep_default_na=False)
        sample = df.sample(N, random_state=SEED).sort_index()
        if src == SOURCES[0]:
            hand = pd.DataFrame([{**GOOD, **c} for c, _ in HAND_MADE])
            hand.columns = df.columns  # the files use headers like 'CODIGO DANE', same order
            sample = pd.concat([sample, hand], ignore_index=True)
        sample.to_csv(OUT / f"{src}.csv", index=False, encoding="utf-8")
    (OUT / "gdxc-w37w.csv").write_bytes((RAW / "gdxc-w37w.csv").read_bytes())
    entries = []
    for ds in SOURCES + ["gdxc-w37w"]:
        p = OUT / f"{ds}.csv"
        m = dict(manifest[ds])
        m.update({"fixture": True, "bytes": p.stat().st_size,
                  "rows": len(pd.read_csv(p, usecols=[0], dtype=str, keep_default_na=False)),
                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        entries.append(m)
    (OUT / "manifest.json").write_text(json.dumps({"datasets": entries}, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
