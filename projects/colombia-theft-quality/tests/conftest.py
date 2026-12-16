import pandas as pd
import pytest

from src.config import SOURCE_COLUMNS
from src.standardize import standardize_chunk
from src.validate import divipola_frame, validate_chunk


@pytest.fixture(scope="session")
def divipola():
    return divipola_frame(pd.DataFrame({
        "cod_mpio": ["05001", "13001", "11001", "08001"],
        "cod_dpto": ["05", "13", "11", "08"],
        "nom_mpio": ["MEDELLÍN", "CARTAGENA DE INDIAS", "BOGOTÁ, D.C.", "BARRANQUILLA"]}))


GOOD = {"departamento": "ANTIOQUIA", "municipio": "MEDELLÍN (CT)", "codigo_dane": "05001000",
        "armas_medios": "ARMA DE FUEGO", "fecha_hecho": "15/03/2020", "genero": "MASCULINO",
        "grupo_etario": "ADULTOS", "tipo_de_hurto": "ARTÍCULO 239. HURTO AUTOMOTORES", "cantidad": "1"}


def raw_frame(*overrides: dict) -> pd.DataFrame:
    """Raw rows (all strings, like read_csv(dtype=str)); each override changes the good row."""
    rows = [{**GOOD, **o} for o in overrides]
    return pd.DataFrame(rows, columns=SOURCE_COLUMNS, dtype=str)


def run_rules(divipola, *overrides: dict, fuente="9vha-vh9n"):
    """standardize + validate a small frame. Returns (kept, rechazos)."""
    std, _ = standardize_chunk(raw_frame(*overrides), fuente, 1)
    kept, rech, _ = validate_chunk(std, divipola)
    return kept, rech


def rules_by_row(rech: pd.DataFrame) -> dict[int, set[str]]:
    out: dict[int, set[str]] = {}
    for fila, regla in zip(rech["fila_origen"], rech["regla"]):
        out.setdefault(int(fila), set()).add(regla)
    return out
