import pandas as pd

from src.rules import DEPARTAMENTOS
from src.standardize import standardize_chunk
from tests.conftest import raw_frame


def std(*overrides):
    out, counts = standardize_chunk(raw_frame(*overrides), "9vha-vh9n", 10)
    return out, counts


def test_prefix_is_removed_and_counted():
    out, counts = std({}, {"tipo_de_hurto": "HURTO ABIGEATO"})
    assert list(out["tipo_de_hurto"]) == ["HURTO AUTOMOTORES", "HURTO ABIGEATO"]
    assert counts["tipo_de_hurto|prefix 'ARTÍCULO 239. ' removed"] == 1


def test_weapon_merge_and_unknown():
    out, counts = std(*[{"armas_medios": a} for a in
                        ["ARMAS BLANCAS", "CORTOPUNZANTES", "CORTANTES", "PUNZANTES",
                         "NO REPORTADO", "", "ARMA DE FUEGO"]])
    assert list(out["armas_medios"]) == ["ARMA BLANCA / CORTOPUNZANTE"] * 4 + ["SIN DATO"] * 2 + [
        "ARMA DE FUEGO"]
    assert counts["armas_medios|NO REPORTADO -> SIN DATO"] == 1


def test_gender_and_age_unknown():
    out, _ = std({"genero": ""}, {"genero": "NO REPORTA"}, {"genero": "FEMENINO"},
                 {"grupo_etario": ""})
    assert list(out["genero"]) == ["SIN DATO", "SIN DATO", "FEMENINO", "MASCULINO"]
    assert list(out["grupo_etario"]) == ["ADULTOS"] * 3 + ["SIN DATO"]


def test_capital_marker_becomes_boolean():
    out, _ = std({"municipio": "MEDELLÍN (CT)"}, {"municipio": "ENVIGADO"})
    assert list(out["municipio"]) == ["MEDELLÍN", "ENVIGADO"]
    assert list(out["es_capital"]) == [True, False]


def test_department_code_table():
    assert len(DEPARTAMENTOS) == 33
    out, counts = std({"departamento": "ANTIOQUIA"}, {"departamento": "BOGOTA"},
                      {"departamento": "ATLANTIS"})
    assert list(out["cod_dpto_label"]) == ["05", "11", ""]
    assert counts["departamento|label not in table"] == 1


def test_spaces_are_stripped_and_rows_numbered_from_one():
    out, _ = std({"municipio": "  ENVIGADO "})
    assert out["municipio"].iloc[0] == "ENVIGADO"
    assert out["fila_origen"].iloc[0] == 10


def test_nothing_is_dropped():
    out, _ = std({}, {"fecha_hecho": "garbage"}, {"cantidad": ""})
    assert len(out) == 3
