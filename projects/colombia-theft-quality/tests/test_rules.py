import pandas as pd

from src.series import find_breaks  # noqa: F401  (series have their own test file)
from src.standardize import standardize_chunk
from src.validate import validate_chunk, validate_source
from tests.conftest import raw_frame, rules_by_row, run_rules


def test_good_row_is_kept_clean(divipola):
    kept, rech = run_rules(divipola, {})
    assert len(kept) == 1 and rech.empty
    row = kept.iloc[0]
    assert row["cod_dpto"] == "05" and row["cod_mpio"] == "05001" and row["cod_centro"] == "000"
    assert row["municipio"] == "MEDELLÍN" and bool(row["es_capital"])
    assert not row[["f_genero", "f_edad", "f_arma", "f_municipio"]].any()


def test_r1_date_format(divipola):
    kept, rech = run_rules(divipola, {"fecha_hecho": "31/02/2020"}, {"fecha_hecho": "1/2/2020"},
                           {"fecha_hecho": "2020-02-01"}, {})
    assert rules_by_row(rech) == {1: {"R1"}, 2: {"R1"}, 3: {"R1"}}
    assert list(kept["fila_origen"]) == [4]


def test_r2_date_range(divipola):
    _, rech = run_rules(divipola, {"fecha_hecho": "15/11/2026"}, {"fecha_hecho": "31/10/2026"},
                        {"fecha_hecho": "31/12/2009"}, {"fecha_hecho": "01/01/2010"})
    assert rules_by_row(rech) == {1: {"R2"}, 3: {"R2"}}


def test_r3_code_format(divipola):
    kept, rech = run_rules(divipola, {"codigo_dane": "00000000"}, {"codigo_dane": "0500100"},
                           {"codigo_dane": "0500100A"}, {})
    assert rules_by_row(rech) == {1: {"R3"}, 2: {"R3"}, 3: {"R3"}}
    assert list(kept["fila_origen"]) == [4]


def test_r4_divipola(divipola):
    kept, rech = run_rules(
        divipola, {"codigo_dane": "99999000"},
        {"departamento": "BOLÍVAR", "codigo_dane": "05001000"},   # code is Antioquia
        {"departamento": "ATLANTIS"},                             # label not in the table
        {"departamento": "BOLÍVAR", "municipio": "CARTAGENA (CT)", "codigo_dane": "13001000"})
    assert rules_by_row(rech) == {1: {"R4"}, 2: {"R4"}, 3: {"R4"}}
    assert list(kept["fila_origen"]) == [4]
    by = rech.set_index("fila_origen")
    assert by.loc[1, "columna"] == "codigo_dane" and by.loc[1, "valor"] == "99999000"
    assert by.loc[3, "columna"] == "departamento" and by.loc[3, "valor"] == "ATLANTIS"


def test_r5_blank_place(divipola):
    kept, rech = run_rules(divipola, {"municipio": ""}, {"departamento": ""}, {})
    assert "R5" in rules_by_row(rech)[1] and "R5" in rules_by_row(rech)[2]
    assert list(kept["fila_origen"]) == [3]
    assert rech[rech.fila_origen == 1]["columna"].iloc[0] == "municipio"


def test_r6_cantidad(divipola):
    kept, rech = run_rules(divipola, {"cantidad": "0"}, {"cantidad": "1.5"}, {"cantidad": ""},
                           {"cantidad": "-1"}, {"cantidad": "2"})
    assert rules_by_row(rech) == {1: {"R6"}, 2: {"R6"}, 3: {"R6"}, 4: {"R6"}}
    assert list(kept["cantidad"]) == [2]


def test_one_row_can_fail_several_rules(divipola):
    _, rech = run_rules(divipola, {"fecha_hecho": "31/02/2020", "cantidad": "0"})
    assert rules_by_row(rech) == {1: {"R1", "R6"}}


def test_flags_keep_the_row(divipola):
    kept, rech = run_rules(divipola, {"genero": ""}, {"grupo_etario": ""}, {"armas_medios": "NO REPORTADO"}, {})
    assert rech.empty and len(kept) == 4
    assert list(kept["f_genero"]) == [True, False, False, False]      # F1
    assert list(kept["f_edad"]) == [False, True, False, False]        # F2
    assert list(kept["f_arma"]) == [False, False, True, False]        # F3


def test_f4_municipality_name(divipola):
    kept, _ = run_rules(divipola, {"municipio": "MEDELLIN (CT)"},     # only the accent differs
                        {"municipio": "ENVIGADO"})                    # a different name
    assert list(kept["f_municipio"]) == [False, True]
    assert kept["municipio"].iloc[1] == "MEDELLÍN"                    # the code wins
    assert kept["municipio_fuente"].iloc[1] == "ENVIGADO"


def test_f5_repeated_row(divipola):
    std, _ = standardize_chunk(raw_frame({}, {}, {"municipio": "ENVIGADO"}), "9vha-vh9n", 1)
    res = validate_source(std, divipola)
    assert list(res["kept"]["f_repetida"]) == [False, True, False]
    assert len(res["kept"]) == 3                                      # the repeat is kept


def test_read_equals_kept_plus_rejected(divipola):
    std, _ = standardize_chunk(raw_frame({}, {"cantidad": "0"}, {}, {"fecha_hecho": "x"}), "9vha-vh9n", 1)
    res = validate_source(std, divipola)
    assert res["read"] == len(res["kept"]) + int(res["tally"]["rejected"].sum())
