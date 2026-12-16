"""Rule catalogue (ids are used in the database and in the report) and the department table."""

# id -> (tipo, short name EN, short name ES, description EN, description ES)
RULES = {
    "R1": ("reject", "date format", "formato de fecha",
           "fecha_hecho is not dd/mm/yyyy or is not a real calendar date.",
           "fecha_hecho no tiene formato dd/mm/aaaa o no es una fecha real del calendario."),
    "R2": ("reject", "date out of range", "fecha fuera de rango",
           "The date is before 2010-01-01 or after 2026-10-31 (the publisher's window).",
           "La fecha es anterior al 2010-01-01 o posterior al 2026-10-31 (ventana de la fuente)."),
    "R3": ("reject", "place code format", "formato del código de lugar",
           "codigo_dane is not 8 digits, or is 00000000.",
           "codigo_dane no tiene 8 dígitos, o es 00000000."),
    "R4": ("reject", "place code not in DIVIPOLA", "código de lugar fuera de DIVIPOLA",
           "The first 5 digits are not a DIVIPOLA municipality, the department label is "
           "unknown, or the first 2 digits differ from the label's department code.",
           "Los 5 primeros dígitos no son un municipio DIVIPOLA, el departamento es desconocido "
           "o los 2 primeros dígitos no coinciden con el código del departamento."),
    "R5": ("reject", "blank place", "lugar vacío",
           "departamento or municipio is blank.",
           "departamento o municipio están vacíos."),
    "R6": ("reject", "invalid count", "cantidad inválida",
           "cantidad is not an integer of 1 or more.",
           "cantidad no es un entero mayor o igual a 1."),
    "F1": ("flag", "gender unknown", "género desconocido",
           "genero is SIN DATO after cleaning.", "genero es SIN DATO tras la limpieza."),
    "F2": ("flag", "age group unknown", "grupo etario desconocido",
           "grupo_etario is SIN DATO after cleaning.", "grupo_etario es SIN DATO tras la limpieza."),
    "F3": ("flag", "weapon unknown", "arma o medio desconocido",
           "armas_medios is SIN DATO after cleaning.", "armas_medios es SIN DATO tras la limpieza."),
    "F4": ("flag", "municipality name differs", "nombre de municipio distinto",
           "The municipality name differs from the DIVIPOLA name for that code. The code wins.",
           "El nombre del municipio difiere del nombre DIVIPOLA para ese código. Gana el código."),
    "F5": ("flag", "repeated row", "fila repetida",
           "The row is identical to an earlier row of the same source on all 9 source columns. "
           "It is kept: there is no row id, and two victims on one day in one town look the same.",
           "La fila es idéntica a una fila anterior de la misma fuente en las 9 columnas. Se "
           "conserva: no hay id de fila y dos víctimas el mismo día en el mismo municipio se ven igual."),
}
REJECT_RULES = [r for r, v in RULES.items() if v[0] == "reject"]
FLAG_COLUMN = {"F1": "f_genero", "F2": "f_edad", "F3": "f_arma", "F4": "f_municipio", "F5": "f_repetida"}

# departamento label (as in the source) -> DIVIPOLA cod_dpto
DEPARTAMENTOS = {
    "AMAZONAS": "91", "ANTIOQUIA": "05", "ARAUCA": "81", "ATLÁNTICO": "08", "BOGOTA": "11",
    "BOLÍVAR": "13", "BOYACÁ": "15", "CALDAS": "17", "CAQUETÁ": "18", "CASANARE": "85",
    "CAUCA": "19", "CESAR": "20", "CHOCÓ": "27", "CÓRDOBA": "23", "CUNDINAMARCA": "25",
    "GUAINÍA": "94", "GUAJIRA": "44", "GUAVIARE": "95", "HUILA": "41", "MAGDALENA": "47",
    "META": "50", "NARIÑO": "52", "NORTE DE SANTANDER": "54", "PUTUMAYO": "86", "QUINDÍO": "63",
    "RISARALDA": "66", "SAN ANDRÉS": "88", "SANTANDER": "68", "SUCRE": "70", "TOLIMA": "73",
    "VALLE": "76", "VAUPÉS": "97", "VICHADA": "99",
}
DPTO_NAME = {v: k for k, v in DEPARTAMENTOS.items()}
