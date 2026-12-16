# Test fixtures

Public data from datos.gov.co (Policía Nacional, DANE), cut by `tests/build_fixtures.py`:

- `9vha-vh9n.csv`, `6sqw-8cg5.csv`, `d4fr-sbn2.csv`: 2,000 real rows each (seeded random sample, original order, seed 42).
- `gdxc-w37w.csv`: the whole DIVIPOLA file (1,122 rows).
- `manifest.json`: manifest of these files (sha256 of the fixture files; URL and download time of the real downloads).

## Hand-made rows

Rows 2001-2010 of `9vha-vh9n.csv` are **hand-made** (not real). Each starts from a valid row and breaks one thing:

| row | change | rule |
|---:|---|---|
| 2001 | `fecha_hecho` = `31/02/2020` | R1 |
| 2002 | `fecha_hecho` = `2020-02-01` | R1 |
| 2003 | `fecha_hecho` = `15/11/2026` | R2 |
| 2004 | `codigo_dane` = `00000000` | R3 |
| 2005 | `codigo_dane` = `0500100` | R3 |
| 2006 | `codigo_dane` = `99999000` | R4 |
| 2007 | `departamento` = `BOLÍVAR` with code `05001000` | R4 |
| 2008 | `municipio` blank | R5 |
| 2009 | `cantidad` = `0` | R6 |
| 2010 | `cantidad` = `1.5` | R6 |
