# Rejected and flagged rows

Generated 2026-12-16T00:14:54+00:00. 1,346,224 rows read, 1,346,219 kept, 5 rejected.

749,194 rows (55.65 %) are usable as-is: kept, with gender, age group and weapon all known.

| source | rule | rows | action |
|---|---|---:|---|
| 9vha-vh9n | R3 place code format | 3 | rejected, not in `hurtos` |
| 6sqw-8cg5 | R3 place code format | 1 | rejected, not in `hurtos` |
| 6sqw-8cg5 | R4 place code not in DIVIPOLA | 1 | rejected, not in `hurtos` |
| 6sqw-8cg5 | R5 blank place | 1 | rejected, not in `hurtos` |
| 9vha-vh9n | F1 gender unknown | 788 | kept, flag `f_genero` |
| 6sqw-8cg5 | F1 gender unknown | 571,972 | kept, flag `f_genero` |
| d4fr-sbn2 | F1 gender unknown | 4,242 | kept, flag `f_genero` |
| 9vha-vh9n | F2 age group unknown | 213 | kept, flag `f_edad` |
| 6sqw-8cg5 | F2 age group unknown | 56,624 | kept, flag `f_edad` |
| d4fr-sbn2 | F2 age group unknown | 1,016 | kept, flag `f_edad` |
| 9vha-vh9n | F3 weapon unknown | 14,930 | kept, flag `f_arma` |
| 6sqw-8cg5 | F3 weapon unknown | 5,215 | kept, flag `f_arma` |
| d4fr-sbn2 | F3 weapon unknown | 4,623 | kept, flag `f_arma` |
| 9vha-vh9n | F4 municipality name differs | 216,435 | kept, flag `f_municipio` |
| 6sqw-8cg5 | F4 municipality name differs | 230,738 | kept, flag `f_municipio` |
| d4fr-sbn2 | F4 municipality name differs | 2,747 | kept, flag `f_municipio` |
| 9vha-vh9n | F5 repeated row | 223,145 | kept, flag `f_repetida` |
| 6sqw-8cg5 | F5 repeated row | 247,603 | kept, flag `f_repetida` |
| d4fr-sbn2 | F5 repeated row | 873 | kept, flag `f_repetida` |

The row is identical to an earlier row of the same source on all 9 source columns. It is kept: there is no row id, and two victims on one day in one town look the same.
