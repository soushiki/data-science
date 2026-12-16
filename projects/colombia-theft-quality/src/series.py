"""Series checks: monthly counts per source and tipo_de_hurto, with break months."""
from __future__ import annotations

import pandas as pd

LOW, HIGH, WINDOW = 0.5, 2.0, 12


def find_breaks(counts: pd.Series) -> list[dict]:
    """counts: monthly counts indexed by month (PeriodIndex 'M'), gaps filled with 0.

    A month is a break when its count is below 50 % or above 200 % of the median of the
    12 months before it. Only from month 13 on.
    """
    counts = counts.sort_index()
    full = pd.period_range(counts.index.min(), counts.index.max(), freq="M")
    counts = counts.reindex(full, fill_value=0)
    breaks = []
    for i in range(WINDOW, len(counts)):
        med = float(counts.iloc[i - WINDOW:i].median())
        n = int(counts.iloc[i])
        if med > 0 and (n < LOW * med or n > HIGH * med):
            breaks.append({"month": str(counts.index[i]), "count": n,
                           "median_prev12": med, "ratio": round(n / med, 3)})
    return breaks


def monthly_counts(fechas: pd.Series) -> pd.Series:
    """Count rows per month from a datetime Series."""
    return fechas.dt.to_period("M").value_counts().sort_index()
