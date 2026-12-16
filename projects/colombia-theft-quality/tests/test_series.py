import pandas as pd

from src.series import find_breaks


def test_one_drop_and_one_jump_make_exactly_two_breaks():
    months = pd.period_range("2020-01", periods=36, freq="M")
    counts = pd.Series(100, index=months)
    counts.iloc[20] = 40     # 40 % of the median
    counts.iloc[30] = 250    # 250 % of the median
    breaks = find_breaks(counts)
    assert [b["month"] for b in breaks] == [str(months[20]), str(months[30])]


def test_flat_series_has_no_break_and_first_year_is_skipped():
    months = pd.period_range("2020-01", periods=24, freq="M")
    counts = pd.Series(100, index=months)
    counts.iloc[5] = 10      # inside the first 12 months: not checked
    assert find_breaks(counts) == []


def test_missing_month_counts_as_zero():
    months = list(pd.period_range("2020-01", periods=20, freq="M"))
    counts = pd.Series(100, index=[m for i, m in enumerate(months) if i != 15])
    assert [b["month"] for b in find_breaks(counts)] == [str(months[15])]
