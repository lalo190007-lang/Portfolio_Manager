import numpy as np
import pandas as pd

from pmgr.pages.dash_widgets import calendar_html, monthly_returns


def _curve(daily):
    idx = pd.bdate_range("2026-01-01", "2026-03-31")
    return pd.Series(100 * np.cumprod(np.full(len(idx), 1 + daily)), index=idx)


def test_monthly_returns_compound_daily_changes():
    s = _curve(0.001)
    m = monthly_returns(s)
    feb = len(s.loc["2026-02"])
    assert abs(m[2026][2] - (1.001 ** feb - 1)) < 1e-12


def test_calendar_shows_benchmark_and_difference():
    out = calendar_html({2026: {1: 0.05, 2: -0.02}}, {2026: {1: 0.01, 2: 0.03}}, "SPY")
    assert "+4.0</b>" in out and "-5.0</b>" in out      # diferencia mensual en puntos
    assert "1 de 2 (50%)" in out                        # meses sobre el benchmark
    assert "-1.1 pts" in out                            # 1.05*0.98 - 1.01*1.03
    assert "\n" not in out


def test_calendar_without_benchmark_is_unchanged_in_content():
    out = calendar_html({2026: {1: 0.05}})
    assert "Dif." not in out and "Meses sobre" not in out
