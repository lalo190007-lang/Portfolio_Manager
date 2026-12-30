"""Detalle de composición: cada activo con su sector, agrupados."""

from pmgr.insights import composition_detail


def test_groups_by_sector_heaviest_first():
    w = {"AAA": 0.10, "BBB": 0.30, "CCC": 0.35, "DDD": 0.25, "ZERO": 0.0}
    sectors = {"AAA": "Tecnología", "BBB": "Tecnología", "CCC": "Energía"}
    df = composition_detail(w, sectors, {"CCC": "Estados Unidos"}, {"CCC": "Ce Corp"})
    assert list(df["Ticker"]) == ["BBB", "AAA", "CCC", "DDD"]              # Tecnología 40 %, Energía 35 %, sin clasificar 25 %
    assert list(df["Sector"]) == ["Tecnología", "Tecnología", "Energía", "Sin clasificar"]
    assert abs(df["Total del sector"].iloc[0] - 0.40) < 1e-9
    assert df["Empresa"].tolist() == ["—", "—", "Ce Corp", "—"]
    assert df["País"].iloc[2] == "Estados Unidos"


def test_empty_weights():
    assert composition_detail({}, {}, {}, {}).empty
