"""Componentes visuales del Dashboard (HTML/SVG puros, sin Streamlit): portada, calendario de
rendimiento, dona de composición y barras de P&L. Cada función devuelve un string HTML sin líneas
en blanco ni sangrías (si no, markdown lo interpretaría como código)."""

from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from pmgr.glossary import gl
from pmgr.theme import (
    C_BG,
    C_BLUE,
    C_CARD,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_ORANGE,
    C_PURPLE,
    C_RED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    RGB_GOLD,
    RGB_GREEN,
    RGB_RED,
    RGB_TEXT,
    money,
)

_USD = "&#36;"
_MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def _sign_clr(v: float) -> str:
    return C_GREEN if v >= 0 else C_RED


def _arrow(v: float) -> str:
    return "▲" if v >= 0 else "▼"


def _money(v: float, signed: bool = False) -> str:
    if signed:
        return f"{'+' if v >= 0 else '−'}{_USD}{abs(v):,.2f}"
    return f"{_USD}{v:,.2f}"


# ─────────────────────────────────────────────────────────────
# VENTANAS DE TIEMPO PARA LA CURVA (puro)
# ─────────────────────────────────────────────────────────────

WINDOWS = ["1M", "3M", "6M", "YTD", "MAX"]


def rebase_window(port: pd.Series, bench: pd.Series | None, key: str):
    """
    Recorta la curva TWR (base 100) a la ventana elegida y la vuelve a poner en base 100 al inicio de
    esa ventana, igual para el benchmark. Devuelve (port, bench, stats) con
    stats = {port_ret, bench_ret, alpha_pts, start, full} (retornos en fracción; `full` = la ventana
    pedida es más larga que el historial y se usó todo).
    """
    p = port.dropna()
    if p.empty:
        return p, bench, {"port_ret": 0.0, "bench_ret": None, "alpha_pts": None, "start": None, "full": True}
    end = p.index[-1]
    cut = {"1M": end - pd.DateOffset(months=1), "3M": end - pd.DateOffset(months=3),
           "6M": end - pd.DateOffset(months=6),
           "YTD": pd.Timestamp(year=end.year, month=1, day=1) - pd.Timedelta(days=1), "MAX": None}.get(key)
    full = cut is None or cut < p.index[0]
    if full:
        base_idx = p.index[0]
        sel = p
    else:
        before = p[:cut]
        base_idx = before.index[-1] if len(before) else p.index[0]
        sel = p[p.index >= base_idx]
    pr = sel / float(sel.iloc[0]) * 100.0
    br, bret = None, None
    if bench is not None and len(bench.dropna()):
        b = bench.dropna()
        b = b[b.index >= base_idx]
        if len(b) and float(b.iloc[0]) > 0:
            br = b / float(b.iloc[0]) * 100.0
            bret = float(br.iloc[-1] / 100.0 - 1.0)
    port_ret = float(pr.iloc[-1] / 100.0 - 1.0)
    return pr, br, {"port_ret": port_ret, "bench_ret": bret,
                    "alpha_pts": (port_ret - bret) * 100 if bret is not None else None,
                    "start": base_idx, "full": full and key != "MAX"}


# ─────────────────────────────────────────────────────────────
# PORTADA
# ─────────────────────────────────────────────────────────────

def sparkline(values, color: str) -> tuple[str, float]:
    """SVG de área con degradado que se dibuja al cargar. Devuelve (html, y_final_en_%)."""
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) < 3:
        return "", 50.0
    W, H = 600, 130
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or 1.0
    pad = 0.14
    xs = np.linspace(0, W, len(v))
    ys = (1 - ((v - lo) / span) * (1 - 2 * pad) - pad) * H
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"0,{H} {pts} {W},{H}"
    rgb = RGB_GREEN if color == C_GREEN else RGB_RED
    svg = (f'<svg class="pm-spark" viewBox="0 0 {W} {H}">'
           f'<defs><linearGradient id="pmsg" x1="0" y1="0" x2="0" y2="1">'
           f'<stop offset="0%" stop-color="rgb({rgb})" stop-opacity="0.38"/>'
           f'<stop offset="100%" stop-color="rgb({rgb})" stop-opacity="0"/></linearGradient></defs>'
           f'<polygon class="pm-spark-area" points="{area}" fill="url(#pmsg)"/>'
           f'<polyline class="pm-spark-line" points="{pts}" fill="none" stroke="{color}" stroke-width="2.6" '
           f'stroke-linejoin="round" stroke-linecap="round" pathLength="1"/></svg>')
    return svg, float(ys[-1] / H * 100)


def _gauge(frac: float, color: str) -> str:
    f = max(0.04, min(1.0, frac))
    return f'<span class="pm-gauge"><i style="width:{f * 100:.0f}%;background:{color};"></i></span>'


def _chip(label_html: str, value: str, color: str, frac: float, d: int) -> str:
    return (f'<div class="pm-chip" style="--d:{d}ms;"><span class="pm-chip-k">{label_html}</span>'
            f'<span class="pm-chip-v" style="color:{color};">{value}</span>{_gauge(frac, color)}</div>')


def _tile(label: str, value: str, sub: str, color: str, d: int, extra: str = "", title: str = "") -> str:
    tip = f' title="{title}"' if title else ""
    return (f'<div class="pm-tile"{tip} style="--c:{color};--d:{d}ms;"><div class="pm-tile-main"><span class="pm-tile-k">{label}</span>'
            f'<span class="pm-serif pm-tile-v" style="color:{color};">{value}</span>'
            f'<span class="pm-tile-s" style="color:{color};">{sub}</span></div>'
            f'<div class="pm-tile-viz">{extra}</div></div>')


def _mini(label: str, value: str, color: str, frac: float | None = None) -> str:
    bar = (f'<i style="width:{max(3.0, min(100.0, frac * 100)):.0f}%;background:{color};"></i>'
           if frac is not None else "<i></i>")
    return f'<span class="pm-mini"><em>{label}</em>{bar}<b style="color:{color};">{value}</b></span>'


def _pnl_tile(total_pnl: float | None, total_ret: float | None, viz: str, est: bool, reason: str) -> str:
    """Tarjeta de P&L total: medido sobre aportaciones netas. Sin aportaciones medibles muestra «—» y por qué."""
    if total_pnl is None or total_ret is None:
        why = html.escape(reason or "sin aportaciones registradas")
        return _tile("P&amp;L total", "—", "sin aportado neto medible", C_MUTED, 160, "", title=why)
    sub = f"{total_ret:+.2%} sobre aportado neto" + (" · estimado" if est else "")
    return _tile("P&amp;L total", f"{_arrow(total_pnl)} {_money(abs(total_pnl))}", sub, _sign_clr(total_pnl), 160, viz)


def hero_html(*, nav: float, fx: float, cost_total: float, cash: float | None, day_label: str,
              daily_usd: float, daily_pct: float, total_pnl: float | None, total_ret: float | None, bench: str,
              alpha_today: float, bench_today: float, risk: dict, n_pos: int,
              movers: tuple | None, spark_values=None, contrib: list | None = None,
              pnl_parts: tuple | None = None, pnl_est: bool = False, pnl_reason: str = "",
              cash_est: bool = False) -> str:
    """Portada: valor, mini-gráfica de los últimos 90 días, tres cifras clave y medidores de riesgo."""
    up = daily_usd >= 0
    glow = C_GREEN if up else C_RED
    sub = (f'<span>≈ {_USD}{nav * fx:,.0f} MXN</span><span class="pm-dot">·</span>'
           f'<span>Invertido {_USD}{cost_total:,.0f}</span>')
    if cash is not None:
        sub += f'<span class="pm-dot">·</span><span style="color:{C_BLUE};">Efectivo {_USD}{cash:,.2f}{" est." if cash_est else ""}</span>'
    mv = ""
    if movers:
        (bt, bp), (wt, wp) = movers
        mv = (f'<div class="pm-movers"><span class="pm-mv" style="--c:{C_GREEN};">▲ <b>{bt}</b> {bp:+.2%}</span>'
              f'<span class="pm-mv" style="--c:{C_RED};">▼ <b>{wt}</b> {wp:+.2%}</span>'
              f'<span class="pm-mv-k">mejor y peor de hoy</span></div>')
    spark, ycur = ("", 50.0)
    s_clr = C_GREEN
    s_lbl = ""
    if spark_values is not None and len(spark_values) >= 3:
        vals = list(spark_values)
        ret = vals[-1] / vals[0] - 1.0 if vals[0] else 0.0
        s_clr = _sign_clr(ret)
        spark, ycur = sparkline(vals, s_clr)
        s_lbl = (f'<div class="pm-spark-lbl"><span>ÚLTIMOS {len(vals)} DÍAS DE MERCADO</span>'
                 f'<b style="color:{s_clr};">{ret:+.1%}</b></div>')
    spark_block = (f'<div class="pm-hero2-spark">{s_lbl}<div class="pm-spark-box">{spark}'
                   f'<span class="pm-spark-dot" style="top:{ycur:.1f}%;--c:{s_clr};"></span></div></div>'
                   if spark else '<div class="pm-hero2-spark"></div>')

    mx = max(abs(daily_pct), abs(bench_today), 1e-9)
    vs = (_mini("Tú", f"{daily_pct:+.2%}", _sign_clr(daily_pct), abs(daily_pct) / mx)
          + _mini(html.escape(bench), f"{bench_today:+.2%}", _sign_clr(bench_today), abs(bench_today) / mx)
          + _mini("Dif.", f"{alpha_today * 100:+.2f} pts", _sign_clr(alpha_today), None))
    day_viz = ""
    if contrib:                       # [(ticker, $ del día)] ya ordenado de mayor a menor aporte absoluto
        cm = max(abs(v) for _, v in contrib) or 1e-9
        day_viz = "".join(_mini(html.escape(str(t)), _money(v, True), _sign_clr(v), abs(v) / cm) for t, v in contrib)
    pnl_viz = ""
    if pnl_parts:                     # (no realizado, realizado, dividendos)
        pm_ = max(abs(x) for x in pnl_parts) or 1e-9
        pnl_viz = "".join(_mini(k, _money(v, True), _sign_clr(v), abs(v) / pm_)
                          for k, v in zip(("No realizado", "Realizado", "Dividendos", "Ajustes broker"), pnl_parts))
    tiles = "".join([
        _tile(html.escape(day_label), f"{_arrow(daily_usd)} {_money(abs(daily_usd))}", f"{daily_pct:+.2%}",
              _sign_clr(daily_usd), 80, day_viz),
        _pnl_tile(total_pnl, total_ret, pnl_viz, pnl_est, pnl_reason),
        _tile(f"vs {bench} hoy", f"{alpha_today:+.2%}", f"{bench}: {bench_today:+.2%}", _sign_clr(alpha_today), 240, vs),
    ])
    sh, av, mdd, v95, beta = (risk.get("sh", 0) or 0), (risk.get("av", 0) or 0), (risk.get("mdd", 0) or 0), \
        (risk.get("v95", 0) or 0), risk.get("beta")
    sh_c = C_GREEN if sh > 1 else (C_GOLD if sh > 0 else C_RED)
    beta_v = float(beta) if isinstance(beta, (int, float)) else None
    chips = "".join([
        _chip(gl("Sharpe", "Sharpe 1A"), f"{sh:.2f}", sh_c, sh / 3, 320),
        _chip(gl("Volatilidad", "Vol. 1A"), f"{av:.1%}", C_GOLD, av / 0.5, 360),
        _chip(gl("Max DD", "Max DD 1A"), f"{mdd:.1%}", C_RED, abs(mdd) / 0.5, 400),
        _chip(gl("VaR", "VaR 95%"), f"{v95:.2%}", C_RED, abs(v95) / 0.05, 440),
        _chip(gl("Beta", "Beta"), "—" if beta_v is None else f"{beta_v:.2f}", C_PURPLE,
              (beta_v or 0) / 2, 480),
        _chip("Posiciones", str(n_pos), C_BLUE, n_pos / 20, 520),
    ])
    return (f'<div class="pm-hero2" style="--glow:{glow};"><div class="pm-hero2-fx"></div>'
            f'<div class="pm-hero2-main"><div class="pm-hero2-left">'
            f'<div class="pm-hero2-k"><span class="live-dot"></span>VALOR DE PORTAFOLIO</div>'
            f'<div class="pm-serif pm-hero2-nav">{_USD}{nav:,.2f}</div>'
            f'<div class="pm-hero2-sub">{sub}</div>{mv}</div>{spark_block}</div>'
            f'<div class="pm-tiles">{tiles}</div><div class="pm-chips">{chips}</div></div>')


# ─────────────────────────────────────────────────────────────
# CALENDARIO DE RENDIMIENTO MENSUAL
# ─────────────────────────────────────────────────────────────

def monthly_returns(series: pd.Series | None) -> dict:
    """{año: {mes: retorno}} a partir de una curva de valor (la misma cuenta para portafolio y benchmark)."""
    out: dict[int, dict[int, float]] = {}
    if series is None or len(series) <= 5:
        return out
    monthly = (series.pct_change().dropna() + 1).resample("ME").prod() - 1
    for ts, r in monthly.items():
        out.setdefault(ts.year, {})[ts.month] = float(r)
    return out


def _compound(returns) -> float:
    return float(np.prod([1 + r for r in returns]) - 1)


def _cmp_tiles(values: dict, year: int, tip: str, fmt) -> str:
    """Fila compacta de 12 meses (benchmark o diferencia); el color sigue el signo del valor."""
    tiles = ""
    for mo in range(1, 13):
        v = values.get(mo)
        if v is None:
            tiles += f'<div class="pm-mo sm empty"><i>{_MESES[mo - 1]}</i><b>—</b></div>'
            continue
        a = min(0.85, 0.16 + min(1.0, abs(v) / 0.10) * 0.69)
        rgb = RGB_GREEN if v >= 0 else RGB_RED
        tiles += (f'<div class="pm-mo sm" style="--tile:rgba({rgb},{a:.2f});--ink:{C_BG if a > 0.55 else C_TEXT};'
                  f'--c:{_sign_clr(v)};" title="{tip} · {_MESES[mo - 1]} {year}: {fmt(v)}">'
                  f'<i>{_MESES[mo - 1]}</i><b>{fmt(v)}</b></div>')
    return tiles


def calendar_html(data: dict, bench_data: dict | None = None, bench: str = "") -> str:
    """
    data = {año: {mes: retorno}}. Tarjeta con estadísticas y un mosaico de meses. Con `bench_data`
    (mismo formato) agrega bajo cada año la fila del benchmark y la diferencia en puntos.
    """
    if not data:
        return ""
    all_m = [(y, m, r) for y, ms in sorted(data.items()) for m, r in sorted(ms.items())]
    vals = [r for _, _, r in all_m]
    best = max(all_m, key=lambda x: x[2])
    worst = min(all_m, key=lambda x: x[2])
    pos = sum(1 for r in vals if r > 0)
    last_year = max(data)
    ytd = _compound(data[last_year].values())
    bench_data = bench_data or {}
    name = html.escape(bench)
    # Solo se comparan los meses que tienen dato en los dos
    common = {y: [m for m in sorted(ms) if m in bench_data.get(y, {})] for y, ms in data.items()}
    # racha actual de meses en la misma dirección
    streak, sgn = 0, (1 if all_m[-1][2] >= 0 else -1)
    for _, _, r in reversed(all_m):
        if (r >= 0) == (sgn > 0):
            streak += 1
        else:
            break
    stat = lambda k, v, c=C_TEXT: (f'<div class="pm-cal-st"><span>{k}</span><b style="color:{c};">{v}</b></div>')
    side = ('<div class="pm-cal-side">'
            + stat(f"Año {last_year}", f"{ytd:+.1%}", _sign_clr(ytd))
            + stat("Mejor mes", f"{_MESES[best[1] - 1]} {best[0] % 100:02d} · {best[2]:+.1%}", C_GREEN)
            + stat("Peor mes", f"{_MESES[worst[1] - 1]} {worst[0] % 100:02d} · {worst[2]:+.1%}", C_RED)
            + stat("Meses positivos", f"{pos} de {len(vals)} ({pos / len(vals):.0%})")
            + stat("Racha actual", f"{streak} {'al alza' if sgn > 0 else 'a la baja'}", _sign_clr(sgn)))
    n_common = sum(len(ms) for ms in common.values())
    if n_common:
        won = sum(1 for y, ms in common.items() for m in ms if data[y][m] > bench_data[y][m])
        if common[last_year]:
            diff = (_compound(data[last_year][m] for m in common[last_year])
                    - _compound(bench_data[last_year][m] for m in common[last_year]))
            side += stat(f"vs {name} {last_year}", f"{diff * 100:+.1f} pts", _sign_clr(diff))
        side += stat(f"Meses sobre {name}", f"{won} de {n_common} ({won / n_common:.0%})")
    side += '</div>'
    rows = ""
    i = 0
    for yr in sorted(data):
        tiles = ""
        for mo in range(1, 13):
            r = data[yr].get(mo)
            if r is None:
                tiles += f'<div class="pm-mo empty"><i>{_MESES[mo - 1]}</i><b>—</b></div>'
                continue
            a = min(0.85, 0.16 + min(1.0, abs(r) / 0.10) * 0.69)
            rgb = RGB_GREEN if r >= 0 else RGB_RED
            cls = "pm-mo" + (" best" if (yr, mo) == (best[0], best[1]) else "") + \
                  (" worst" if (yr, mo) == (worst[0], worst[1]) else "")
            ink = C_BG if a > 0.55 else C_TEXT
            tiles += (f'<div class="{cls}" style="--tile:rgba({rgb},{a:.2f});--ink:{ink};--c:{C_GREEN if r >= 0 else C_RED};'
                      f'--d:{i * 35}ms;" title="{_MESES[mo - 1]} {yr}: {r:+.2%}"><i>{_MESES[mo - 1]}</i>'
                      f'<b>{r:+.1%}</b></div>')
            i += 1
        y_ret = _compound(data[yr].values())
        block = (f'<div class="pm-cal-row"><span class="pm-cal-y">{yr}</span><div class="pm-cal-tiles">{tiles}</div>'
                 f'<span class="pm-cal-t" style="color:{_sign_clr(y_ret)};">{y_ret:+.1%}</span></div>')
        months = common.get(yr)
        if months:
            b_vals = {m: bench_data[yr][m] for m in months}
            d_vals = {m: data[yr][m] - bench_data[yr][m] for m in months}
            b_ret = _compound(b_vals.values())
            d_ret = _compound(data[yr][m] for m in months) - b_ret
            block += (f'<div class="pm-cal-row"><span class="pm-cal-y">{name}</span><div class="pm-cal-tiles">'
                      f'{_cmp_tiles(b_vals, yr, name, lambda v: f"{v:+.1%}")}</div>'
                      f'<span class="pm-cal-t" style="color:{_sign_clr(b_ret)};">{b_ret:+.1%}</span></div>'
                      f'<div class="pm-cal-row"><span class="pm-cal-y">Dif.</span><div class="pm-cal-tiles">'
                      f'{_cmp_tiles(d_vals, yr, f"Tú menos {name}, en puntos", lambda v: f"{v * 100:+.1f}")}</div>'
                      f'<span class="pm-cal-t" style="color:{_sign_clr(d_ret)};">{d_ret * 100:+.1f}</span></div>')
        rows += f'<div class="pm-cal-block">{block}</div>'
    return (f'<div class="pm-cal"><div class="pm-cal-k">RETORNOS MENSUALES</div>{side}'
            f'<div class="pm-cal-grid">{rows}</div></div>')


# ─────────────────────────────────────────────────────────────
# DONA DE COMPOSICIÓN
# ─────────────────────────────────────────────────────────────

def donut_html(df_live: pd.DataFrame, nav: float, colors: list, height: int = 420) -> str:
    """Dona animada + lista con peso (barra) y cambio del día de cada posición."""
    total = float(df_live["Valor"].sum())
    if total <= 0:
        return ""
    df = df_live.sort_values("Valor", ascending=False).reset_index(drop=True)
    cx = cy = 100
    R, ri = 90, 60
    angle = -90.0
    paths, rows = "", ""
    top = float(df["Valor"].iloc[0] / total)
    for i, r in df.iterrows():
        pct = float(r["Valor"] / total)
        sweep = pct * 360
        clr = colors[i % len(colors)]
        tick = html.escape(str(r["Emisora"]))
        a1, a2 = math.radians(angle + 0.8), math.radians(angle + sweep - 0.8)
        laf = 1 if sweep > 180 else 0
        pts = [(cx + R * math.cos(a1), cy + R * math.sin(a1)), (cx + R * math.cos(a2), cy + R * math.sin(a2)),
               (cx + ri * math.cos(a2), cy + ri * math.sin(a2)), (cx + ri * math.cos(a1), cy + ri * math.sin(a1))]
        d = (f"M{pts[0][0]:.1f} {pts[0][1]:.1f}A{R} {R} 0 {laf} 1 {pts[1][0]:.1f} {pts[1][1]:.1f}"
             f"L{pts[2][0]:.1f} {pts[2][1]:.1f}A{ri} {ri} 0 {laf} 0 {pts[3][0]:.1f} {pts[3][1]:.1f}Z")
        paths += (f'<path class="pm-seg" d="{d}" fill="{clr}" style="--d:{i * 60}ms;" data-i="{i}">'
                  f'<title>{tick} · {pct:.1%} · {_USD}{r["Valor"]:,.0f}</title></path>')
        chg = float(r.get("Var. Día %", 0.0) or 0.0)
        logo = f"https://assets.parqet.com/logos/symbol/{tick.upper()}"
        rows += (f'<div class="pm-leg" style="--d:{i * 45}ms;" data-i="{i}"><span class="pm-leg-dot" style="background:{clr};"></span>'
                 f'<img src="{logo}" width="22" height="22" onerror="this.style.display=\'none\'">'
                 f'<span class="pm-leg-t">{tick}</span>'
                 f'<span class="pm-leg-bar"><i style="width:{pct / top * 100:.0f}%;background:{clr};"></i></span>'
                 f'<span class="pm-leg-p">{pct:.1%}</span>'
                 f'<span class="pm-leg-c" style="color:{_sign_clr(chg)};">{chg:+.1%}</span></div>')
        angle += sweep
    nav_str = f"${nav:,.0f}" if nav < 1_000_000 else f"${nav / 1000:.0f}K"
    top3 = float(df["Valor"].head(3).sum() / total)
    return (f'<div class="pm-donut" style="min-height:{height}px;"><div class="pm-donut-svg">'
            f'<svg viewBox="0 0 200 200">{paths}'
            f'<text x="100" y="94" text-anchor="middle" class="pm-d-nav">{nav_str.replace("$", "&#36;")}</text>'
            f'<text x="100" y="114" text-anchor="middle" class="pm-d-sub">{len(df)} activos</text></svg>'
            f'<div class="pm-donut-top3">Top 3 = <b>{top3:.0%}</b> del portafolio</div></div>'
            f'<div class="pm-leg-list"><div class="pm-leg-h"><span>COMPOSICIÓN</span><span>peso · hoy</span></div>'
            f'{rows}</div></div>')


# ─────────────────────────────────────────────────────────────
# P&L POR POSICIÓN — barras divergentes animadas
# ─────────────────────────────────────────────────────────────

def pnl_list_html(rows: list[dict], mode: str = "$", height: int = 420) -> str:
    """
    rows: [{Ticker, Total, Real, Unreal, Base}] (en $). mode '$' o '%' (Total / Base, el costo de todo lo
    comprado de esa posición). Barras desde el centro: verde a la derecha, rojo a la izquierda; la parte
    rayada es lo ya realizado cuando tiene el mismo signo que el total.
    """
    items = []
    for r in rows:
        if mode == "%":
            if not r.get("Base") or r["Base"] <= 0:
                continue
            val = r["Total"] / r["Base"] * 100
            items.append((r["Ticker"], val, r["Real"] / r["Base"] * 100, r["Unreal"] / r["Base"] * 100, r))
        else:
            items.append((r["Ticker"], r["Total"], r["Real"], r["Unreal"], r))
    if not items:
        return ""
    items.sort(key=lambda x: -x[1])
    mx = max(abs(x[1]) for x in items) or 1.0
    body = ""
    for i, (t, val, real, unreal, raw) in enumerate(items):
        w = abs(val) / mx * 100
        clr = _sign_clr(val)
        hatch = ""
        if real != 0 and (real >= 0) == (val >= 0) and abs(val) > 1e-9:
            hatch = f'<u style="width:{min(1.0, abs(real) / abs(val)) * 100:.0f}%;"></u>'
        txt = (f"{'+' if val >= 0 else '−'}{_USD}{abs(val):,.0f}" if mode == "$" else f"{val:+.1f}%")
        if mode == "$":
            tip = (f"{t}: no realizado {money(unreal, signed=True, dec=2)} · "
                   f"realizado {money(real, signed=True, dec=2)}")
        else:
            tip = f"{t}: no realizado {unreal:+,.2f}% · realizado {real:+,.2f}%"
        side = "pos" if val >= 0 else "neg"
        logo = f"https://assets.parqet.com/logos/symbol/{html.escape(str(t)).upper()}"
        bar = f'<span class="pm-pl-fill {side}" style="width:{max(w, 1.5):.1f}%;--c:{clr};--d:{i * 35}ms;">{hatch}</span>'
        body += (f'<div class="pm-pl-row" title="{html.escape(tip)}">'
                 f'<span class="pm-pl-t"><img src="{logo}" width="18" height="18" onerror="this.style.display=\'none\'">{html.escape(str(t))}</span>'
                 f'<span class="pm-pl-track"><span class="pm-pl-half l">{bar if side == "neg" else ""}</span>'
                 f'<span class="pm-pl-half r">{bar if side == "pos" else ""}</span></span>'
                 f'<span class="pm-pl-v" style="color:{clr};">{txt}</span></div>')
    tot = sum(x[1] for x in items) if mode == "$" else None
    foot = (f'<div class="pm-pl-foot"><span>Suma de posiciones</span><b style="color:{_sign_clr(tot)};">'
            f'{"+" if tot >= 0 else "−"}{_USD}{abs(tot):,.0f}</b></div>') if tot is not None else ""
    return (f'<div class="pm-pl" style="height:{height}px;"><div class="pm-pl-head"><span>P&amp;L POR POSICIÓN</span>'
            f'<span class="pm-pl-leg"><i class="solid"></i> no realizado <i class="hatch"></i> realizado (ventas)</span></div>'
            f'<div class="pm-pl-body">{body}</div>{foot}</div>')
