"""Cabecera de página en UNA sola línea: título · fecha · portafolio · estado del mercado ⓘ.

El detalle del mercado (hora de apertura o cierre, precios en vivo, futuros, próximo feriado, FOMC) va dentro del ⓘ:
se ve al pasar el cursor y, en celular, al TOCARLO (el script del cliente alterna la clase `pm-open`; sin él, el
CSS lo abre con el foco). El estado se refresca solo cada 60 s, igual que la barra anterior."""

from __future__ import annotations

import html as _html

import streamlit as st

from pmgr.config import _now_mx
from pmgr.mktcal import _fmt_dia
from pmgr.pages.market import market_status_summary

_INFO_ICON = ("<svg width='15' height='15' viewBox='0 0 16 16' fill='none' stroke='currentColor' stroke-width='1.3' "
              "stroke-linecap='round' aria-hidden='true'><circle cx='8' cy='8' r='6.6'/><path d='M8 7.2v4'/>"
              "<circle cx='8' cy='4.9' r='0.35' fill='currentColor'/></svg>")


def _sep() -> str:
    return "<span class='pm-sep'>·</span>"


def masthead_html(title: str, market: dict | None = None) -> str:
    """HTML de la cabecera. `market` = resultado de `market_status_summary()` (None → sin estado de mercado)."""
    pname = _html.escape(st.session_state.get("portfolio_name", "") or "sin guardar")
    parts = [f"<span class='pm-title'>{_html.escape(title)}</span>",
             f"{_sep()}<span class='pm-meta'>{_fmt_dia(_now_mx().date())}</span>",
             f"{_sep()}<span class='pm-meta pm-pf' title='Portafolio activo'>📁 <b>{pname}</b></span>"]
    if market:
        rows = "".join(f"<div>{r}</div>" for r in market["rows"])
        # estado + ⓘ en un solo grupo: si la línea se parte en celular, el ⓘ no se queda solo en otra línea
        parts.append(
            f"{_sep()}<span class='pm-mk'><span class='pm-mkt' style='--c:{market['color']};--rgb:{market['rgb']};'>"
            f"<span class='pm-dot'></span>{market['label']}</span>"
            f"<span class='pm-info' tabindex='0' role='button' aria-label='Detalle del mercado'>{_INFO_ICON}"
            f"<span class='pm-tip' role='tooltip'>{rows}</span></span></span>")
    return f"<div class='pm-masthead'>{''.join(parts)}</div>"


@st.fragment(run_every=60)
def render_header(title: str) -> None:
    """Cabecera con el estado del mercado (se refresca sola cada minuto)."""
    st.markdown(masthead_html(title, market_status_summary()), unsafe_allow_html=True)


def render_header_plain(title: str) -> None:
    """Cabecera sin estado de mercado (pantalla de bienvenida)."""
    st.markdown(masthead_html(title), unsafe_allow_html=True)
