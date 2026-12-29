"""Modo privado: presentación sin montos y de solo lectura.

IMPORTANTE: es un modo de PRESENTACIÓN, no un control de acceso. Oculta los montos en pantalla y bloquea
las páginas que editan datos, pero no protege el enlace de la app: quien tenga el enlace puede apagarlo.
Para restringir quién abre la app usa los permisos de Streamlit Cloud (Share → solo personas invitadas)."""

from __future__ import annotations

import streamlit as st

# Páginas que se ocultan en modo privado (editan datos o están llenas de montos de operaciones)
READONLY_HIDDEN_PAGES = {"portfolio", "construir", "rebalanceo", "alertas"}
_TRUE = {"1", "true", "si", "sí", "yes", "on"}


def is_private() -> bool:
    return bool(st.session_state.get("private_mode", False))


def init_private_from_url() -> None:
    """Primera carga: `?privado=1` en el enlace abre la app directamente en modo privado."""
    if "private_mode" in st.session_state:
        return
    try:
        val = str(st.query_params.get("privado", "")).strip().lower()
    except Exception:
        val = ""
    st.session_state["private_mode"] = val in _TRUE


def private_css() -> str:
    """Mientras el script del navegador no haya enmascarado los montos, el contenido no se muestra
    (evita que se vea un instante sin máscara al cargar o al activar el modo)."""
    return ("<style>"
            "html:not([data-pm-ready]) [data-testid='stMain'] > * { visibility: hidden; }"
            "html:not([data-pm-ready]) [data-testid='stMain']::before { content: 'Activando modo privado…';"
            " display: block; padding: 2rem; font-family: var(--mono); color: var(--text-dim); }"
            "</style>")


def visible_pages(pages: list) -> list:
    """Filtra las páginas según el modo (cada página es una tupla cuyo último elemento es su url_path)."""
    if not is_private():
        return list(pages)
    return [p for p in pages if p[-1] not in READONLY_HIDDEN_PAGES]
