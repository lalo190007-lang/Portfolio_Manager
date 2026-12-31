"""Avisos informativos agrupados en una sola línea «N avisos» (que se abre al tocarla).

Las páginas llaman a `add_notice(...)` donde antes dibujaban un `st.info` / `st.caption` y el aviso se junta con
los demás en un expander cerrado, justo bajo la cabecera. Lo urgente (alertas de precio disparadas, precios
desactualizados con su botón «Reintentar», fallas de datos) NO pasa por aquí: sigue visible donde estaba.

Cómo funciona: `portfolio_manager.py` reserva un hueco bajo la cabecera con `open_slot()` ANTES de correr la página
y lo llena con `flush()` DESPUÉS (cuando ya se sabe cuántos avisos hay). Si `add_notice` se llama fuera de ese
flujo (una prueba, un script suelto) el aviso se dibuja al instante en su propio expander: nunca se pierde."""

from __future__ import annotations

from typing import Callable

import streamlit as st

_SLOT = "_pm_notice_slot"
_ITEMS = "_pm_notice_items"


def open_slot() -> None:
    """Reserva el hueco de los avisos (bajo la cabecera) y vacía la lista de esta ejecución."""
    st.session_state[_ITEMS] = []
    # key fija: el CSS oculta el hueco cuando queda vacío para que no agregue espacio
    st.session_state[_SLOT] = st.container(key="pm_notices")


def _active() -> bool:
    return _SLOT in st.session_state and _ITEMS in st.session_state


def add_notice(nid: str, text: str, action: tuple[str, str, Callable[[], None]] | None = None) -> None:
    """Registra un aviso. `nid` evita duplicados (el mismo aviso desde dos lugares cuenta una vez); `text` es
    markdown (ya con «$» escapado si hace falta); `action` = (etiqueta, key del botón, función al hacer clic)."""
    if not text:
        return
    if not _active():
        _draw([{"id": nid, "text": text, "action": action}])
        return
    items: list[dict] = st.session_state[_ITEMS]
    if any(i["id"] == nid for i in items):
        return
    items.append({"id": nid, "text": text, "action": action})


def _label(n: int) -> str:
    return f"{n} aviso" if n == 1 else f"{n} avisos"


def _draw(items: list[dict]) -> None:
    with st.expander(_label(len(items)), expanded=False, icon=":material/info:"):
        for it in items:
            st.markdown(it["text"])
            if it["action"]:
                label, key, fn = it["action"]
                if st.button(label, type="tertiary", key=key):
                    fn()


def flush() -> None:
    """Dibuja los avisos juntados en esta ejecución dentro del hueco reservado (si no hubo ninguno, no dibuja nada)."""
    if not _active():
        return
    items = st.session_state.pop(_ITEMS, [])
    slot = st.session_state.pop(_SLOT, None)
    if items and slot is not None:
        with slot:
            _draw(items)
