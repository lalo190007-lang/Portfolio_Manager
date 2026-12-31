"""Fase 1 · Paso 2: cabecera de una línea (con el estado del mercado en un ⓘ que se abre tocando) y avisos
informativos agrupados en «N avisos». Lo urgente (alertas de precio) sigue visible y el envío a Telegram no cambia."""

from streamlit.testing.v1 import AppTest


def _grupos(at):
    """Los expanders de la página. (AppTest de Streamlit 1.51 clasifica un expander con `icon` como «status».)"""
    return list(at.expander) + list(at.status)


def _run(fn, timeout=30):
    at = AppTest.from_function(fn, default_timeout=timeout)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


# ── «N avisos» ─────────────────────────────────────────────────

def _app_con_avisos():
    import streamlit as st
    from pmgr import notices
    notices.open_slot()
    st.markdown("CONTENIDO DE LA PAGINA")
    notices.add_notice("a", "primer aviso")
    notices.add_notice("b", "segundo aviso con \\$12")
    notices.add_notice("a", "duplicado: no cuenta")          # mismo id: una sola vez
    notices.flush()


def test_los_avisos_se_agrupan_en_un_expander_cerrado():
    at = _run(_app_con_avisos)
    assert [e.label for e in _grupos(at)] == ["2 avisos"]
    ex = _grupos(at)[0]
    assert ex.proto.expanded is False
    textos = [m.value for m in ex.markdown]
    assert textos == ["primer aviso", "segundo aviso con \\$12"]


def _app_sin_avisos():
    import streamlit as st
    from pmgr import notices
    notices.open_slot()
    st.markdown("CONTENIDO")
    notices.flush()


def test_sin_avisos_no_se_dibuja_nada():
    at = _run(_app_sin_avisos)
    assert len(_grupos(at)) == 0


def _app_un_aviso_suelto():
    from pmgr import notices
    notices.add_notice("x", "aviso fuera del flujo de la cabecera")     # sin open_slot: no se pierde


def test_un_aviso_fuera_del_flujo_se_dibuja_en_el_acto():
    at = _run(_app_un_aviso_suelto)
    assert [e.label for e in _grupos(at)] == ["1 aviso"]
    assert _grupos(at)[0].markdown[0].value == "aviso fuera del flujo de la cabecera"


def _app_aviso_con_boton():
    import streamlit as st
    from pmgr import notices

    def _clic():
        st.session_state["clic"] = True

    notices.open_slot()
    notices.add_notice("est", "\u25cf 2 dep\u00f3sito(s) **estimados**", action=("Corregir \u2192", "perf_fix_est", _clic))
    notices.flush()
    st.write("clic:", st.session_state.get("clic", False))


def test_el_boton_corregir_sigue_funcionando_dentro_del_aviso():
    at = _run(_app_aviso_con_boton)
    btn = at.button(key="perf_fix_est")
    assert btn.label == "Corregir →"
    btn.click().run()
    assert at.session_state["clic"] is True


# ── lo urgente sigue visible; lo informativo se agrupa; Telegram no cambia ──

def _app_banner():
    import streamlit as st
    from pmgr import alerts, notices
    enviadas = []
    alerts.notify_alerts = lambda t: enviadas.append([a["type"] for a in t])
    notices.open_slot()
    alerts.render_alerts_banner([
        {"ticker": "KR", "type": "price_above", "message": "\U0001F4C8 **KR** super\u00f3 $1.00 \u2192 cotiza $290.00", "severity": "success"},
        {"ticker": "PORTAFOLIO", "type": "rebalance_drift", "severity": "warning",
         "message": "\u2696 **Rebalanceo:** tu portafolio se desvi\u00f3 (\u00b15 pts): KR +58.9 pts."},
        {"ticker": "PORTAFOLIO", "type": "rebalance_age", "severity": "info",
         "message": "\U0001F5D3 **Rebalanceo:** hace **278 d\u00edas** que no compras ni vendes."},
    ])
    notices.flush()
    st.session_state["enviadas"] = enviadas


def test_alerta_de_precio_visible_y_recordatorios_agrupados():
    at = _run(_app_banner)
    chips = [m.value for m in at.markdown if "KR</b> superó" in m.value]
    assert len(chips) == 1 and "rebalance" not in chips[0].lower()
    assert [e.label for e in _grupos(at)] == ["2 avisos"]
    dentro = " ".join(m.value for m in _grupos(at)[0].markdown)
    assert "se desvió" in dentro and "278 días" in dentro
    # a Telegram sigue yendo todo lo disparado
    assert at.session_state["enviadas"] == [["price_above", "rebalance_drift", "rebalance_age"]]


# ── cabecera de una línea ──────────────────────────────────────

def _mercado():
    return {"status": "open", "label": "ABIERTO", "color": "#3fbf8f", "rgb": "63,191,143",
            "rows": ["Cierra en <b>4 h 00 min</b> · 15:00 CDMX (16:00 NY)", "Precios en vivo"]}


def test_cabecera_en_una_linea_con_titulo_fecha_portafolio_y_mercado(monkeypatch):
    import streamlit as st
    from pmgr.pages import header
    monkeypatch.setattr(st, "session_state", {"portfolio_name": "Real <b>"})
    h = header.masthead_html("Performance", _mercado())
    assert h.count("pm-masthead") == 1 and "pm-kicker" not in h         # ya no hay rótulo de sección aparte
    assert "Performance" in h and "ABIERTO" in h
    assert "Real &lt;b&gt;" in h and "Real <b>" not in h                # el nombre del portafolio se escapa
    assert "pm-info" in h and "tabindex='0'" in h and "role='button'" in h
    assert "Cierra en <b>4 h 00 min</b>" in h                          # el detalle va dentro del ⓘ
    assert "pm-tip" in h


def test_cabecera_sin_mercado_no_trae_el_info(monkeypatch):
    import streamlit as st
    from pmgr.pages import header
    monkeypatch.setattr(st, "session_state", {})
    h = header.masthead_html("Construir")
    assert "sin guardar" in h and "pm-info" not in h and "pm-mkt" not in h


def test_el_info_se_abre_al_tocar():
    """En celular no hay cursor: el script alterna `pm-open` al tocar y el CSS lo muestra."""
    from pmgr import clientjs
    from pmgr.theme import GLOBAL_CSS
    assert ".pm-info" in clientjs._JS and "pm-open" in clientjs._JS and "'click'" in clientjs._JS
    assert ".pm-info.pm-open .pm-tip" in GLOBAL_CSS
    assert "(hover: hover)" in GLOBAL_CSS                               # con cursor, también se abre al pasar por encima
    assert "data-pm-ready" in GLOBAL_CSS                                # sin el script, se abre con el foco
