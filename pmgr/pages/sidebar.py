"""Página: sidebar"""

import os
import json
import warnings
import traceback
from datetime import datetime, timedelta, date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import yfinance as yf
import requests
from io import StringIO

from pmgr.alerts import (
    _TG_FILE,
    _telegram_config,
    send_telegram,
)
from pmgr.config import (
    _ANTHROPIC_KEY_FILE,
    _BANXICO_TOKEN_FILE,
)
from pmgr.data import (
    fetch_cetes_rate,
    fetch_tbill_rate,
    get_usd_mxn,
)
from pmgr.engine import (
    holdings_df,
)
from pmgr.storage import (
    _GIST_PF_PREFIX,
    _GITHUB_GIST_ID_FILE,
    _GITHUB_TOKEN_FILE,
    _gist_create,
    _gist_find_existing,
    _gist_get_files,
    _load_anthropic_key,
    _load_banxico_token,
    _load_gist_id,
    _load_github_token,
    _write_credential,
)
from pmgr.glossary import (
    glossary_rows,
)
from pmgr.privacy import (
    is_private,
)
from pmgr.theme import (
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_LINE,
    C_MUTED,
    C_TEXT,
    C_TEXT2,
    FONT_MONO,
    RGB_GOLD,
    RGB_GREEN,
    RGB_TEXT,
)


def _compute_rf_rate() -> None:
    """Tasa libre de riesgo única para TODA la app (se calcula aunque el panel esté oculto)."""
    tok = _load_banxico_token() or st.session_state.get("banxico_token", "")
    cetes = fetch_cetes_rate(tok)[0] if tok else 0.09
    tbill = fetch_tbill_rate()[0]
    use_tbill = str(st.session_state.get("rf_source", "T-Bill")).startswith("T-Bill")
    st.session_state["rf_rate"] = tbill if use_tbill else cetes


def _sidebar_settings() -> None:
    # ── API Key de Anthropic ──────────────────────────────────
    st.sidebar.markdown("#### 🤖 Claude AI")
    _ak_from_secrets = bool(_load_anthropic_key())

    if _ak_from_secrets:
        # Viene de Streamlit Secrets — solo mostrar estado
        st.sidebar.markdown(
            f"<div style='background:rgba({RGB_GREEN},0.07);border:1px solid rgba({RGB_GREEN},0.2);"
            f"border-radius:10px;padding:8px 12px;font-size:0.78rem;color:{C_GREEN};"
            f"font-family:{FONT_MONO};'>✓ API Key configurada via Secrets</div>",
            unsafe_allow_html=True,
        )
    else:
        # Sin Secrets — mostrar input (útil en local)
        api_key_input = st.sidebar.text_input(
            "Anthropic API Key:",
            value=st.session_state.get("anthropic_api_key", ""),
            type="password",
            placeholder="sk-ant-api03-...",
            help="Solo necesario si corres la app localmente.",
            key="_api_key_raw",
        )
        if st.sidebar.button("💾 Guardar API Key", width="stretch", key="_save_key"):
            cleaned = api_key_input.strip().strip('"').strip("'")
            if cleaned.startswith("sk-ant"):
                st.session_state["anthropic_api_key"] = cleaned
                _write_credential(_ANTHROPIC_KEY_FILE, cleaned)
                st.sidebar.success("✓ Key guardada")
            elif cleaned:
                st.sidebar.error("Debe empezar con 'sk-ant-...'")
            else:
                st.session_state["anthropic_api_key"] = ""
                _write_credential(_ANTHROPIC_KEY_FILE, "")
                st.sidebar.warning("Key borrada")
        st.sidebar.caption("En producción usa Streamlit Secrets.")

    st.sidebar.divider()

    # ── GitHub Gist — Persistencia en la nube ────────────────
    st.sidebar.markdown("#### ☁️ GitHub · Nube")
    _gh_token = _load_github_token()
    _gh_gist_id = _load_gist_id()

    if _gh_token and _gh_gist_id:
        # Contar portafolios en el Gist
        _gist_files = _gist_get_files()
        _pf_count = sum(1 for f in _gist_files if f.startswith(_GIST_PF_PREFIX))
        _gist_id_short = _gh_gist_id[:8] + "…"
        # Verificar si ya está guardado en Secrets (no necesita recordatorio)
        _gist_id_in_secrets = False
        try:
            _gist_id_in_secrets = bool(st.secrets.get("GITHUB_GIST_ID", ""))
        except Exception:
            pass
        _token_in_secrets = False
        try:
            _token_in_secrets = bool(st.secrets.get("GITHUB_TOKEN", ""))
        except Exception:
            pass
        _needs_secrets_tip = not (_gist_id_in_secrets and _token_in_secrets)
        st.sidebar.markdown(
            f"<div style='background:rgba({RGB_GREEN},0.07);border:1px solid "
            f"rgba({RGB_GREEN},0.2);border-radius:10px;padding:10px 12px;'>"
            f"<div style='font-size:0.6rem;color:{C_MUTED};font-family:{FONT_MONO};"
            f"text-transform:uppercase;letter-spacing:.8px;'>GITHUB GIST · CONECTADO</div>"
            f"<div style='font-size:1rem;font-weight:700;color:{C_GREEN};"
            f"font-family:{FONT_MONO};margin-top:3px;'>"
            f"✓ {_pf_count} portafolio{'s' if _pf_count != 1 else ''}</div>"
            f"<div style='font-size:0.68rem;color:{C_DIM};font-family:{FONT_MONO};"
            f"margin-top:2px;'>ID: {_gist_id_short}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if _needs_secrets_tip:
            st.sidebar.markdown(
                f"<div style='background:rgba({RGB_GOLD},0.06);border:1px solid rgba({RGB_GOLD},0.18);"
                "border-radius:8px;padding:8px 10px;margin-top:6px;font-size:0.68rem;"
                f"color:{C_GOLD};font-family:{FONT_MONO};'>"
                "⚠️ <b>Para no volver a perder datos:</b><br>"
                "Agrega en Streamlit Secrets:<br>"
                f"<code style='color:{C_TEXT2};font-size:0.65rem;'>GITHUB_TOKEN = \"ghp_...\"</code><br>"
                f"<code style='color:{C_TEXT2};font-size:0.65rem;'>GITHUB_GIST_ID = \"{_gh_gist_id}\"</code>"
                "</div>",
                unsafe_allow_html=True,
            )
        _sync_n = st.session_state.pop("_gist_sync_count", 0)
        if _sync_n:
            st.sidebar.success(f"☁️ {_sync_n} portafolio(s) restaurado(s) desde GitHub")
        if st.sidebar.button("🗑 Cambiar token GitHub", key="_del_gh",
                             width="stretch"):
            _write_credential(_GITHUB_TOKEN_FILE, "")
            _write_credential(_GITHUB_GIST_ID_FILE, "")
            st.session_state.pop("_gist_synced", None)
            st.rerun()
    elif _gh_token and not _gh_gist_id:
        # Token OK pero sin Gist ID — buscar uno existente primero antes de crear
        with st.sidebar:
            with st.spinner("Buscando Gist existente..."):
                _found_id = _gist_find_existing()
            if _found_id:
                st.session_state.pop("_gist_synced", None)
                st.rerun()
            else:
                with st.spinner("Creando Gist nuevo..."):
                    _new_id = _gist_create()
                if _new_id:
                    st.session_state.pop("_gist_synced", None)
                    st.rerun()
                else:
                    st.error("No se pudo crear el Gist. Verifica el token.")
    else:
        st.sidebar.markdown(
            f"<div style='background:rgba({RGB_GOLD},0.06);border:1px solid rgba({RGB_GOLD},0.18);"
            f"border-radius:10px;padding:10px 12px;font-size:0.78rem;color:{C_GOLD};"
            f"font-family:{FONT_MONO};'>"
            "Sin GitHub — los datos se pierden al reiniciar.<br>"
            f"<span style='color:{C_MUTED};font-size:0.7rem;'>Agrega tu token para persistencia automática.</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        with st.sidebar.expander("⚙️ Configurar GitHub", expanded=False):
            _gh_input = st.text_input(
                "Personal Access Token:",
                placeholder="ghp_xxxxxxxxxxxx",
                type="password",
                key="_gh_tok_in",
                help="Necesita scope: gist",
            )
            if st.button("💾 Guardar y conectar", key="_save_gh",
                         width="stretch"):
                _t = _gh_input.strip()
                if _t.startswith("ghp_") or _t.startswith("github_pat_"):
                    _write_credential(_GITHUB_TOKEN_FILE, _t)
                    st.session_state.pop("_gist_synced", None)
                    st.success("✓ Token guardado — creando Gist...")
                    st.rerun()
                else:
                    st.error("El token debe empezar con ghp_ o github_pat_")
            st.caption("👉 github.com → Settings → Developer settings → Personal access tokens → scope: **gist**")

    st.sidebar.divider()

    # ── Tasa libre de riesgo — CETES 28D (Banxico) ───────────
    st.sidebar.markdown("#### 🏦 Banxico · CETES 28D")
    _bnx_token = _load_banxico_token() or st.session_state.get("banxico_token", "")
    _bnx_from_secrets = bool(_load_banxico_token())

    if _bnx_token:
        _cetes_rate, _cetes_fecha = fetch_cetes_rate(_bnx_token)
        st.session_state["rf_rate"] = _cetes_rate
        _rate_ok = _cetes_fecha != "fallback"
        if _rate_ok:
            st.sidebar.markdown(
                f"<div style='background:rgba({RGB_GREEN},0.07);border:1px solid "
                f"rgba({RGB_GREEN},0.2);border-radius:10px;padding:10px 12px;'>"
                f"<div style='font-size:0.6rem;color:{C_MUTED};font-family:{FONT_MONO};"
                f"text-transform:uppercase;letter-spacing:.8px;'>CETES 28D · {_cetes_fecha}</div>"
                f"<div style='font-size:1.4rem;font-weight:800;color:{C_GREEN};"
                f"font-family:{FONT_MONO};letter-spacing:-1px;'>{_cetes_rate*100:.2f}%</div>"
                f"<div style='font-size:0.68rem;color:{C_MUTED};font-family:{FONT_MONO};"
                f"margin-top:2px;'>{'via Secrets' if _bnx_from_secrets else 'Tasa libre de riesgo'} · Banxico SIE</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.sidebar.warning(f"Banxico no respondió — usando {_cetes_rate*100:.1f}% por defecto.")
        # Solo mostrar botón de cambio si NO viene de Secrets
        if not _bnx_from_secrets:
            if st.sidebar.button("🗑 Cambiar token Banxico", key="_del_bnx",
                                 width="stretch"):
                st.session_state["banxico_token"] = ""
                _write_credential(_BANXICO_TOKEN_FILE, "")
                st.rerun()
    else:
        st.session_state["rf_rate"] = 0.09
        st.sidebar.markdown(
            f"<div style='background:rgba({RGB_GOLD},0.06);border:1px solid rgba({RGB_GOLD},0.18);"
            f"border-radius:10px;padding:10px 12px;font-size:0.78rem;color:{C_GOLD};"
            f"font-family:{FONT_MONO};'>"
            "Sin token Banxico — usando 9.0% por defecto.<br>"
            f"<span style='color:{C_MUTED};font-size:0.7rem;'>Agrega BANXICO_TOKEN en Streamlit Secrets.</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        # Input solo para uso local
        with st.sidebar.expander("⚙️ Configurar token (local)", expanded=False):
            _bnx_input = st.text_input(
                "Token Banxico SIE:",
                placeholder="Pega tu token aquí…",
                type="password",
                key="_bnx_raw",
            )
            if st.button("💾 Guardar", key="_save_bnx", width="stretch"):
                _tok = _bnx_input.strip()
                if len(_tok) > 10:
                    st.session_state["banxico_token"] = _tok
                    _write_credential(_BANXICO_TOKEN_FILE, _tok)
                    fetch_cetes_rate.clear()
                    st.success("✓ Token guardado")
                    st.rerun()
                else:
                    st.error("Token demasiado corto.")
            st.caption("👉 banxico.org.mx/SieAPIRest → Obtener token (gratis)")

    # ── Tasa libre de riesgo única para TODA la app ──────────
    _cetes_val = float(st.session_state.get("rf_rate", 0.09))   # calculada arriba
    _tb_val, _tb_date = fetch_tbill_rate()
    _rf_src = st.sidebar.radio(
        "Tasa libre de riesgo (Sharpe, Sortino):",
        ["T-Bill EE.UU. (USD)", "CETES 28D (MXN)"],
        key="rf_source",
        help="Tu portafolio está en dólares: la referencia correcta es el T-Bill. "
             "CETES sirve si quieres comparar contra lo que ganarías en pesos sin riesgo.",
    )
    st.session_state["rf_rate"] = _tb_val if _rf_src.startswith("T-Bill") else _cetes_val
    st.sidebar.caption(
        f"Usando **{st.session_state['rf_rate']*100:.2f}%** anual"
        + (f" · T-Bill {_tb_date}" if _rf_src.startswith("T-Bill") and _tb_date != "fallback" else "")
    )



    # ── Telegram ─────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.markdown("#### 📲 Telegram · Alertas")
    _tg_tok, _tg_chat = _telegram_config()
    if _tg_tok and _tg_chat:
        st.sidebar.caption("✓ Conectado. Las alertas nuevas se envían una vez al día "
                           "cuando abres la app.")
        _tg1, _tg2 = st.sidebar.columns(2)
        with _tg1:
            if st.button("Probar", key="_tg_test", width="stretch"):
                ok = send_telegram("✅ Portfolio Manager conectado.")
                st.toast("Mensaje enviado" if ok else "No se pudo enviar — revisa token y chat ID")
        with _tg2:
            if st.button("Desconectar", key="_tg_del", width="stretch"):
                _write_credential(_TG_FILE, "")
                st.rerun()
    else:
        _tg_t = st.sidebar.text_input("Bot token:", type="password", key="_tg_tok_in",
                                      placeholder="123456:ABC…")
        _tg_c = st.sidebar.text_input("Chat ID:", key="_tg_chat_in", placeholder="123456789")
        if st.sidebar.button("💾 Guardar Telegram", key="_tg_save", width="stretch"):
            if ":" in _tg_t and _tg_c.strip().lstrip("-").isdigit():
                _write_credential(_TG_FILE, f"{_tg_t.strip()}|{_tg_c.strip()}")
                st.rerun()
            else:
                st.sidebar.error("Token o chat ID inválidos.")
        st.sidebar.caption("Crea un bot con @BotFather y obtén tu chat ID con @userinfobot. "
                           "En la nube usa Secrets: TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID.")


def _sidebar_glossary() -> None:
    """Panel "Glosario": qué significa cada término, con buscador."""
    with st.sidebar.expander("📖 Glosario"):
        q = st.text_input("Buscar término", key="gloss_q", placeholder="Sharpe, beta, VaR…",
                          label_visibility="collapsed").strip().lower()
        rows = [(t, d) for t, d in glossary_rows() if not q or q in t.lower() or q in d.lower()]
        if not rows:
            st.caption("Sin resultados.")
        for t, d in rows:
            st.markdown(f"**{t}** — {d}")


def sidebar() -> None:
    _compute_rf_rate()
    fx    = get_usd_mxn()
    pname = st.session_state.get("portfolio_name", "")
    n_pos = len(holdings_df())
    bench = st.session_state.get("benchmark", "SPY")

    if pname:
        _saved_at = st.session_state.get("_last_saved_at")
        _save_txt = (f"☁️ guardado {_saved_at}" if _saved_at else "☁️ guardado automático")
        st.sidebar.markdown(f"""
<div style="background:rgba({RGB_TEXT},0.03);border:1px solid rgba({RGB_TEXT},0.07);
            border-radius:12px;padding:12px 14px;margin-top:4px;">
  <div style="font-size:0.58rem;font-weight:700;letter-spacing:1.5px;color:{C_DIM};
              text-transform:uppercase;font-family:{FONT_MONO};margin-bottom:8px;">
    PORTAFOLIO ACTIVO</div>
  <div style="font-family:{FONT_MONO};font-weight:800;font-size:0.95rem;
              color:{C_TEXT};margin-bottom:6px;">📁 {pname}</div>
  <div style="display:flex;justify-content:space-between;margin-top:2px;">
    <span style="font-size:0.75rem;color:{C_MUTED};font-family:{FONT_MONO};">
      {n_pos} posiciones · vs {bench}</span>
  </div>
  <div style="font-size:0.66rem;color:{C_GREEN};font-family:{FONT_MONO};margin-top:6px;">
    {_save_txt}</div>
</div>
        """, unsafe_allow_html=True)
    else:
        st.sidebar.markdown(f"""
<div style="background:rgba({RGB_GOLD},0.06);border:1px solid rgba({RGB_GOLD},0.2);
            border-radius:10px;padding:10px 12px;font-size:0.8rem;color:{C_GOLD};
            font-family:{FONT_MONO};">
  Sin portafolio guardado.<br>
  <span style="color:{C_MUTED};font-size:0.72rem;">
    Ve a <b style="color:{C_TEXT2};">💼 Portfolio</b>, ponle nombre y guarda.</span>
</div>
        """, unsafe_allow_html=True)
    if st.session_state.get("_autosave_error"):
        st.sidebar.error(f"No se pudo guardar: {st.session_state.pop('_autosave_error')}")

    rf = st.session_state.get("rf_rate", 0.04)
    rf_src = "T-Bill" if str(st.session_state.get("rf_source", "T-Bill")).startswith("T-Bill") else "CETES"
    st.sidebar.caption(f"USD/MXN **${fx:,.2f}** · Libre de riesgo **{rf*100:.2f}%** ({rf_src})")

    st.sidebar.toggle("🕶 Modo privado (sin montos)", key="private_mode",
                      help="Oculta los montos en dólares y bloquea las páginas que editan datos (Portfolio, "
                           "Rebalanceo, Alertas): para enseñar tu portafolio. Es un modo de presentación, no una "
                           "contraseña. Para abrir la app ya en este modo agrega ?privado=1 al enlace.")
    if not is_private() and st.sidebar.toggle("⚙️ Configuración (IA, GitHub, tasas)", key="show_settings",
                                              help="Claves de API, respaldo en GitHub y tasa libre de riesgo"):
        st.sidebar.divider()
        _sidebar_settings()
        _compute_rf_rate()
    _sidebar_glossary()

    st.sidebar.markdown(
        f"<div style='font-size:0.65rem;color:{C_LINE};font-family:{FONT_MONO};"
        "text-align:center;margin-top:18px;'>Portfolio Manager · v3.0</div>",
        unsafe_allow_html=True,
    )
