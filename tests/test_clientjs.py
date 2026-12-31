"""El script del cliente viaja dentro de `st.html(..., unsafe_allow_javascript=True)` (Streamlit >= 1.5x).

Streamlit lo pasa por DOMPurify, que descarta TODO el <script> si su texto contiene algo parecido a una
etiqueta (`<` seguido de letra, `/` o `!`), aunque sea dentro de un comentario o de una cadena. Si eso pasa
el script no corre y se pierden en silencio la barra fija, el modo privado y la animación de cifras."""

import re

from pmgr import clientjs


def test_script_sin_secuencias_tipo_etiqueta():
    # Mismo criterio que DOMPurify (SAFE_FOR_XML): /<[/\w!]/ en el contenido del script.
    malas = [(m.start(), clientjs._JS[max(0, m.start() - 25): m.start() + 25]) for m in re.finditer(r"<[/\w!]", clientjs._JS)]
    assert not malas, f"DOMPurify descartaría el script por: {malas}"


def test_script_no_cierra_la_etiqueta_script():
    assert "</script" not in clientjs._JS.lower()


def test_inject_usa_st_html_cuando_existe(monkeypatch):
    llamadas = []
    monkeypatch.setattr(clientjs, "_html_runs_js", lambda: True)
    monkeypatch.setattr(clientjs.st, "html", lambda body, **kw: llamadas.append((body, kw)))
    clientjs.inject_client_js(private=True)
    assert llamadas and llamadas[0][1].get("unsafe_allow_javascript") is True
    assert '"private": true' in llamadas[0][0] and '"mode": "main"' in llamadas[0][0]
