"""Glosario: qué significa cada término financiero de la app (se muestra al pasar el cursor).

Sin dependencias: lo usan `theme.kpi_card` / `theme.section` para envolver automáticamente
el nombre de una métrica con su explicación, y el panel "Glosario" de la barra lateral."""

from __future__ import annotations

import html
import re
import unicodedata

# Término → explicación corta (para quien no es del medio). Las claves se buscan sin acentos ni mayúsculas.
TERMS: dict[str, str] = {
    "Sharpe": "Cuánto rinde tu portafolio por cada unidad de riesgo (volatilidad), por encima de la tasa libre de "
              "riesgo. Más de 1 es bueno; más de 2, muy bueno; negativo = rindió menos que no arriesgar.",
    "Sortino": "Como el Sharpe, pero solo castiga las caídas (no las subidas fuertes). Útil porque subir mucho no es riesgo.",
    "Calmar": "Rendimiento anual dividido entre la peor caída histórica. Mide cuánto ganas por cada punto que llegaste a perder.",
    "Beta": "Cuánto se mueve tu portafolio cuando se mueve el índice. 1 = igual; 1.5 = 50 % más que el índice; "
            "0.5 = la mitad.",
    "Alfa": "Rendimiento extra que no se explica solo por seguir al mercado. Positivo = le ganaste al índice "
            "con tus decisiones; negativo = te quedaste abajo.",
    "Alfa de Jensen": "Rendimiento por encima de lo que se esperaría dado el riesgo (beta) que tomaste.",
    "Correlación": "Qué tanto se mueven juntos dos activos, de −1 (opuestos) a +1 (idénticos). Cerca de 0 = independientes: "
                   "diversifican.",
    "Correlación media": "Promedio de qué tan parecido se mueven tus posiciones entre sí. Más bajo = mejor diversificado.",
    "R²": "Qué parte del movimiento de tu portafolio se explica por el índice. 90 % = casi todo lo que haces es seguir al mercado.",
    "Tracking error": "Cuánto se aleja tu portafolio del índice día a día. Alto = te comportas muy distinto a él.",
    "Information ratio": "Rendimiento extra sobre el índice por cada unidad de tracking error: qué tan consistente es tu ventaja.",
    "Captura alcista": "Qué porción de las subidas del índice capturas. Más de 100 % = subes más que él.",
    "Captura bajista": "Qué porción de las caídas del índice sufres. Menos de 100 % = caes menos que él.",
    "Volatilidad": "Qué tanto oscila el precio (desviación estándar anualizada). Más alta = más sube y baja = más riesgo.",
    "Max DD": "Máxima caída: la mayor pérdida desde un máximo hasta el mínimo siguiente. Mide el peor momento que habrías vivido.",
    "Drawdown": "Caída desde el máximo anterior. Si llegaste a 100 y bajas a 80, estás en drawdown de −20 %.",
    "Underwater": "Cuánto estás por debajo de tu máximo anterior a lo largo del tiempo (la gráfica de caídas).",
    "VaR": "Pérdida diaria que solo se superó en el 5 % de los peores días (VaR 95 %). Un VaR de −2 % significa que en "
           "19 de cada 20 días no pierdes más de eso.",
    "CVaR": "Pérdida promedio en esos peores días (los que superan al VaR). Dice qué tan mal es cuando va mal.",
    "TWR": "Rendimiento ponderado por tiempo: mide la habilidad de inversión sin importar cuándo ni cuánto aportaste.",
    "XIRR": "Rendimiento anual de TU dinero: depósitos y retiros son los flujos y el valor actual (posiciones + efectivo) "
            "es el flujo final. Tiene en cuenta cuándo y cuánto pusiste. Con menos de un año la anualizada se exagera.",
    "Retorno anualizado": "El rendimiento del período proyectado a un año. Con menos de un año de datos es solo una "
                          "proyección, no un histórico real.",
    "Tasa libre de riesgo": "Lo que rendiría una inversión sin riesgo (T-Bill o CETES). Es la vara con la que se mide si valió la pena arriesgar.",
    "Win rate": "Porcentaje de días (o meses) con rendimiento positivo.",
    "RSI": "Índice de fuerza relativa (0–100). Arriba de 70 = subió mucho y rápido (sobrecompra); abajo de 30 = cayó mucho (sobreventa).",
    "MACD": "Indicador de tendencia: compara dos promedios de precio. Cuando la línea cruza su señal hacia arriba, el impulso es alcista.",
    "Bollinger": "Bandas a 2 desviaciones estándar del promedio de 20 días: el precio rara vez sale de ellas; tocarlas sugiere un extremo.",
    "SMA": "Promedio simple del precio de los últimos N días; muestra la tendencia.",
    "Posiciones efectivas": "Cuántas posiciones del mismo tamaño tendrían tu mismo nivel de concentración. "
                            "Si tienes 12 pero solo 6 efectivas, unas pocas mandan.",
    "Ratio de diversificación": "1.0 = nada diversificado. Más alto = tus posiciones se compensan entre sí y el portafolio es "
                                "menos riesgoso que la suma de sus partes.",
    "Concentración": "Qué tanto del portafolio depende de pocas posiciones, sectores o países.",
    "Costo promedio": "Lo que en promedio pagaste por cada título (ponderado por cuánto compraste en cada ocasión).",
    "P&L": "Ganancia o pérdida (profit & loss) en dólares.",
    "P&L realizado": "Ganancia o pérdida que ya cobraste porque vendiste.",
    "P&L no realizado": "Ganancia o pérdida de lo que todavía tienes: solo existe en papel hasta que vendas.",
    "Peso objetivo": "El porcentaje del portafolio que quieres tener en cada activo.",
    "Drift": "Desviación entre el peso que tiene hoy una posición y su peso objetivo.",
    "Selección": "Parte del alfa que viene de qué acciones elegiste (si hubieras puesto el mismo monto en cada una).",
    "Tamaño de posición": "Parte del alfa que viene de haber puesto más (o menos) dinero en las que ganaron o perdieron.",
    "Atribución": "Explica de dónde salió tu ganancia: lo que habría dado el mercado, tu selección de acciones y el tamaño de tus posiciones.",
    "Costo de oportunidad": "Lo que dejaste de ganar (o evitaste perder) frente a haber hecho otra cosa: indexarte, no vender, etc.",
    "Stress test": "Simula cuánto perdería tu portafolio ante una caída del mercado o un episodio histórico.",
    "DCA": "Dollar-cost averaging: aportar un monto fijo cada cierto tiempo en vez de todo de golpe.",
    "Benchmark": "El índice contra el que te comparas (por ejemplo SPY, que sigue al S&P 500).",
    "Frontera eficiente": "Las combinaciones de activos que dan el mayor retorno esperado para cada nivel de riesgo.",
    "ERC": "Riesgo repartido: cada activo aporta la misma cantidad de riesgo al portafolio.",
    "Upside": "Cuánto subiría el precio hasta el objetivo promedio de los analistas.",
    "Split": "División de acciones: cada título se convierte en varios (o varios en uno). El valor total no cambia, solo la cantidad y el precio.",
    "Stop loss": "Precio al que decides vender para limitar la pérdida.",
    "Aportado neto": "El dinero que realmente metiste de tu bolsillo: depósitos − retiros (no compras − ventas). Comprar, vender o "
                     "rebalancear no cambia esta cifra; el P&L total se mide sobre ella.",
    "Rendimiento por acción": "Cuánto rindió cada acción mientras la tuviste, sin importar cuánto dinero pusiste en ella.",
    "Fuera de muestra": "Prueba honesta: el portafolio se arma usando solo datos ANTERIORES a una fecha y luego se mide qué pasó DESPUÉS, que "
                        "el método no conocía. Es la mejor señal de si el resultado se sostiene o solo se ajustó al pasado.",
    "Monte Carlo": "Miles de futuros posibles armados con retazos de la historia real del portafolio. No predice: muestra el rango de "
                   "resultados razonables (peor 5 %, mediana, mejor 5 %) y qué tan probable es perder o llegar a tu meta.",
    "Aporte al riesgo": "Cuánto del riesgo total del portafolio viene de cada activo. Puede ser muy distinto de su peso: "
                        "un activo de 10 % que se mueve mucho puede aportar 25 % del riesgo.",
    "Peso real": "El peso de cada activo en lo que de verdad se compra, ya con títulos enteros. Se aleja del peso objetivo "
                 "cuando el capital es chico.",
    "Estabilidad": "Qué tanto cambiaría el portafolio si se construyera con otra fecha de corte u otra ventana de historia. Alta = "
                   "casi lo mismo; Baja = el resultado depende mucho de qué días se miraron.",
    "Rendimiento esperado por análisis": "Cuánto se espera que rinda un activo (o el portafolio) en 12 meses en pesos, mezclando lo que dicen los "
        "analistas, los fundamentales y un ancla de riesgo (CETES + prima), con un ajuste técnico chico. Es un escenario con supuestos "
        "visibles, no un pronóstico; trae su rango y un nivel de confianza.",
    "Año malo": "El retorno del portafolio en un año malo: 1 de cada 10 años saldría peor que esto, según la estimación y su volatilidad.",
    "Año muy bueno": "El retorno del portafolio en un año muy bueno: 1 de cada 10 años saldría mejor que esto.",
    "Ancla de riesgo": "Retorno de referencia que siempre existe: CETES más una prima por riesgo (Sharpe supuesto × volatilidad, con tope). "
                       "Manda cuando no hay datos de analistas ni fundamentales.",
    "Número efectivo de activos": "Cuántos activos del mismo tamaño darían la misma diversificación que tu portafolio.",
}

_ALIASES = {  # nombre alterno → término canónico
    "maxima caida": "Max DD", "max drawdown": "Max DD", "peor caida": "Max DD", "maxdd": "Max DD",
    "var 95": "VaR", "cvar 95": "CVaR", "alpha": "Alfa", "alfa anual": "Alfa",
    "ratio de sharpe": "Sharpe", "sharpe ratio": "Sharpe", "sortino ratio": "Sortino", "calmar ratio": "Calmar",
    "beta movil": "Beta", "volatilidad anual": "Volatilidad", "vol": "Volatilidad",
    "pnl": "P&L", "p l": "P&L", "p l realizado": "P&L realizado", "p l no realizado": "P&L no realizado",
    "posiciones efectivas": "Posiciones efectivas", "stress": "Stress test", "estres": "Stress test",
    "retorno anual": "Retorno anualizado", "tasa libre": "Tasa libre de riesgo", "libre de riesgo": "Tasa libre de riesgo",
    "twr": "TWR", "xirr": "XIRR", "dca calculator": "DCA", "aportacion periodica": "DCA",
    "tamano": "Tamaño de posición", "peso objetivo": "Peso objetivo",
}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " " + re.sub(r"[^a-z0-9²%]+", " ", s).strip() + " "


_INDEX: list[tuple[str, str]] = sorted(
    [(_norm(k), k) for k in TERMS] + [(_norm(a), c) for a, c in _ALIASES.items()],
    key=lambda kv: -len(kv[0]))


def find_term(label: str) -> str | None:
    """Término del glosario que aparece en un rótulo (el más largo); None si no hay."""
    text = _norm(re.sub(r"<[^>]+>", " ", html.unescape(str(label))))
    for key, term in _INDEX:
        if key in text:
            return term
    return None


def tip_for(label: str) -> str | None:
    t = find_term(label)
    return TERMS[t] if t else None


def wrap(label_html: str, label_text: str | None = None) -> str:
    """Envuelve un rótulo con su tooltip si es un término conocido (si no, lo devuelve igual)."""
    tip = tip_for(label_text if label_text is not None else label_html)
    if not tip:
        return label_html
    return f'<span class="pm-gl" tabindex="0" data-tip="{html.escape(tip, quote=True)}">{label_html}</span>'


def gl(term: str, text: str | None = None) -> str:
    """Para usar dentro de cualquier HTML: gl('Sharpe') → 'Sharpe' con su explicación al pasar el cursor."""
    return wrap(text or term, term)


def glossary_rows() -> list[tuple[str, str]]:
    return sorted(TERMS.items(), key=lambda kv: _norm(kv[0]))
