"""Pequeño script del lado del navegador: animación de cifras, barra fija y modo privado.

Streamlit no deja ejecutar JavaScript dentro de `st.markdown`, así que se carga desde un iframe de
`components.html` (que comparte origen con la app) y actúa sobre la página principal. Todo es
idempotente: si el script se vuelve a cargar, reemplaza al anterior en lugar de duplicarse."""

from __future__ import annotations

import inspect
import json

import streamlit as st
import streamlit.components.v1 as components

_JS = r"""
(function () {
  var CFG = __CFG__;
  // "main": el script corre en la propia página de la app (st.html); "iframe": corre en un iframe y actúa sobre su padre
  var P = CFG.mode === 'iframe' ? window.parent : window, D;
  try { D = P.document; } catch (e) { return; }
  var S = (P.__pm = P.__pm || {});
  if (S.obs) { try { S.obs.disconnect(); } catch (e) {} }
  if (!S.done) S.done = new WeakSet();
  var root = D.documentElement;
  if (CFG.private) root.removeAttribute('data-pm-ready');
  root.setAttribute('data-pm-private', CFG.private ? '1' : '0');

  // ── Modo privado: cualquier "$1,234.56" se muestra como "$•••" (también en gráficas y sus tooltips) ──
  var MONEY = /\$\s?[+\-−]?\d[\d,]*(?:\.\d+)?/g, HAS = /\$\s?[+\-−]?\d/;
  function skip(n) { var p = n.parentNode; if (!p) return true; var t = p.nodeName;
    return t === 'SCRIPT' || t === 'STYLE' || t === 'TEXTAREA' || t === 'NOSCRIPT'; }
  function mask(n) {
    if (!CFG.private || skip(n)) return;
    var v = n.nodeValue;
    if (v && v.indexOf('$') >= 0 && HAS.test(v)) {
      if (n.__pmo === undefined) n.__pmo = v;
      n.nodeValue = v.replace(MONEY, '$•••');
    }
  }
  function unmask(n) {
    if (n.__pmo !== undefined) {
      if (n.nodeValue === n.__pmo.replace(MONEY, '$•••')) n.nodeValue = n.__pmo;
      delete n.__pmo;
    }
  }
  function walk(node, fn) {
    if (node.nodeType === 3) { fn(node); return; }
    var w = D.createTreeWalker(node, NodeFilter.SHOW_TEXT), n;
    while ((n = w.nextNode())) fn(n);
  }

  // ── Cifras que se animan al aparecer (una vez por elemento) ──
  var SEL = '.pm-card-value, .pm-serif';
  var reduce = false;
  try { reduce = P.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch (e) {}
  function countUp(el) {
    if (S.done.has(el)) return; S.done.add(el);
    var txt = el.textContent || '', nums = txt.match(/\d[\d,]*\.?\d*/g);
    if (!nums || nums.length !== 1 || txt.length > 28) return;
    var num = nums[0], target = parseFloat(num.replace(/,/g, ''));
    if (!isFinite(target) || target === 0) return;
    var dec = (num.split('.')[1] || '').length, comma = num.indexOf(',') >= 0;
    var at = txt.indexOf(num), pre = txt.slice(0, at), post = txt.slice(at + num.length);
    function fmt(v) {
      var s = v.toFixed(dec);
      if (comma) { var p = s.split('.'); s = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',') + (p[1] ? '.' + p[1] : ''); }
      return pre + s + post;
    }
    var t0 = P.performance.now(), dur = 650;
    el.textContent = fmt(0);
    (function step(t) {
      var k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      el.textContent = k < 1 ? fmt(target * e) : txt;
      if (k < 1) P.requestAnimationFrame(step);
    })(t0);
  }
  function animateIn(node) {
    if (!CFG.countup || CFG.private || reduce || node.nodeType !== 1) return;
    if (node.matches && node.matches(SEL)) countUp(node);
    var els = node.querySelectorAll ? node.querySelectorAll(SEL) : [];
    for (var i = 0; i < els.length; i++) countUp(els[i]);
  }

  // ── Barra de resumen fija ──
  // La barra original NO se toca (se queda en el flujo, sin sticky ni fixed). Al bajar y salir de la pantalla, se muestra
  // una copia en el body con fondo opaco, fija bajo el encabezado y por encima de todo; al subir, la copia se oculta.
  function sticky() {
    var bar = D.querySelector('.pm-sticky:not(#pm-sticky-clone)');
    var clone = D.getElementById('pm-sticky-clone');
    if (!bar) { if (clone) clone.style.display = 'none'; return; }
    if (!clone) {
      clone = D.createElement('div'); clone.id = 'pm-sticky-clone'; clone.className = 'pm-sticky';
      clone.setAttribute('aria-hidden', 'true'); D.body.appendChild(clone);
    }
    var hdr = D.querySelector('[data-testid="stHeader"]');
    var top = (hdr ? hdr.getBoundingClientRect().height : 56) + 1;
    var r = bar.getBoundingClientRect();
    if (r.bottom < top && r.width > 0) {
      if (clone.innerHTML !== bar.innerHTML) clone.innerHTML = bar.innerHTML;
      var st = clone.style;
      st.cssText = 'position:fixed;display:flex;margin:0;box-sizing:border-box;z-index:2147483000;top:' + top + 'px;left:' +
        r.left + 'px;width:' + r.width + 'px;';
    } else {
      clone.style.display = 'none';
    }
  }
  if (S.stickyFn) {
    try { D.removeEventListener('scroll', S.stickyFn, true); P.removeEventListener('resize', S.stickyFn); D.removeEventListener('click', S.stickyClick, true); } catch (e) {}
  }
  S.stickyFn = sticky;
  S.stickyClick = function () { setTimeout(sticky, 420); };      // p. ej. al abrir o cerrar la barra lateral
  D.addEventListener('scroll', sticky, true);
  P.addEventListener('resize', sticky);
  D.addEventListener('click', S.stickyClick, true);

  // ── Detalle de la cabecera (ⓘ): se abre al TOCAR (en celular no hay cursor) y se cierra al tocar fuera ──
  // La cabecera se redibuja cada minuto: si estaba abierta, se vuelve a abrir.
  function reopenInfo() {
    if (!S.infoOpen) return;
    var els = D.querySelectorAll('.pm-info:not(.pm-open)');
    for (var i = 0; i < els.length; i++) els[i].classList.add('pm-open');
  }
  if (S.infoClick) { try { D.removeEventListener('click', S.infoClick, true); } catch (e) {} }
  S.infoClick = function (ev) {
    var tg = ev.target && ev.target.closest ? ev.target : null;
    if (tg && tg.closest('.pm-tip')) return;
    var hit = tg ? tg.closest('.pm-info') : null;
    var open = D.querySelectorAll('.pm-info.pm-open');
    for (var i = 0; i < open.length; i++) if (open[i] !== hit) open[i].classList.remove('pm-open');
    if (hit) hit.classList.toggle('pm-open');
    S.infoOpen = !!(hit && hit.classList.contains('pm-open'));
  };
  D.addEventListener('click', S.infoClick, true);

  // pasada inicial (o de restauración si se apagó el modo privado) y vigilancia de cambios
  walk(D.body, CFG.private ? mask : unmask);
  animateIn(D.body);
  sticky();
  S.obs = new P.MutationObserver(function (muts) {
    for (var i = 0; i < muts.length; i++) {
      var m = muts[i];
      if (m.type === 'characterData') { mask(m.target); continue; }
      for (var j = 0; j < m.addedNodes.length; j++) {
        var a = m.addedNodes[j];
        if (a.nodeType === 3) mask(a);
        else if (a.nodeType === 1) { walk(a, mask); animateIn(a); }
      }
    }
    sticky();
    reopenInfo();
  });
  S.obs.observe(D.body, { childList: true, subtree: true, characterData: true });
  root.setAttribute('data-pm-ready', '1');
})();
"""


def _html_runs_js() -> bool:
    """Las versiones nuevas de Streamlit traen `st.html(..., unsafe_allow_javascript=True)` y marcan
    `components.v1.html` como obsoleto (se retirará): se usa lo nuevo si existe y lo viejo si no."""
    try:
        return "unsafe_allow_javascript" in inspect.signature(st.html).parameters
    except Exception:
        return False


def inject_client_js(private: bool = False, countup: bool = True) -> None:
    """Carga el script del cliente (no ocupa espacio). Cambia solo cuando cambia la configuración."""
    mode = "main" if _html_runs_js() else "iframe"
    cfg = json.dumps({"private": bool(private), "countup": bool(countup), "mode": mode})
    script = _JS.replace("__CFG__", cfg)
    if mode == "main":
        st.html('<span class="pm-js-host"></span><script>' + script + '</script>', unsafe_allow_javascript=True)
    else:
        components.html("<script>" + script + "</script>", height=0)
