"""Configuración de las pruebas: el repositorio en el path y sin ruido de Streamlit fuera de la app.
Las pruebas usan datos SINTÉTICOS (sin internet) y no tocan la carpeta de portafolios guardados."""
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
ROOT = os.environ.get("PM_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _prefs_de_construir_aisladas(tmp_path, monkeypatch):
    """Lo que Construir recuerda entre sesiones va a un archivo temporal por prueba: ninguna prueba hereda el monto de otra ni toca el
    archivo real."""
    import pmgr.storage as storage
    monkeypatch.setattr(storage, "_BUILDER_PREFS_FILE", str(tmp_path / ".builder_prefs.json"))
    monkeypatch.setattr(storage, "_gist_patch", lambda *a, **k: False)
    monkeypatch.setattr(storage, "_gist_get_files", lambda: {})
    yield
