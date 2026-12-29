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
