# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# MODULO: CONFIGURACION GENERAL
# ============================================================

import os
import numpy as np
import torch

# Configuración de semillas
np.random.seed(42)
torch.manual_seed(42)

# Parámetros generales
TOTAL_ENVIOS = 1_000_000
EJECUTAR_CNN = True

# Creación de directorios
DIRECTORIOS = {
    "datos": "datos",
    "modelos": "modelos",
    "resultados": "resultados"
}

def crear_directorios():
    """Crea los directorios necesarios para el proyecto."""
    for nombre, ruta in DIRECTORIOS.items():
        os.makedirs(ruta, exist_ok=True)
    print("Directorios creados correctamente.")

def imprimir_encabezado():
    """Imprime el encabezado del sistema."""
    print("=" * 65)
    print("SISTEMA INTELIGENTE DE LOGISTICA")
    print("LOGISTICA MEXICANA S.A. DE C.V.")
    print("=" * 65)
