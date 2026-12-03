# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# MODULO: GENERACION DE DATOS
# ============================================================

import numpy as np
import pandas as pd
from config import TOTAL_ENVIOS

def generar_datos_envios(total_envios=TOTAL_ENVIOS):
    """
    Genera datos sintéticos de envíos logísticos.
    
    Args:
        total_envios: Cantidad de envíos a generar
        
    Returns:
        DataFrame con los datos generados
    """
    print("\nGENERANDO DATOS DE ENVIOS...")
    
    # Generación de variables independientes
    distancia_km = np.random.uniform(1, 1500, total_envios)
    peso_kg = np.random.uniform(0.1, 40, total_envios)
    trafico = np.random.randint(1, 11, total_envios)
    preparacion_horas = np.random.uniform(0.1, 12, total_envios)
    paquetes = np.random.randint(1, 21, total_envios)
    
    # Cálculo de puntuación de riesgo
    puntuacion = (
        -3.8
        + 0.85 * (distancia_km / 100)
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
    )
    
    # Conversión a probabilidad usando sigmoide
    probabilidad = 1 / (1 + np.exp(-puntuacion))
    
    # Generación de variable objetivo
    retraso = (np.random.random(total_envios) < probabilidad).astype(int)
    
    # Construcción del DataFrame
    datos = pd.DataFrame({
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
        "retraso": retraso
    })
    
    return datos

def mostrar_info_datos(datos):
    """
    Muestra información estadística de los datos generados.
    
    Args:
        datos: DataFrame con los datos
    """
    print("\nPRIMEROS REGISTROS:")
    print(datos.head())
    
    print("\nINFORMACION:")
    print(datos.info())
    
    print("\nRESUMEN:")
    print(datos.describe())
    
    print("\nDISTRIBUCION DE RETRASOS:")
    print(datos["retraso"].value_counts())

def guardar_datos(datos, ruta="datos/envios_logistica.csv"):
    """
    Guarda los datos en un archivo CSV.
    
    Args:
        datos: DataFrame a guardar
        ruta: Ruta del archivo de salida
    """
    datos.to_csv(ruta, index=False)
    print(f"\nDATOS GENERADOS: {len(datos)}")
    print(f"Guardados en: {ruta}")

def ejecutar_generacion_datos():
    """
    Ejecuta el proceso completo de generación de datos.
    
    Returns:
        DataFrame con los datos generados
    """
    datos = generar_datos_envios()
    mostrar_info_datos(datos)
    guardar_datos(datos)
    return datos
