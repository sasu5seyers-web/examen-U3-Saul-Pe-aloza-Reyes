# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# MODULO: VERIFICACION GENERAL
# ============================================================

from config import TOTAL_ENVIOS

def verificar_datos(datos):
    """
    Realiza verificaciones generales sobre los datos.
    
    Args:
        datos: DataFrame con los datos a verificar
    """
    print("\n" + "=" * 65)
    print("VERIFICACION GENERAL")
    print("=" * 65)
    
    print("Total de registros:", len(datos))
    print("Columnas:", list(datos.columns))
    print("Valores nulos:", datos.isnull().sum().sum())
    print("Cantidad de clusters:", datos["cluster"].nunique())
    
    # Validaciones
    assert len(datos) == TOTAL_ENVIOS, f"Error: Se esperaban {TOTAL_ENVIOS} registros"
    assert datos.isnull().sum().sum() == 0, "Error: Hay valores nulos en los datos"
    assert datos["cluster"].nunique() == 3, "Error: Se esperaban 3 clusters"
    assert datos["retraso"].isin([0, 1]).all(), "Error: La columna retraso debe contener solo 0 y 1"
    
    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")

def ejecutar_verificacion(datos):
    """
    Ejecuta el proceso de verificación.
    
    Args:
        datos: DataFrame con los datos a verificar
    """
    verificar_datos(datos)
    print("\nPROYECTO FINALIZADO.")
