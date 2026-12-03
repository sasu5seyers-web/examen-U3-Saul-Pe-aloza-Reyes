
# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# VERSION 2: PROGRAMA MODULAR
#
# ACTIVIDADES:
# 1. Generacion de datos
# 2. Random Forest
# 3. K-Means
# 4. CNN
# 5. Verificacion
#
# INSTRUCCION:
# El alumno debera modificar este archivo y posteriormente
# dividirlo en modulos independientes.
# ============================================================

from config import imprimir_encabezado, crear_directorios
from generador_datos import ejecutar_generacion_datos
from modelo_rf import ejecutar_random_forest
from modelo_kmeans import ejecutar_kmeans
from modelo_cnn import ejecutar_cnn
from verificacion import ejecutar_verificacion

def main():
    """Función principal que orquesta todas las actividades."""
    
    # Configuración inicial
    imprimir_encabezado()
    crear_directorios()
    
    # Actividad 1: Generación de datos
    datos = ejecutar_generacion_datos()
    
    # Actividad 2: Random Forest
    modelo_rf = ejecutar_random_forest(datos)
    
    # Actividad 3: K-Means
    datos = ejecutar_kmeans(datos)
    
    # Actividad 4: CNN
    modelo_cnn = ejecutar_cnn()
    
    # Actividad 5: Verificación
    ejecutar_verificacion(datos)

if __name__ == "__main__":
    main()
