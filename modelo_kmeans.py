# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# MODULO: K-MEANS
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def preparar_datos_kmeans(datos):
    """
    Prepara los datos para K-Means.
    
    Args:
        datos: DataFrame con los datos
        
    Returns:
        X_escalado: Datos estandarizados
        escalador: Objeto escalador
    """
    variables = [
        "distancia_km",
        "peso_kg",
        "trafico",
        "preparacion_horas",
        "paquetes"
    ]
    
    X_kmeans = datos[variables]
    
    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(X_kmeans)
    
    return X_escalado, escalador, variables

def entrenar_kmeans(X_escalado, n_clusters=3):
    """
    Entrena el modelo K-Means.
    
    Args:
        X_escalado: Datos estandarizados
        n_clusters: Número de clusters
        
    Returns:
        Modelo K-Means entrenado
    """
    modelo_kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )
    
    return modelo_kmeans

def asignar_clusters(datos, modelo, X_escalado):
    """
    Asigna clusters a los datos.
    
    Args:
        datos: DataFrame original
        modelo: Modelo K-Means entrenado
        X_escalado: Datos estandarizados
        
    Returns:
        DataFrame con columna cluster agregada
    """
    datos["cluster"] = modelo.fit_predict(X_escalado)
    return datos

def analizar_clusters(datos, variables):
    """
    Analiza los perfiles de los clusters.
    
    Args:
        datos: DataFrame con clusters asignados
        variables: Lista de variables a analizar
        
    Returns:
        DataFrame con perfiles de clusters
    """
    print("\nCANTIDAD POR CLUSTER:")
    print(datos["cluster"].value_counts().sort_index())
    
    perfil = datos.groupby("cluster")[variables + ["retraso"]].mean()
    perfil["porcentaje_retrasos"] = datos.groupby("cluster")["retraso"].mean() * 100
    
    print("\nPERFILES DE CLUSTERS:")
    print(perfil)
    
    return perfil

def graficar_segmentacion(datos, ruta="resultados/segmentacion_kmeans.png"):
    """
    Genera gráfica de dispersión de segmentación.
    
    Args:
        datos: DataFrame con clusters
        ruta: Ruta para guardar la gráfica
    """
    muestra = datos.sample(15000, random_state=42)
    
    plt.figure(figsize=(9, 6))
    plt.scatter(
        muestra["distancia_km"],
        muestra["peso_kg"],
        c=muestra["cluster"],
        alpha=0.5
    )
    plt.xlabel("Distancia km")
    plt.ylabel("Peso kg")
    plt.title("Segmentacion de envios")
    plt.savefig(ruta)
    plt.close()
    print(f"Gráfica de segmentación guardada en: {ruta}")

def guardar_modelos(modelo, escalador, ruta_modelo="modelos/kmeans.joblib", ruta_escalador="modelos/escalador.joblib"):
    """
    Guarda el modelo K-Means y el escalador.
    
    Args:
        modelo: Modelo K-Means
        escalador: Escalador
        ruta_modelo: Ruta para guardar el modelo
        ruta_escalador: Ruta para guardar el escalador
    """
    joblib.dump(modelo, ruta_modelo)
    joblib.dump(escalador, ruta_escalador)
    print(f"Modelo K-Means guardado en: {ruta_modelo}")
    print(f"Escalador guardado en: {ruta_escalador}")

def guardar_datos_segmentados(datos, ruta="resultados/envios_segmentados.csv"):
    """
    Guarda los datos con clusters asignados.
    
    Args:
        datos: DataFrame con clusters
        ruta: Ruta para guardar el CSV
    """
    datos.to_csv(ruta, index=False)
    print(f"Datos segmentados guardados en: {ruta}")

def ejecutar_kmeans(datos):
    """
    Ejecuta el proceso completo de K-Means.
    
    Args:
        datos: DataFrame con los datos
        
    Returns:
        DataFrame con clusters asignados
    """
    print("\n" + "=" * 65)
    print("ACTIVIDAD 3: K-MEANS")
    print("=" * 65)
    
    X_escalado, escalador, variables = preparar_datos_kmeans(datos)
    modelo = entrenar_kmeans(X_escalado)
    datos = asignar_clusters(datos, modelo, X_escalado)
    
    perfil = analizar_clusters(datos, variables)
    perfil.to_csv("resultados/perfil_clusters.csv")
    
    graficar_segmentacion(datos)
    guardar_modelos(modelo, escalador)
    guardar_datos_segmentados(datos)
    
    return datos
