# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# MODULO: RANDOM FOREST
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def preparar_datos(datos):
    """
    Prepara los datos para el entrenamiento de Random Forest.
    
    Args:
        datos: DataFrame con los datos completos
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    variables = [
        "distancia_km",
        "peso_kg",
        "trafico",
        "preparacion_horas",
        "paquetes"
    ]
    
    X = datos[variables]
    y = datos["retraso"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    
    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))
    
    return X_train, X_test, y_train, y_test, variables

def entrenar_modelo(X_train, y_train):
    """
    Entrena el modelo Random Forest.
    
    Args:
        X_train: Datos de entrenamiento
        y_train: Etiquetas de entrenamiento
        
    Returns:
        Modelo entrenado
    """
    modelo_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    
    print("\nENTRENANDO MODELO...")
    modelo_rf.fit(X_train, y_train)
    
    return modelo_rf

def evaluar_modelo(modelo, X_test, y_test):
    """
    Evalúa el modelo y calcula métricas.
    
    Args:
        modelo: Modelo entrenado
        X_test: Datos de prueba
        y_test: Etiquetas de prueba
        
    Returns:
        Diccionario con métricas y predicciones
    """
    predicciones = modelo.predict(X_test)
    probabilidades = modelo.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, predicciones)
    precision = precision_score(y_test, predicciones, zero_division=0)
    recall = recall_score(y_test, predicciones, zero_division=0)
    f1 = f1_score(y_test, predicciones, zero_division=0)
    
    print("\nRESULTADOS RANDOM FOREST")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
    
    print("\nREPORTE:")
    print(classification_report(y_test, predicciones, zero_division=0))
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicciones": predicciones,
        "probabilidades": probabilidades
    }

def graficar_matriz_confusion(y_test, predicciones, ruta="resultados/matriz_confusion.png"):
    """
    Genera y guarda la matriz de confusión.
    
    Args:
        y_test: Etiquetas reales
        predicciones: Predicciones del modelo
        ruta: Ruta para guardar la gráfica
    """
    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])
    
    print("\nMATRIZ DE CONFUSION:")
    print(matriz)
    
    plt.figure(figsize=(7, 5))
    plt.imshow(matriz, cmap="Blues")
    plt.title("Matriz de confusion")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])
    
    for i in range(2):
        for j in range(2):
            plt.text(j, i, matriz[i, j], ha="center", va="center")
    
    plt.tight_layout()
    plt.savefig(ruta)
    plt.close()
    print(f"Matriz de confusión guardada en: {ruta}")

def calcular_importancia_variables(modelo, variables, ruta="resultados/importancia_variables.csv"):
    """
    Calcula y guarda la importancia de las variables.
    
    Args:
        modelo: Modelo entrenado
        variables: Lista de nombres de variables
        ruta: Ruta para guardar el CSV
    """
    importancias = pd.DataFrame({
        "variable": variables,
        "importancia": modelo.feature_importances_
    }).sort_values("importancia", ascending=False)
    
    print("\nIMPORTANCIA DE VARIABLES:")
    print(importancias)
    
    importancias.to_csv(ruta, index=False)
    print(f"Importancia de variables guardada en: {ruta}")

def guardar_modelo(modelo, ruta="modelos/random_forest.joblib"):
    """
    Guarda el modelo entrenado.
    
    Args:
        modelo: Modelo entrenado
        ruta: Ruta para guardar el modelo
    """
    joblib.dump(modelo, ruta)
    print(f"Modelo guardado en: {ruta}")

def ejecutar_random_forest(datos):
    """
    Ejecuta el proceso completo de Random Forest.
    
    Args:
        datos: DataFrame con los datos
        
    Returns:
        Modelo entrenado
    """
    print("\n" + "=" * 65)
    print("ACTIVIDAD 2: RANDOM FOREST")
    print("=" * 65)
    
    X_train, X_test, y_train, y_test, variables = preparar_datos(datos)
    modelo = entrenar_modelo(X_train, y_train)
    resultados = evaluar_modelo(modelo, X_test, y_test)
    
    graficar_matriz_confusion(y_test, resultados["predicciones"])
    calcular_importancia_variables(modelo, variables)
    guardar_modelo(modelo)
    
    return modelo
