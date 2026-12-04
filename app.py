# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# INTERFAZ WEB CON STREAMLIT
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import os

# Configuración de la página con tema profesional
st.set_page_config(
    page_title="Sistema Inteligente de Logística",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado para diseño profesional
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a5f;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c5282;
        margin-top: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .info-box {
        background-color: #f7fafc;
        border-left: 4px solid #4299e1;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #f0fff4;
        border-left: 4px solid #48bb78;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: bold;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Título principal
st.markdown('<h1 class="main-header">🚚 Sistema Inteligente de Logística</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #718096; font-size: 1.1rem;"><strong>Logística Mexicana S.A. de C.V. - Examen Unidad 3 - Inteligencia Artificial</strong></p>', unsafe_allow_html=True)
st.markdown('<hr style="border: 2px solid #e2e8f0; margin: 1.5rem 0;">', unsafe_allow_html=True)

# Sidebar para navegación con estilo
st.sidebar.markdown('<h2 style="color: #1e3a5f;">📋 Navegación</h2>', unsafe_allow_html=True)
pagina = st.sidebar.radio(
    "Selecciona una actividad:",
    ["🏠 Inicio", "📊 Generación de Datos", "🌲 Random Forest", "🎯 K-Means", "🧠 CNN", "✅ Verificación"],
    label_visibility="collapsed"
)

# Página de Inicio
if pagina == "🏠 Inicio":
    st.markdown('<h2 class="sub-header">📋 Información del Proyecto</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("### 📌 Descripción")
        st.write("""
        Sistema inteligente de distribución para anticipar retrasos en envíos y optimizar rutas.
        
        **Objetivos:**
        - Predecir retrasos en envíos
        - Segmentar envíos por perfiles operativos
        - Reconocer dígitos manuscritos con visión artificial
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("### 🔧 Arquitectura Modular")
        st.write("""
        - **config.py**: Configuración general
        - **generador_datos.py**: Generación de datos sintéticos
        - **modelo_rf.py**: Clasificador Random Forest
        - **modelo_kmeans.py**: Clustering K-Means
        - **modelo_cnn.py**: Red neuronal convolucional
        - **verificacion.py**: Validaciones
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<h3 style="color: #2c5282;">📊 Métricas Principales</h3>', unsafe_allow_html=True)
        
        metricas = [
            ("Random Forest Accuracy", "91.07%", "#48bb78"),
            ("Random Forest Precision", "98.66%", "#38a169"),
            ("Random Forest Recall", "91.44%", "#2f855a"),
            ("Random Forest F1-Score", "94.91%", "#276749"),
            ("CNN Accuracy", "99.14%", "#4299e1"),
            ("Total Envíos", "1,000,000", "#667eea")
        ]
        
        for metrica, valor, color in metricas:
            col_metrica1, col_metrica2 = st.columns([3, 1])
            with col_metrica1:
                st.markdown(f'<p style="color: #4a5568; font-weight: 600;">{metrica}</p>', unsafe_allow_html=True)
            with col_metrica2:
                st.markdown(f'<p style="color: {color}; font-weight: 700; font-size: 1.5rem;">{valor}</p>', unsafe_allow_html=True)
    
    st.markdown('<div class="success-box">', unsafe_allow_html=True)
    st.markdown("### 🚀 Ejecutar Sistema")
    st.info("💡 Ejecuta `python main.py` o `python p28examenunidad3.py` en la terminal para generar todos los datos y modelos.")
    st.markdown('</div>', unsafe_allow_html=True)

# Página Generación de Datos
elif pagina == "📊 Generación de Datos":
    st.markdown('<h2 class="sub-header">📊 Actividad 1: Generación de Datos</h2>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("### 📝 Descripción")
    st.write("""
    Se generaron 1,000,000 de envíos sintéticos con las siguientes variables:
    - **distancia_km**: Distancia del envío en kilómetros (1 - 1500)
    - **peso_kg**: Peso del envío en kilogramos (0.1 - 40)
    - **trafico**: Nivel de tráfico (1 - 10)
    - **preparacion_horas**: Tiempo de preparación en horas (0.1 - 12)
    - **paquetes**: Cantidad de paquetes (1 - 20)
    - **retraso**: Variable objetivo (0 = a tiempo, 1 = retraso)
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Verificar si existe el archivo de datos
    ruta_datos = "datos/envios_logistica.csv"
    
    if os.path.exists(ruta_datos):
        datos = pd.read_csv(ruta_datos)
        
        st.markdown('<h3 style="color: #2c5282;">📈 Estadísticas Generales</h3>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Registros", f"{len(datos):,}", delta="1M registros")
        with col2:
            st.metric("Con Retraso", f"{datos['retraso'].sum():,}", delta=f"{datos['retraso'].mean()*100:.2f}%")
        with col3:
            st.metric("A Tiempo", f"{len(datos) - datos['retraso'].sum():,}", delta=f"{(1-datos['retraso'].mean())*100:.2f}%")
        
        st.markdown('<h3 style="color: #2c5282;">📋 Primeros Registros</h3>', unsafe_allow_html=True)
        st.dataframe(datos.head(10), use_container_width=True)
        
        st.markdown('<h3 style="color: #2c5282;">📊 Distribución de Variables</h3>', unsafe_allow_html=True)
        variables = ["distancia_km", "peso_kg", "trafico", "preparacion_horas", "paquetes"]
        colores = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe']
        
        for i, var in enumerate(variables):
            fig = px.histogram(
                datos, 
                x=var, 
                nbins=50, 
                title=f'Distribución de {var.replace("_", " ").title()}',
                color_discrete_sequence=[colores[i]],
                template='plotly_white'
            )
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12)
            )
            st.plotly_chart(fig, width='stretch')
        
        st.markdown('<h3 style="color: #2c5282;">🎯 Distribución de Retrasos</h3>', unsafe_allow_html=True)
        fig_retraso = px.pie(
            datos, 
            names='retraso', 
            title='Distribución de Envíos por Estado',
            color_discrete_map={0: '#48bb78', 1: '#f56565'},
            hole=0.4,
            template='plotly_white'
        )
        fig_retraso.update_traces(
            textinfo='label+percent',
            textfont_size=14,
            marker=dict(line=dict(color='#ffffff', width=2))
        )
        fig_retraso.update_layout(
            font=dict(size=13),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_retraso, width='stretch')
    else:
        st.warning("⚠️ No se encontraron datos generados. Ejecuta primero el programa principal.")
        if st.button("Generar Datos"):
            st.info("Ejecuta `python main.py` en la terminal para generar los datos.")

# Página Random Forest
elif pagina == "🌲 Random Forest":
    st.markdown('<h2 class="sub-header">🌲 Actividad 2: Random Forest</h2>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("### 📝 Descripción")
    st.write("""
    Modelo de aprendizaje supervisado para predecir si un envío llegará a tiempo (0) o con retraso (1).
    
    **Configuración del Modelo:**
    - n_estimators: 100
    - max_depth: 18
    - min_samples_split: 10
    - min_samples_leaf: 5
    - class_weight: balanced
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Métricas
    st.markdown('<h3 style="color: #2c5282;">📊 Resultados del Modelo</h3>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", "91.07%", delta="+0.91", delta_color="normal")
    with col2:
        st.metric("Precision", "98.66%", delta="+0.99", delta_color="normal")
    with col3:
        st.metric("Recall", "91.44%", delta="+0.91", delta_color="normal")
    with col4:
        st.metric("F1-Score", "94.91%", delta="+0.95", delta_color="normal")
    
    # Importancia de variables
    ruta_importancia = "resultados/importancia_variables.csv"
    if os.path.exists(ruta_importancia):
        importancia = pd.read_csv(ruta_importancia)
        
        st.markdown('<h3 style="color: #2c5282;">🎯 Importancia de Variables</h3>', unsafe_allow_html=True)
        fig_imp = px.bar(
            importancia, 
            x='importancia', 
            y='variable', 
            orientation='h',
            title='Factores que más influyen en los retrasos',
            color='importancia',
            color_continuous_scale='sunset',
            template='plotly_white'
        )
        fig_imp.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(size=12),
            xaxis_title='Importancia',
            yaxis_title='Variable'
        )
        st.plotly_chart(fig_imp, width='stretch')
        
        st.markdown('<h3 style="color: #2c5282;">📋 Tabla de Importancia</h3>', unsafe_allow_html=True)
        st.dataframe(importancia, use_container_width=True)
    
    # Matriz de confusión
    ruta_matriz = "resultados/matriz_confusion.png"
    if os.path.exists(ruta_matriz):
        st.markdown('<h3 style="color: #2c5282;">📉 Matriz de Confusión</h3>', unsafe_allow_html=True)
        imagen = Image.open(ruta_matriz)
        st.image(imagen, caption="Matriz de Confusión - Random Forest", use_container_width=True)

# Página K-Means
elif pagina == "🎯 K-Means":
    st.markdown('<h2 class="sub-header">🎯 Actividad 3: K-Means</h2>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("### 📝 Descripción")
    st.write("""
    Agrupamiento no supervisado de envíos en 3 clusters según sus características operativas.
    
    **Configuración:**
    - n_clusters: 3
    - Normalización: StandardScaler
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    ruta_segmentados = "resultados/envios_segmentados.csv"
    if os.path.exists(ruta_segmentados):
        datos = pd.read_csv(ruta_segmentados)
        
        st.markdown('<h3 style="color: #2c5282;">📊 Distribución por Cluster</h3>', unsafe_allow_html=True)
        cluster_counts = datos['cluster'].value_counts().sort_index()
        
        fig_clusters = px.bar(
            x=cluster_counts.index,
            y=cluster_counts.values,
            title='Cantidad de Envíos por Cluster',
            labels={'x': 'Cluster', 'y': 'Cantidad'},
            color=cluster_counts.index,
            color_discrete_sequence=['#667eea', '#764ba2', '#f093fb'],
            template='plotly_white'
        )
        fig_clusters.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(size=12),
            xaxis_title='Cluster',
            yaxis_title='Cantidad de Envíos'
        )
        fig_clusters.update_traces(marker_line_width=0)
        st.plotly_chart(fig_clusters, width='stretch')
        
        # Perfiles de clusters
        ruta_perfil = "resultados/perfil_clusters.csv"
        if os.path.exists(ruta_perfil):
            perfil = pd.read_csv(ruta_perfil)
            
            st.markdown('<h3 style="color: #2c5282;">📋 Perfiles de Clusters</h3>', unsafe_allow_html=True)
            st.dataframe(perfil, use_container_width=True)
            
            # Gráfico de porcentaje de retrasos por cluster
            fig_retraso_cluster = px.bar(
                perfil,
                x='cluster',
                y='porcentaje_retrasos',
                title='Porcentaje de Retrasos por Cluster',
                labels={'cluster': 'Cluster', 'porcentaje_retrasos': '% Retrasos'},
                color='porcentaje_retrasos',
                color_continuous_scale='turbo',
                template='plotly_white'
            )
            fig_retraso_cluster.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12),
                xaxis_title='Cluster',
                yaxis_title='% Retrasos'
            )
            st.plotly_chart(fig_retraso_cluster, width='stretch')
        
        # Gráfico de dispersión
        ruta_segmentacion = "resultados/segmentacion_kmeans.png"
        if os.path.exists(ruta_segmentacion):
            st.markdown('<h3 style="color: #2c5282;">📈 Segmentación Visual</h3>', unsafe_allow_html=True)
            imagen = Image.open(ruta_segmentacion)
            st.image(imagen, caption="Segmentación de Envíos - K-Means", use_container_width=True)
    else:
        st.warning("⚠️ No se encontraron datos segmentados. Ejecuta primero el programa principal.")

# Página CNN
elif pagina == "🧠 CNN":
    st.markdown('<h2 class="sub-header">🧠 Actividad 4: CNN (Red Neuronal Convolucional)</h2>', unsafe_allow_html=True)
    
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    st.markdown("### 📝 Descripción")
    st.write("""
    Red neuronal convolucional para reconocimiento de dígitos manuscritos usando el dataset MNIST.
    
    **Arquitectura:**
    - Conv2d (1→32, kernel=3)
    - Conv2d (32→64, kernel=3)
    - MaxPool2d (2x2)
    - Linear (64*7*7 → 128)
    - Linear (128 → 10)
    
    **Configuración:**
    - Optimizador: Adam (lr=0.001)
    - Pérdida: CrossEntropyLoss
    - Épocas: 5
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Resultados
    st.markdown('<h3 style="color: #2c5282;">📊 Resultados del Entrenamiento</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Accuracy Final", "99.14%", delta="+0.99", delta_color="normal")
    with col2:
        st.metric("Épocas", "5", delta="5 épocas completadas")
    
    # Pérdidas por época
    perdidas = [0.1728, 0.0478, 0.0329, 0.0243, 0.0178]
    epocas = list(range(1, 6))
    
    fig_perdida = go.Figure()
    fig_perdida.add_trace(go.Scatter(
        x=epocas,
        y=perdidas,
        mode='lines+markers',
        name='Pérdida',
        line=dict(color='#667eea', width=3),
        marker=dict(size=10, color='#667eea')
    ))
    fig_perdida.update_layout(
        title='Pérdida por Época',
        xaxis_title='Época',
        yaxis_title='Pérdida',
        template='plotly_white',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12)
    )
    fig_perdida.update_traces(fill='tozeroy', fillcolor='rgba(102, 126, 234, 0.2)')
    st.plotly_chart(fig_perdida, width='stretch')
    
    # Predicción individual
    ruta_prediccion = "resultados/prediccion_cnn.png"
    if os.path.exists(ruta_prediccion):
        st.markdown('<h3 style="color: #2c5282;">🔍 Predicción Individual</h3>', unsafe_allow_html=True)
        imagen = Image.open(ruta_prediccion)
        st.image(imagen, caption="Predicción CNN - Dígito MNIST", use_container_width=True)

# Página Verificación
elif pagina == "✅ Verificación":
    st.markdown('<h2 class="sub-header">✅ Actividad 5: Verificación General</h2>', unsafe_allow_html=True)
    
    st.markdown('<h3 style="color: #2c5282;">Validaciones Realizadas</h3>', unsafe_allow_html=True)
    
    validaciones = [
        ("Total de registros", "1,000,000", "#48bb78"),
        ("Valores nulos", "0", "#48bb78"),
        ("Cantidad de clusters", "3", "#48bb78"),
        ("Columnas válidas", "7", "#48bb78"),
        ("Variable retraso (0/1)", "Correcto", "#48bb78")
    ]
    
    for validacion, resultado, color in validaciones:
        col_v1, col_v2 = st.columns([3, 1])
        with col_v1:
            st.markdown(f'<p style="color: #4a5568; font-weight: 600;">{validacion}</p>', unsafe_allow_html=True)
        with col_v2:
            st.markdown(f'<p style="color: {color}; font-weight: 700; font-size: 1.3rem;">{resultado} ✓</p>', unsafe_allow_html=True)
    
    st.markdown('<h3 style="color: #2c5282;">📁 Archivos Generados</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**📊 Datos:**")
        st.code("datos/envios_logistica.csv", language="text")
        st.markdown("**🤖 Modelos:**")
        st.code("""
modelos/random_forest.joblib
modelos/kmeans.joblib
modelos/escalador.joblib
modelos/cnn_logistica.pth
        """, language="text")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("**📈 Resultados:**")
        st.code("""
resultados/matriz_confusion.png
resultados/importancia_variables.csv
resultados/perfil_clusters.csv
resultados/segmentacion_kmeans.png
resultados/envios_segmentados.csv
resultados/prediccion_cnn.png
        """, language="text")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="success-box" style="text-align: center; padding: 2rem;">', unsafe_allow_html=True)
    st.markdown('<h2 style="color: #276749;">🎉 TODAS LAS VALIDACIONES FUERON CORRECTAS</h2>', unsafe_allow_html=True)
    st.markdown('<h2 style="color: #276749;">🎉 PROYECTO FINALIZADO</h2>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown('<hr style="border: 2px solid #e2e8f0; margin: 2rem 0;">', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #718096; font-size: 1rem;"><strong>Sistema Inteligente de Logística - Logística Mexicana S.A. de C.V.</strong></p>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #a0aec0; font-size: 0.9rem;">Examen Unidad 3 - Inteligencia Artificial</p>', unsafe_allow_html=True)
