import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import silhouette_score, davies_bouldin_score
import scipy.cluster.hierarchy as sch
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

# Configuración de la página
st.set_page_config(
    page_title="ML Models: LDA & Hierarchical Clustering",
    page_icon="🤖",
    layout="wide"
)

# Título principal
st.title("🧠 Tarea Investigativa: Modelos Supervisados vs No Supervisados")
st.markdown("**Modelos:** LDA (Supervisado) + Clustering Jerárquico Ward (No Supervisado)")

# Sidebar para configuración
st.sidebar.header("Configuración")
dataset_option = st.sidebar.selectbox(
    "Seleccionar Dataset",
    ["Iris", "Wine"]
)

# Cargar datos
@st.cache_data
def load_data(dataset_name):
    if dataset_name == "Iris":
        data = load_iris()
    else:
        data = load_wine()
    
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    feature_names = data.feature_names
    target_names = data.target_names
    
    return X, y, feature_names, target_names

X, y, feature_names, target_names = load_data(dataset_option)

# Mostrar información del dataset
st.sidebar.subheader("Información del Dataset")
st.sidebar.write(f"**Dataset:** {dataset_option}")
st.sidebar.write(f"**Muestras:** {X.shape[0]}")
st.sidebar.write(f"**Características:** {X.shape[1]}")
st.sidebar.write(f"**Clases:** {len(target_names)}")

# Pestañas principales
tab1, tab2, tab3 = st.tabs([
    "📊 Análisis Exploratorio", 
    "🎯 Modelo Supervisado (LDA)", 
    "🔍 Modelo No Supervisado (Clustering Jerárquico)"
])

# TAB 1: Análisis Exploratorio
with tab1:
    st.header("Análisis Exploratorio de Datos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Primeras filas del dataset")
        display_df = X.copy()
        display_df['Target'] = y
        st.dataframe(display_df.head(10))
    
    with col2:
        st.subheader("Estadísticas descriptivas")
        st.dataframe(X.describe())
    
    # Visualizaciones
    st.subheader("Visualizaciones")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Gráfico de distribución de clases
    class_dist = y.value_counts().sort_index()
    axes[0].bar([target_names[i] for i in class_dist.index], class_dist.values)
    axes[0].set_title('Distribución de Clases')
    axes[0].set_xlabel('Clases')
    axes[0].set_ylabel('Frecuencia')
    
    # Matriz de correlación
    numeric_df = X.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        corr_matrix = numeric_df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=axes[1])
        axes[1].set_title('Matriz de Correlación')
    
    plt.tight_layout()
    st.pyplot(fig)

# TAB 2: Modelo Supervisado - LDA
with tab2:
    st.header("🎯 Modelo Supervisado: Linear Discriminant Analysis (LDA)")
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Escalar datos
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entrenar modelo LDA
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train_scaled, y_train)
    y_pred = lda.predict(X_test_scaled)
    y_proba = lda.predict_proba(X_test_scaled)
    
    # Calcular métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Mostrar métricas
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{accuracy:.4f}")
    with col2:
        st.metric("Precision", f"{precision:.4f}")
    with col3:
        st.metric("Recall", f"{recall:.4f}")
    with col4:
        st.metric("F1-Score", f"{f1:.4f}")
    
    # Visualización de resultados LDA
    st.subheader("Visualización LDA")
    
    # Aplicar LDA para visualización 2D
    lda_vis = LinearDiscriminantAnalysis(n_components=2)
    X_lda_vis = lda_vis.fit_transform(X_train_scaled, y_train)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Gráfico LDA
    scatter = axes[0].scatter(X_lda_vis[:, 0], X_lda_vis[:, 1], c=y_train, cmap='viridis')
    axes[0].set_xlabel('Componente LDA 1')
    axes[0].set_ylabel('Componente LDA 2')
    axes[0].set_title('Proyección LDA - Datos de Entrenamiento')
    legend1 = axes[0].legend(*scatter.legend_elements(), title="Clases")
    axes[0].add_artist(legend1)
    
    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names, ax=axes[1])
    axes[1].set_title('Matriz de Confusión')
    axes[1].set_xlabel('Predicción')
    axes[1].set_ylabel('Real')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Prueba interactiva
    st.subheader("🔧 Prueba Interactiva - Predicción con LDA")
    
    st.write("Ingresa valores para predecir la clase:")
    
    # Crear sliders dinámicamente basados en las características del dataset
    input_values = []
    cols = st.columns(3)
    
    for i, feature in enumerate(feature_names):
        with cols[i % 3]:
            min_val = float(X[feature].min())
            max_val = float(X[feature].max())
            default_val = float(X[feature].mean())
            
            value = st.slider(
                f"{feature}",
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                step=(max_val - min_val) / 100
            )
            input_values.append(value)
    
    if st.button("Predecir Clase"):
        # Preprocesar entrada
        input_array = np.array(input_values).reshape(1, -1)
        input_scaled = scaler.transform(input_array)
        
        # Predecir
        prediction = lda.predict(input_scaled)[0]
        probabilities = lda.predict_proba(input_scaled)[0]
        
        st.success(f"**Clase predicha:** {target_names[prediction]}")
        
        # Mostrar probabilidades
        prob_df = pd.DataFrame({
            'Clase': target_names,
            'Probabilidad': probabilities
        })
        st.bar_chart(prob_df.set_index('Clase'))

# TAB 3: Modelo No Supervisado - Clustering Jerárquico
with tab3:
    st.header("🔍 Modelo No Supervisado: Clustering Jerárquico (Ward)")
    
    # Preparar datos
    X_scaled = StandardScaler().fit_transform(X)
    
    # Configuración del clustering
    col1, col2 = st.columns(2)
    
    with col1:
        n_clusters = st.slider(
            "Número de clusters",
            min_value=2,
            max_value=10,
            value=3,
            help="Selecciona el número de clusters para el algoritmo jerárquico"
        )
    
    with col2:
        linkage_method = st.selectbox(
            "Método de linkage",
            ["ward", "complete", "average", "single"],
            index=0,
            help="Método ward solo funciona con distancia euclidiana"
        )
    
    # Aplicar clustering jerárquico
    hierarchical = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric='euclidean',
        linkage=linkage_method
    )
    cluster_labels = hierarchical.fit_predict(X_scaled)
    
    # Calcular métricas de clustering
    silhouette_avg = silhouette_score(X_scaled, cluster_labels)
    db_index = davies_bouldin_score(X_scaled, cluster_labels)
    
    # Mostrar métricas
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Silhouette Score", f"{silhouette_avg:.4f}")
    with col2:
        st.metric("Davies-Bouldin Index", f"{db_index:.4f}")
    
    # Visualizaciones
    st.subheader("Visualización de Clusters")
    
    # Reducir dimensionalidad para visualización con PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Gráfico de clusters
    scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='tab10')
    axes[0].set_xlabel('Componente Principal 1')
    axes[0].set_ylabel('Componente Principal 2')
    axes[0].set_title(f'Clustering Jerárquico - {n_clusters} Clusters')
    legend2 = axes[0].legend(*scatter.legend_elements(), title="Clusters")
    axes[0].add_artist(legend2)
    
    # Dendrograma
    plt.subplot(1, 2, 2)
    dendrogram = sch.dendrogram(sch.linkage(X_scaled, method=linkage_method))
    plt.title(f'Dendrograma - Método {linkage_method.capitalize()}')
    plt.xlabel('Muestras')
    plt.ylabel('Distancia')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Análisis de clusters
    st.subheader("Análisis de Clusters")
    
    # Añadir etiquetas de cluster al dataset
    cluster_df = X.copy()
    cluster_df['Cluster'] = cluster_labels
    cluster_df['True_Label'] = y
    
    # Estadísticas por cluster
    cluster_stats = cluster_df.groupby('Cluster').mean()
    st.dataframe(cluster_stats)

# ZONA DE EXPORTACIÓN
st.markdown("---")
st.header("📤 Zona de Exportación")

export_tab1, export_tab2 = st.tabs(["📄 Exportar JSON para React", "💾 Exportar Modelo .pkl"])

with export_tab1:
    st.subheader("Exportación de Resultados a JSON")
    
    # Convertir a lista de manera segura
    feature_names_list = feature_names.tolist() if hasattr(feature_names, 'tolist') else list(feature_names)
    target_names_list = target_names.tolist() if hasattr(target_names, 'tolist') else list(target_names)
    
    # JSON para modelo supervisado
    supervised_json = {
        "model_type": "Supervised",
        "model_name": "Linear Discriminant Analysis (LDA)",
        "dataset_used": dataset_option,
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        },
        "feature_names": feature_names_list,
        "target_names": target_names_list
    }
    
    # JSON para modelo no supervisado
    unsupervised_json = {
        "model_type": "Unsupervised",
        "algorithm": "Hierarchical Clustering (Ward)",
        "parameters": {
            "n_clusters": n_clusters,
            "linkage_method": linkage_method,
            "metric": "euclidean"
        },
        "metrics": {
            "silhouette_score": float(silhouette_avg),
            "davies_bouldin": float(db_index)
        },
        "cluster_labels": cluster_labels.tolist(),
        "n_samples": len(cluster_labels),
        "n_features": X.shape[1]
    }
    
    # Añadir predicción actual si existe
    if 'prediction' in locals():
        supervised_json["current_prediction"] = {
            "input": input_values if 'input_values' in locals() else [],
            "output_class": int(prediction),
            "output_label": target_names[prediction]
        }
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**JSON Modelo Supervisado (LDA)**")
        st.json(supervised_json)
        st.download_button(
            label="📥 Descargar JSON Supervisado",
            data=json.dumps(supervised_json, indent=2),
            file_name=f"lda_results_{dataset_option.lower()}.json",
            mime="application/json"
        )
    
    with col2:
        st.write("**JSON Modelo No Supervisado (Clustering)**")
        st.json(unsupervised_json)
        st.download_button(
            label="📥 Descargar JSON No Supervisado",
            data=json.dumps(unsupervised_json, indent=2),
            file_name=f"hierarchical_clustering_results_{dataset_option.lower()}.json",
            mime="application/json"
        )

with export_tab2:
    st.subheader("Exportación de Modelos Entrenados (.pkl)")
    
    # Convertir a lista de manera segura (por si acaso)
    feature_names_list = feature_names.tolist() if hasattr(feature_names, 'tolist') else list(feature_names)
    target_names_list = target_names.tolist() if hasattr(target_names, 'tolist') else list(target_names)
    
    # Crear un diccionario con todos los modelos y preprocesadores
    model_package = {
        'supervised_model': lda,
        'unsupervised_model': hierarchical,
        'scaler': scaler,
        'feature_names': feature_names_list,
        'target_names': target_names_list,
        'dataset_info': {
            'name': dataset_option,
            'n_samples': X.shape[0],
            'n_features': X.shape[1]
        }
    }
    
    # Convertir a bytes
    model_bytes = pickle.dumps(model_package)
    
    st.write("**Paquete completo de modelos**")
    st.info("""
    Este archivo .pkl contiene:
    - Modelo LDA entrenado (supervisado)
    - Modelo Clustering Jerárquico entrenado (no supervisado)
    - Scaler para preprocesamiento
    - Nombres de características y clases
    - Información del dataset
    """)
    
    st.download_button(
        label="💾 Descargar Modelos .pkl",
        data=model_bytes,
        file_name=f"ml_models_{dataset_option.lower()}.pkl",
        mime="application/octet-stream"
    )

# Información adicional
st.sidebar.markdown("---")
st.sidebar.header("ℹ️ Información del Proyecto")
st.sidebar.info("""
**Modelos implementados:**
- 🎯 LDA (Linear Discriminant Analysis)
- 🔍 Clustering Jerárquico (Ward)

**Características:**
- Entrenamiento en tiempo real
- Métricas de evaluación
- Visualizaciones interactivas
- Exportación JSON & Pickle
""")