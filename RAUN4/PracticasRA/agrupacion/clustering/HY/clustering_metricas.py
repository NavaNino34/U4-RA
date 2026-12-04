"""
Evaluación de modelos de clustering - Métricas de aprendizaje no supervisado
Algoritmo: K-Means (el mismo de la actividad anterior)
Caso práctico: segmentación de clientes de una ferretería

NOTA: los datos son SIMULADOS (3 tipos de cliente), igual que en la actividad anterior.
Métricas calculadas por experimento (k = número de grupos):
  - Silhouette Score        (mayor es mejor)
  - Inercia (WCSS)          (menor es mejor; se usa con el método del codo)
  - Davies-Bouldin Index    (menor es mejor)
  - Calinski-Harabasz Index (mayor es mejor; métrica adicional)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)

# 1. Datos simulados de clientes de una ferretería (misma base de la actividad anterior)
np.random.seed(42)
datos = pd.DataFrame({
    "compras_al_mes": np.concatenate([
        np.random.normal(2, 0.8, 80),    # particulares
        np.random.normal(10, 2, 60),     # maestros de obra / contratistas
        np.random.normal(4, 1, 30),      # constructoras
    ]),
    "ticket_promedio": np.concatenate([
        np.random.normal(350, 100, 80),
        np.random.normal(1200, 250, 60),
        np.random.normal(8000, 1500, 30),
    ]),
})
datos = datos.clip(lower=0.5)  # evitar valores negativos
print(f"Datos: {datos.shape[0]} clientes x {datos.shape[1]} variables\n")

# 2. Escalar (el ticket está en miles y las compras en unidades)
escalador = StandardScaler()
X = escalador.fit_transform(datos)

# 3. Experimentos: K-Means con distinto número de grupos ---------------------
ks = list(range(2, 9))
filas = []
modelos = {}
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    modelos[k] = km
    filas.append({
        "k": k,
        "Silhouette": silhouette_score(X, km.labels_),
        "Inercia": km.inertia_,
        "Davies-Bouldin": davies_bouldin_score(X, km.labels_),
        "Calinski-Harabasz": calinski_harabasz_score(X, km.labels_),
    })

tabla = pd.DataFrame(filas).set_index("k")
tabla.to_csv("tabla_resultados.csv")

print("=== TABLA COMPARATIVA DE RESULTADOS ===")
print(tabla.round(4).to_string())

mejor_sil = tabla["Silhouette"].idxmax()
mejor_db = tabla["Davies-Bouldin"].idxmin()
mejor_ch = tabla["Calinski-Harabasz"].idxmax()
print("\n=== MEJOR k SEGUN CADA METRICA ===")
print(f"Silhouette (max):         k = {mejor_sil}  ({tabla.loc[mejor_sil, 'Silhouette']:.4f})")
print(f"Davies-Bouldin (min):     k = {mejor_db}  ({tabla.loc[mejor_db, 'Davies-Bouldin']:.4f})")
print(f"Calinski-Harabasz (max):  k = {mejor_ch}  ({tabla.loc[mejor_ch, 'Calinski-Harabasz']:.1f})")
print("Inercia: siempre baja al aumentar k; se busca el 'codo' en la gráfica.")

# 4. Gráfica 1: métricas vs número de clusters --------------------------------
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
cfg = [
    ("Inercia", "Inercia (método del codo)", "tab:blue"),
    ("Silhouette", "Silhouette Score (mayor = mejor)", "tab:green"),
    ("Davies-Bouldin", "Davies-Bouldin (menor = mejor)", "tab:red"),
    ("Calinski-Harabasz", "Calinski-Harabasz (mayor = mejor)", "tab:purple"),
]
for a, (col, titulo, color) in zip(ax.ravel(), cfg):
    a.plot(tabla.index, tabla[col], "o-", color=color)
    a.set_title(titulo)
    a.set_xlabel("Número de clusters (k)")
    a.set_ylabel(col)
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafica_metricas_vs_k.png", dpi=150)
plt.close()

# 5. Gráfica 2: clusters para varios k (en las variables originales) ----------
ks_vis = [2, 3, 4]
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, k in zip(ax, ks_vis):
    km = modelos[k]
    centros = escalador.inverse_transform(km.cluster_centers_)
    a.scatter(datos["compras_al_mes"], datos["ticket_promedio"],
              c=km.labels_, cmap="viridis", s=35, alpha=0.8)
    a.scatter(centros[:, 0], centros[:, 1], c="red", marker="X", s=200,
              edgecolors="white", label="Centroides")
    a.set_title(f"K-Means con k = {k}\nSilhouette = {tabla.loc[k, 'Silhouette']:.3f}")
    a.set_xlabel("Compras al mes")
    a.set_ylabel("Ticket promedio (MXN)")
    a.legend()
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafica_clusters.png", dpi=150)
plt.close()

# 6. Perfil de los clusters del mejor k ---------------------------------------
datos["cluster"] = modelos[mejor_sil].labels_
print(f"\n=== PERFIL PROMEDIO DE CADA CLUSTER (k = {mejor_sil}) ===")
perfil = datos.groupby("cluster").mean().round(1)
perfil["clientes"] = datos.groupby("cluster").size()
print(perfil.to_string())