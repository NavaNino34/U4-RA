# --- Algoritmos de agrupacion --- 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# --- Datos simulados de clientes de una ferretería ---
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

# --- Escalar (importante: el ticket está en miles y las compras en unidades) ---
escalador = StandardScaler()
X = escalador.fit_transform(datos)

# --- Método del codo ---
inercias = []
rango_k = range(1, 9)
for k in rango_k:
    inercias.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_)

plt.figure(figsize=(6, 4))
plt.plot(rango_k, inercias, marker="o")
plt.title("Método del codo")
plt.xlabel("Número de clusters (k)")
plt.ylabel("Inercia")
plt.grid(True)
plt.show()

# --- Modelo final (k = 3) ---
modelo = KMeans(n_clusters=3, random_state=42, n_init=10)
datos["cluster"] = modelo.fit_predict(X)
print("Coeficiente de silueta:", round(silhouette_score(X, datos["cluster"]), 3))

# --- Perfil promedio de cada grupo ---
print(datos.groupby("cluster").mean().round(1))

# --- Gráfica de la salida del modelo ---
centros = escalador.inverse_transform(modelo.cluster_centers_)

plt.figure(figsize=(8, 6))
plt.scatter(datos["compras_al_mes"], datos["ticket_promedio"],
            c=datos["cluster"], cmap="viridis", s=50, alpha=0.8)
plt.scatter(centros[:, 0], centros[:, 1], c="red", marker="X",
            s=250, label="Centroides")
plt.title("Segmentación de clientes de una ferretería con K-Means")
plt.xlabel("Compras al mes")
plt.ylabel("Ticket promedio (MXN)")
plt.legend()
plt.grid(True)
plt.show()