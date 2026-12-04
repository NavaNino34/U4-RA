import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)

# 1. Generar datos simulados de sensores -------------------------------------
columnas = [
    "diametro_mm", "peso_g", "temperatura_C", "presion_bar", "vibracion_mm_s",
    "velocidad_rpm", "humedad_pct", "espesor_mm", "torque_Nm", "consumo_kW",
]
n_ok, n_def = 1000, 60

# Las variables de una máquina sana están correlacionadas (comparten 3 factores)
factores = rng.normal(size=(n_ok, 3))
carga = rng.normal(size=(3, 10))
X_ok = factores @ carga + rng.normal(scale=0.4, size=(n_ok, 10))

# Piezas defectuosas: desviaciones fuera del patrón normal en varias variables
factores_d = rng.normal(size=(n_def, 3))
X_def = factores_d @ carga + rng.normal(scale=0.4, size=(n_def, 10))
X_def[:, [1, 4, 8]] += rng.normal(loc=3.0, scale=0.8, size=(n_def, 3))

X = np.vstack([X_ok, X_def])
etiqueta = np.array([0] * n_ok + [1] * n_def)  # 0 = buena, 1 = defectuosa
df = pd.DataFrame(X, columns=columnas)
print(f"Dimensiones originales: {df.shape} (piezas x sensores)")

# 2. Estandarizar -------------------------------------------------------------
X_scaled = StandardScaler().fit_transform(df)

# 3. PCA a 2 componentes para visualizar -------------------------------------
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)
var = pca_2d.explained_variance_ratio_
print(f"Varianza explicada PC1={var[0]:.1%}, PC2={var[1]:.1%}, total={var.sum():.1%}")

# 4. Detección de defectos con error de reconstrucción (PCA con 3 componentes)
pca_3 = PCA(n_components=3).fit(X_scaled[:n_ok])  # se ajusta solo con piezas buenas
X_rec = pca_3.inverse_transform(pca_3.transform(X_scaled))
error = ((X_scaled - X_rec) ** 2).sum(axis=1)
umbral = np.percentile(error[:n_ok], 99)
alerta = error > umbral

detectadas = (alerta & (etiqueta == 1)).sum()
falsas = (alerta & (etiqueta == 0)).sum()
print(f"Umbral de error: {umbral:.2f}")
print(f"Defectos detectados: {detectadas} de {n_def} ({detectadas / n_def:.0%})")
print(f"Falsas alarmas: {falsas} de {n_ok} piezas buenas ({falsas / n_ok:.1%})")

# 5. Gráficas -----------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

# 5a. Piezas en el espacio de 2 componentes
axes[0].scatter(X_2d[etiqueta == 0, 0], X_2d[etiqueta == 0, 1],
                c="tab:blue", s=12, alpha=0.5, label="Pieza buena")
axes[0].scatter(X_2d[etiqueta == 1, 0], X_2d[etiqueta == 1, 1],
                c="tab:red", s=30, marker="x", label="Pieza defectuosa")
axes[0].set_title("PCA: piezas en 2 componentes")
axes[0].set_xlabel(f"PC1 ({var[0]:.1%})")
axes[0].set_ylabel(f"PC2 ({var[1]:.1%})")
axes[0].legend()
axes[0].grid(alpha=0.3)

# 5b. Varianza explicada
pca_full = PCA().fit(X_scaled)
axes[1].bar(range(1, 11), pca_full.explained_variance_ratio_, alpha=0.7, label="Individual")
axes[1].plot(range(1, 11), np.cumsum(pca_full.explained_variance_ratio_),
             "o-", color="darkorange", label="Acumulada")
axes[1].set_title("Varianza explicada por componente")
axes[1].set_xlabel("Componente principal")
axes[1].set_ylabel("Proporción de varianza")
axes[1].legend()
axes[1].grid(alpha=0.3)

# 5c. Error de reconstrucción
axes[2].hist(error[:n_ok], bins=40, alpha=0.7, color="tab:blue", label="Pieza buena")
axes[2].hist(error[n_ok:], bins=40, alpha=0.7, color="tab:red", label="Pieza defectuosa")
axes[2].axvline(umbral, color="black", linestyle="--", label="Umbral de alerta")
axes[2].set_title("Error de reconstrucción (detección de defectos)")
axes[2].set_xlabel("Error")
axes[2].set_ylabel("Número de piezas")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("pca_manufactura_resultado.png", dpi=150)
plt.show()