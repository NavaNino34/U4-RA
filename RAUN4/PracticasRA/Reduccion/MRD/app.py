import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness

# ---------------------------------------------------------------------------
# 1. Datos y preparación (mismos datos y semilla de la Actividad 2)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
columnas = [
    "diametro_mm", "peso_g", "temperatura_C", "presion_bar", "vibracion_mm_s",
    "velocidad_rpm", "humedad_pct", "espesor_mm", "torque_Nm", "consumo_kW",
]
n_ok, n_def = 1000, 60

factores = rng.normal(size=(n_ok, 3))
carga = rng.normal(size=(3, 10))
X_ok = factores @ carga + rng.normal(scale=0.4, size=(n_ok, 10))

factores_d = rng.normal(size=(n_def, 3))
X_def = factores_d @ carga + rng.normal(scale=0.4, size=(n_def, 10))
X_def[:, [1, 4, 8]] += rng.normal(loc=3.0, scale=0.8, size=(n_def, 3))

X = np.vstack([X_ok, X_def])
etiqueta = np.array([0] * n_ok + [1] * n_def)
df = pd.DataFrame(X, columns=columnas)
print(f"Dimensiones originales: {df.shape} (piezas x sensores)")

X_scaled = StandardScaler().fit_transform(df)
dist_orig = pdist(X_scaled)  # distancias entre todos los pares de piezas

# ---------------------------------------------------------------------------
# 2. Métricas para k = 1..10 componentes
# ---------------------------------------------------------------------------
filas = []
for k in range(1, 11):
    pca = PCA(n_components=k).fit(X_scaled)
    Z = pca.transform(X_scaled)
    X_rec = pca.inverse_transform(Z)

    # Métrica 1: preservación de varianza
    var_acum = pca.explained_variance_ratio_.sum()

    # Métrica 2: preservación de distancias
    dist_red = pdist(Z)
    r_pearson = pearsonr(dist_orig, dist_red)[0]
    r_spearman = spearmanr(dist_orig, dist_red)[0]
    trust = trustworthiness(X_scaled, Z, n_neighbors=10)

    # Métrica 3: reconstrucción del error
    mse = np.mean((X_scaled - X_rec) ** 2)

    filas.append({
        "Componentes (k)": k,
        "Varianza acumulada": var_acum,
        "Corr. distancias (Pearson)": r_pearson,
        "Corr. distancias (Spearman)": r_spearman,
        "Trustworthiness": trust,
        "Error de reconstrucción (MSE)": mse,
    })
    print(f"k={k:2d} | var={var_acum:.4f} | pearson={r_pearson:.4f} | "
          f"spearman={r_spearman:.4f} | trust={trust:.4f} | MSE={mse:.4f}")

tabla = pd.DataFrame(filas)
tabla.to_csv("tabla_metricas_pca.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Tabla comparativa de configuraciones
# ---------------------------------------------------------------------------
k_95 = int(np.argmax(tabla["Varianza acumulada"].values >= 0.95) + 1)
configs = sorted({2, 3, k_95, 6})
comparativa = tabla[tabla["Componentes (k)"].isin(configs)].copy()
print("\n=== Tabla comparativa (configuraciones seleccionadas) ===")
print(comparativa.rename(columns={
    "Componentes (k)": "k", "Varianza acumulada": "Var.acum",
    "Corr. distancias (Pearson)": "Pearson", "Corr. distancias (Spearman)": "Spearman",
    "Trustworthiness": "Trust", "Error de reconstrucción (MSE)": "MSE",
}).round(4).to_string(index=False))
print(f"\nMínimo de componentes para >= 95% de varianza: k = {k_95}")
comparativa.to_csv("tabla_comparativa_pca.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Detección de defectos con la configuración de la Actividad 2 (k = 3)
# ---------------------------------------------------------------------------
pca_3 = PCA(n_components=3).fit(X_scaled[:n_ok])
X_rec3 = pca_3.inverse_transform(pca_3.transform(X_scaled))
error = ((X_scaled - X_rec3) ** 2).sum(axis=1)
umbral = np.percentile(error[:n_ok], 99)
alerta = error > umbral
detectadas = int((alerta & (etiqueta == 1)).sum())
falsas = int((alerta & (etiqueta == 0)).sum())
print(f"\nError de reconstrucción medio  - piezas buenas:      {error[:n_ok].mean():.3f}")
print(f"Error de reconstrucción medio  - piezas defectuosas: {error[n_ok:].mean():.3f}")
print(f"Umbral (percentil 99): {umbral:.2f}")
print(f"Defectos detectados: {detectadas} de {n_def} ({detectadas / n_def:.0%})")
print(f"Falsas alarmas: {falsas} de {n_ok} ({falsas / n_ok:.1%})")

# ---------------------------------------------------------------------------
# 5. Gráficas: métricas vs. número de componentes
# ---------------------------------------------------------------------------
ks = tabla["Componentes (k)"]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

axes[0].plot(ks, tabla["Varianza acumulada"], "o-", color="darkorange")
axes[0].axhline(0.95, color="gray", ls="--", label="Umbral 95%")
axes[0].axvline(k_95, color="gray", ls=":")
axes[0].set_title("Métrica 1: Preservación de varianza")
axes[0].set_xlabel("Número de componentes (k)")
axes[0].set_ylabel("Varianza acumulada")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(ks, tabla["Corr. distancias (Pearson)"], "o-", label="Pearson")
axes[1].plot(ks, tabla["Corr. distancias (Spearman)"], "s-", label="Spearman")
axes[1].plot(ks, tabla["Trustworthiness"], "^-", label="Trustworthiness")
axes[1].set_title("Métrica 2: Preservación de distancias")
axes[1].set_xlabel("Número de componentes (k)")
axes[1].set_ylabel("Valor de la métrica (1 = perfecto)")
axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(ks, tabla["Error de reconstrucción (MSE)"], "o-", color="tab:red")
axes[2].set_title("Métrica 3: Error de reconstrucción")
axes[2].set_xlabel("Número de componentes (k)")
axes[2].set_ylabel("MSE (datos estandarizados)")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("metricas_vs_componentes.png", dpi=150)

# Gráfica adicional: distancias originales vs reducidas (k=3) y error por pieza
pca3_all = PCA(n_components=3).fit(X_scaled)
Z3 = pca3_all.transform(X_scaled)
dist_red3 = pdist(Z3)
idx = np.random.default_rng(0).choice(len(dist_orig), 6000, replace=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].scatter(dist_orig[idx], dist_red3[idx], s=4, alpha=0.3)
lim = max(dist_orig[idx].max(), dist_red3[idx].max())
axes[0].plot([0, lim], [0, lim], "r--", label="Ideal (y = x)")
axes[0].set_title("Distancias originales vs. reducidas (k = 3)")
axes[0].set_xlabel("Distancia en 10 dimensiones")
axes[0].set_ylabel("Distancia en 3 dimensiones")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].hist(error[:n_ok], bins=40, alpha=0.7, color="tab:blue", label="Pieza buena")
axes[1].hist(error[n_ok:], bins=40, alpha=0.7, color="tab:red", label="Pieza defectuosa")
axes[1].axvline(umbral, color="black", ls="--", label="Umbral de alerta")
axes[1].set_title("Error de reconstrucción por pieza (k = 3)")
axes[1].set_xlabel("Error"); axes[1].set_ylabel("Número de piezas")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("distancias_y_error.png", dpi=150)
print("\nGráficas guardadas: metricas_vs_componentes.png, distancias_y_error.png")