import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Cargar dataset de clientes
df = pd.read_csv("clientes_limpio.csv")

# 2. Selección de variables relevantes
X = df[["gasto_anual", "num_compras", "avg_ticket", "ultima_compra_dias"]]

# 3. Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Entrenamiento KMeans con k=3
kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

# 5. Visualización rápida (usamos gasto vs compras como referencia)
plt.figure(figsize=(10, 6))
plt.scatter(df["gasto_anual"], df["num_compras"], c=df["cluster"], cmap="Set1", s=80)
plt.xlabel("Gasto anual")
plt.ylabel("Número de compras")
plt.title("Clustering de clientes con KMeans (k=3)")
plt.grid()
plt.show()

# 6. Guardar scaler y modelo
joblib.dump(scaler, "scaler.pkl")
joblib.dump(kmeans, "modelo_clientes.pkl")

print("✅ Entrenamiento finalizado. Modelos guardados: scaler.pkl y modelo_clientes.pkl")
print(df.head())