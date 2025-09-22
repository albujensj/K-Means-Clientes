from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# 1. Cargar scaler y modelo entrenado
scaler = joblib.load("scaler.pkl")
model = joblib.load("modelo_clientes.pkl")

# 2. Inicializar API
app = FastAPI(title="API de Clustering de Clientes")

# 3. Definir datos de entrada
class ClienteInput(BaseModel):
    gasto_anual: float
    num_compras: int
    avg_ticket: float
    ultima_compra_dias: int

@app.get("/")
def home():
    return {"message": "Bienvenido a la API de clustering de clientes"}

@app.post("/predict/")
def predict(cliente: ClienteInput):
    # Crear DataFrame con un solo cliente
    x_new = pd.DataFrame([[cliente.gasto_anual, cliente.num_compras, cliente.avg_ticket, cliente.ultima_compra_dias]], columns=["gasto_anual", "num_compras", "avg_ticket", "ultima_compra_dias"])
    
    # Escalar
    x_scaled = scaler.transform(x_new)
    
    # Predecir cluster
    cluster = model.predict(x_scaled)
    return {"cluster": int(cluster[0])}