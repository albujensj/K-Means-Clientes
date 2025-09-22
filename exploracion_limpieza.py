import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df_raw = pd.read_csv('clientes.csv')
print("INFORMACIÓN DATOS ORIGINALES")
print(df_raw.head())
print(df_raw.info())
print(df_raw.describe())
print(df_raw.isnull().sum())

# Limpieza de datos
df_new = df_raw.dropna(how="any")
df_new = df_raw.drop_duplicates()

print("INFORMACIÓN DATOS LIMPIOS")
print(df_new.info())
print(df_new.describe())

# Guardar csv limpio
df_new.to_csv('clientes_limpio.csv', index=False)
