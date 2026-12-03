
# ==========================================
# ESTEPHANY NICOL NC 0120
# CASO 2: IDENTIFICACIÓN DE PROBLEMAS (SIMULADOS)
# DATASET: IRIS
# ==========================================

import pandas as pd
import numpy as np
import os

# ==========================================
# PREPARACIÓN DE CARPETAS
# ==========================================

# Obtener la carpeta donde está guardado el programa
if "__file__" in globals():
    carpeta_programa = os.path.dirname(os.path.abspath(__file__))
else:
    carpeta_programa = os.getcwd()

# Buscar iris.csv en las ubicaciones posibles
rutas = [
    os.path.join(carpeta_programa, "datos", "iris.csv"),
    os.path.join(carpeta_programa, "caso2-iris", "datos", "iris.csv"),
    os.path.join(carpeta_programa, "..", "datos", "iris.csv"),
    os.path.join(carpeta_programa, "..", "caso2-iris", "datos", "iris.csv"),
    os.path.join(os.getcwd(), "datos", "iris.csv"),
    os.path.join(os.getcwd(), "caso2-iris", "datos", "iris.csv")
]

ruta_archivo = None

for ruta in rutas:
    if os.path.isfile(ruta):
        ruta_archivo = os.path.abspath(ruta)
        break

if ruta_archivo is None:
    raise FileNotFoundError(
        "No se encontró iris.csv. "
        "Coloca el archivo dentro de la carpeta datos."
    )

# Crear carpeta de resultados junto a la carpeta datos
carpeta_proyecto = os.path.dirname(os.path.dirname(ruta_archivo))
carpeta_resultados = os.path.join(carpeta_proyecto, "resultados")
os.makedirs(carpeta_resultados, exist_ok=True)

print("🌸 Iniciando análisis de Flores Iris...\n")

# ==========================================
# 1. CARGAR EL ARCHIVO ORIGINAL
# ==========================================

df_original = pd.read_csv(ruta_archivo)

# Normalizar nombres de columnas
df_original.columns = (
    df_original.columns
    .str.strip()
    .str.lower()
    .str.replace(".", "_", regex=False)
    .str.replace(" ", "_", regex=False)
)

# Comprobar columnas necesarias
if "sepal_length" not in df_original.columns:
    raise ValueError("No se encontró la columna sepal_length.")

if "sepal_width" not in df_original.columns:
    raise ValueError("No se encontró la columna sepal_width.")

# 2. Crear una copia para "ensuciar" y probar
df_prueba = df_original.copy()

# ==========================================
# FASE A: SIMULACIÓN DE ERRORES
# ==========================================

# Comprobar que existan suficientes filas
if len(df_prueba) < 6:
    raise ValueError("El archivo necesita tener al menos 6 filas.")

# Error 1: Dato nulo
df_prueba.loc[0, "sepal_length"] = np.nan

# Error 2: Registro duplicado
df_prueba = pd.concat(
    [df_prueba, df_prueba.iloc[[1]]],
    ignore_index=True
)

# Error 3: Tipo de dato incorrecto
df_prueba["sepal_width"] = df_prueba["sepal_width"].astype(object)
df_prueba.loc[2, "sepal_width"] = "desconocido"

# Error 4: Valor atípico extremo
df_prueba.loc[5, "sepal_length"] = 1000.0

# ==========================================
# FASE B: DETECCIÓN Y LIMPIEZA
# ==========================================

print("===== 1. DIMENSIONES TRAS 'ENSUCIAR' =====")
print(f"Filas: {df_prueba.shape[0]}\n")

print("===== 2. DETECCIÓN DE NULOS =====")
print(df_prueba.isnull().sum(), "\n")

print("===== 3. DETECCIÓN DE DUPLICADOS =====")
print(f"Duplicados encontrados: {df_prueba.duplicated().sum()}\n")

print("===== 4. REVISIÓN DE TIPOS DE DATOS =====")
print(df_prueba.dtypes, "\n")

# Truco para encontrar texto en columnas numéricas
print("===== 5. FORZANDO CONVERSIÓN NUMÉRICA =====")

# 'coerce' convierte lo que no sea número en NaN
sepal_width_limpio = pd.to_numeric(
    df_prueba["sepal_width"],
    errors="coerce"
)

errores_tipo = (
    sepal_width_limpio.isnull()
    & df_prueba["sepal_width"].notnull()
)

print(f"Filas con texto en lugar de número: {errores_tipo.sum()}\n")

print("===== 6. DETECCIÓN DE ATÍPICOS =====")
print("Valores de sepal_length mayores a 10 cm:")
print(df_prueba[df_prueba["sepal_length"] > 10], "\n")

# ==========================================
# FASE C: CORRECCIÓN
# ==========================================

df_corregido = df_prueba.copy()

# 1. Eliminar duplicados
df_corregido = df_corregido.drop_duplicates()

# 2. Corregir tipo de dato
df_corregido["sepal_width"] = pd.to_numeric(
    df_corregido["sepal_width"],
    errors="coerce"
)

df_corregido["sepal_length"] = pd.to_numeric(
    df_corregido["sepal_length"],
    errors="coerce"
)

# 3. Rellenar los NaN con la mediana
df_corregido["sepal_width"] = df_corregido["sepal_width"].fillna(
    df_corregido["sepal_width"].median()
)

df_corregido["sepal_length"] = df_corregido["sepal_length"].fillna(
    df_corregido["sepal_length"].median()
)

# 4. Guardar resultado
ruta_resultado = os.path.join(
    carpeta_resultados,
    "iris_revisado.csv"
)

df_corregido.to_csv(ruta_resultado, index=False)

print("✅ Dataset corregido guardado en resultados/iris_revisado.csv")
print("\n🎉 ¡Análisis del Caso 2 completado con éxito!")
print("ESTEPHANY NICOL NC 0120")
