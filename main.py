import pandas as pd
from model_loader import cargar_modelos
from predictor import predecir_y_guardar
from tabulate import tabulate

# ============================
# Cargar modelos
# ============================
modelo_rf, modelo_svm = cargar_modelos()

# ============================
# Leer CSV de entrada
# ============================
csv_path = "Crop_recommendationV2.csv"
df = pd.read_csv(csv_path)
print(f"Archivo '{csv_path}' cargado con {len(df)} filas.\n")

# ============================
# Seleccionar columnas que espera el modelo
# ============================
columnas_modelo = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label', 'soil_moisture', 'soil_type', 'sunlight_exposure', 'wind_speed', 'co2_concentration', 'organic_matter', 'irrigation_frequency', 'crop_density', 'pest_pressure', 'fertilizer_usage', 'urban_area_proximity', 'water_source_type', 'frost_risk', 'water_usage_efficiency']
X = df[columnas_modelo]

# ============================
# Hacer predicciones y guardar CSV
# ============================
resultados, headers = predecir_y_guardar(modelo_rf, modelo_svm, X)

# ============================
# Mostrar primeras 10 filas
# ============================
print("Primeras 10 filas de resultados:\n")
print(tabulate(resultados[:10], headers=headers, tablefmt="fancy_grid"))
print(f"\n✅ Resultados completos guardados en 'predicciones_resultados.csv'.")
