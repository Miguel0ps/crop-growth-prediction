from joblib import load

def cargar_modelos(rf_path="random_forest_model.pkl", svm_path="svm_model.pkl"):
    """
    Carga los modelos Random Forest y SVM desde archivos .pkl
    Retorna: modelo_rf, modelo_svm
    """
    try:
        modelo_rf = load(rf_path)
        modelo_svm = load(svm_path)
        print("✅ Modelos cargados correctamente.\n")
        return modelo_rf, modelo_svm
    except Exception as e:
        print("❌ Error al cargar los modelos:", e)
        raise
