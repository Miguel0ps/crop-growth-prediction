import numpy as np
from tabulate import tabulate
import csv

def predecir_y_guardar(modelo_rf, modelo_svm, X, output_csv="predicciones_resultados.csv"):
    """
    Recibe modelos y un DataFrame X con las columnas que espera el modelo.
    Devuelve la lista de resultados y guarda un CSV.
    """
    pred_rf = modelo_rf.predict(X)
    prob_rf = modelo_rf.predict_proba(X).max(axis=1)

    pred_svm = modelo_svm.predict(X)
    prob_svm = modelo_svm.predict_proba(X).max(axis=1)

    resultados = []
    for i, (rf, prf, svm, psvm) in enumerate(zip(pred_rf, prob_rf, pred_svm, prob_svm)):
        if prf > psvm:
            mejor = "Random Forest"
            pred_mejor = rf
            conf_mejor = prf
        else:
            mejor = "SVM"
            pred_mejor = svm
            conf_mejor = psvm
        resultados.append([i+1, rf, f"{prf:.4f}", svm, f"{psvm:.4f}", pred_mejor, f"{conf_mejor:.4f}", mejor])

    # Guardar CSV
    headers = ["Fila", "RF Pred", "RF Conf", "SVM Pred", "SVM Conf", "Mejor Pred", "Conf Mejor", "Modelo Mejor"]
    with open(output_csv, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(resultados)
    
    return resultados, headers
