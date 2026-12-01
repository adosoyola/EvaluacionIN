import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from preparar_dataset import ROWS, COLS, OUT_W, OUT_H, select_corners, rectify_grid, crop_slot
from entrenar_modelo import create_hog, extract_descriptor

MODEL_YML = Path("models/modelo_hog_svm.yml")
MODEL_JSON = Path("models/modelo_hog_svm.json")
OUTPUTS_DIR = Path("outputs")


def draw_predictions(rectified, rows_data):
    canvas = rectified.copy()
    cell_w = OUT_W / COLS
    cell_h = OUT_H / ROWS

    for item in rows_data:
        idx = item["posicion"] - 1
        fila = idx // COLS
        col = idx % COLS
        x1 = int(col * cell_w)
        y1 = int(fila * cell_h)
        x2 = int((col + 1) * cell_w)
        y2 = int((fila + 1) * cell_h)

        color = (120, 120, 120) if item["clase_predicha"] == "vacio" else (0, 220, 100)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas, f"P{item['posicion']}: {item['clase_predicha'][:10]}",
            (x1 + 6, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
        )
        cv2.putText(
            canvas, f"(F{item['fila']},C{item['columna']})",
            (x1 + 6, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 220, 255), 1
        )

    return canvas


def main():
    parser = argparse.ArgumentParser(description="Predice las 32 posiciones de la bandeja.")
    parser.add_argument("imagen", help="Ruta a la fotografía JPG nueva (ej. data/test/captura_016.jpg)")
    args = parser.parse_args()

    if not MODEL_YML.exists() or not MODEL_JSON.exists():
        print("Primero entrena el modelo con src/entrenar_modelo.py")
        return

    img = cv2.imread(args.imagen)
    if img is None:
        print(f"No se pudo cargar la imagen: {args.imagen}")
        return

    with open(MODEL_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    classes = meta["classes"]

    svm = cv2.ml.SVM_load(str(MODEL_YML))
    hog = create_hog()

    print("Selecciona las 4 esquinas exteriores de la cuadrícula (TL, TR, BR, BL)...")
    corners = select_corners(img)
    rect = rectify_grid(img, corners)

    predicciones = []
    for idx in range(ROWS * COLS):
        pos_num = idx + 1
        fila = idx // COLS + 1
        col = idx % COLS + 1

        crop = crop_slot(rect, idx)
        desc = extract_descriptor(hog, crop).reshape(1, -1)
        _, pred_val = svm.predict(desc)
        pred_idx = int(pred_val[0][0])
        clase_pred = classes[pred_idx] if 0 <= pred_idx < len(classes) else "desconocido"

        predicciones.append({
            "posicion": pos_num,
            "fila": fila,
            "columna": col,
            "clase_predicha": clase_pred
        })

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    img_out = draw_predictions(rect, predicciones)
    cv2.imwrite(str(OUTPUTS_DIR / "bandeja_predicha.png"), img_out)

    df_pred = pd.DataFrame(predicciones)
    df_pred.to_csv(OUTPUTS_DIR / "predicciones.csv", index=False, encoding="utf-8")

    conteo = {c: int((df_pred["clase_predicha"] == c).sum()) for c in classes}
    posiciones_por_clase = {
        c: df_pred[df_pred["clase_predicha"] == c][["posicion", "fila", "columna"]].to_dict(orient="records")
        for c in classes
    }
    resumen = {
        "imagen_analizada": str(Path(args.imagen).as_posix()),
        "total_posiciones": ROWS * COLS,
        "total_vacios": conteo.get("vacio", 0),
        "total_ocupados": (ROWS * COLS) - conteo.get("vacio", 0),
        "conteo_por_categoria": conteo,
        "posiciones_por_categoria": posiciones_por_clase
    }
    with open(OUTPUTS_DIR / "resumen_bandeja.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print("Predicción completada. Archivos guardados en outputs/:")
    print("- outputs/bandeja_predicha.png")
    print("- outputs/predicciones.csv")
    print("- outputs/resumen_bandeja.json")


if __name__ == "__main__":
    main()