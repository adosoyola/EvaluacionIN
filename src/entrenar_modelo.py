import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

MANIFEST_PATH = Path("data/manifests/recortes.csv")
MODELS_DIR = Path("models")
MODEL_YML = MODELS_DIR / "modelo_hog_svm.yml"
MODEL_JSON = MODELS_DIR / "modelo_hog_svm.json"

HOG_PARAMS = {
    "win_size": [72, 96],
    "block_size": [16, 16],
    "block_stride": [8, 8],
    "cell_size": [8, 8],
    "nbins": 9
}


def create_hog():
    return cv2.HOGDescriptor(
        tuple(HOG_PARAMS["win_size"]),
        tuple(HOG_PARAMS["block_size"]),
        tuple(HOG_PARAMS["block_stride"]),
        tuple(HOG_PARAMS["cell_size"]),
        HOG_PARAMS["nbins"]
    )


def extract_descriptor(hog, gray_img):
    resized = cv2.resize(gray_img, tuple(HOG_PARAMS["win_size"]), interpolation=cv2.INTER_AREA)
    desc = hog.compute(resized)
    return desc.flatten().astype(np.float32)


def main():
    if not MANIFEST_PATH.exists():
        print(f"No existe {MANIFEST_PATH}. Ejecuta primero src/preparar_dataset.py")
        return

    df = pd.read_csv(MANIFEST_PATH)
    classes = sorted(df["clase"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    hog = create_hog()
    X_list, y_list = [], []

    for _, row in df.iterrows():
        img_gray = cv2.imread(row["crop_path"], cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            continue
        X_list.append(extract_descriptor(hog, img_gray))
        y_list.append(class_to_idx[row["clase"]])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32).reshape(-1, 1)

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(1.0)
    svm.train(X, cv2.ml.ROW_SAMPLE, y)

    _, preds = svm.predict(X)
    acc = float((preds.flatten().astype(np.int32) == y.flatten()).mean())

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    svm.save(str(MODEL_YML))

    meta = {
        "classes": classes,
        "rows": 4,
        "cols": 8,
        "hog": HOG_PARAMS,
        "train_accuracy": acc,
        "total_samples": int(len(y.flatten()))
    }
    with open(MODEL_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Modelo guardado en {MODEL_YML} | Train Accuracy: {acc:.4f} | Clases: {classes}")


if __name__ == "__main__":
    main()