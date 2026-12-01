import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROWS, COLS = 4, 8
OUT_W, OUT_H = 960, 600   # 8 cols * 120 px, 4 rows * 150 px
CROP_W, CROP_H = 72, 96

RAW_DIR = Path("data/raw")
LABELS_DIR = Path("data/labels")
RECT_DIR = Path("data/rectified")
CROPS_DIR = Path("data/crops")
MANIFEST_PATH = Path("data/manifests/recortes.csv")


def select_corners(image, window_name="Esquinas (TL, TR, BR, BL) - ESC cancela"):
    pts = []
    clone = image.copy()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])
            cv2.circle(clone, (x, y), 7, (0, 255, 0), -1)
            cv2.putText(
                clone, str(len(pts)), (x + 10, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
            cv2.imshow(window_name, clone)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, clone)
    cv2.setMouseCallback(window_name, on_mouse)

    while len(pts) < 4:
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("Selección cancelada.")

    cv2.waitKey(250)
    cv2.destroyAllWindows()
    return np.array(pts, dtype=np.float32)


def rectify_grid(image, corners):
    dst = np.array([
        [0, 0],
        [OUT_W - 1, 0],
        [OUT_W - 1, OUT_H - 1],
        [0, OUT_H - 1]
    ], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, matrix, (OUT_W, OUT_H))


def crop_slot(rectified, idx, margin_ratio=0.10):
    fila = idx // COLS
    col = idx % COLS
    cell_w = OUT_W / COLS
    cell_h = OUT_H / ROWS

    x1 = int(col * cell_w + cell_w * margin_ratio)
    x2 = int((col + 1) * cell_w - cell_w * margin_ratio)
    y1 = int(fila * cell_h + cell_h * margin_ratio)
    y2 = int((fila + 1) * cell_h - cell_h * margin_ratio)

    slot = rectified[y1:y2, x1:x2]
    gray = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)


def main():
    RECT_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    registros = []
    images = sorted(
        [p for p in RAW_DIR.iterdir() if p.is_file() and p.stem.startswith("img") and p.suffix.lower() in {".jpg", ".jpeg"}]
    )

    if not images:
        print("No se encontraron imágenes en data/raw/captura_*.jpg o .jpeg")
        return

    for img_path in images:
        stem = img_path.stem
        json_path = LABELS_DIR / f"{stem}.json"
        if not json_path.exists():
            print(f"Aviso: falta {json_path}, se omite {img_path.name}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        posiciones = {item["posicion"]: item for item in data["posiciones"]}
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"No se pudo leer {img_path}")
            continue

        print(f"Selecciona 4 esquinas (TL, TR, BR, BL) para {img_path.name}...")
        corners = select_corners(img)
        rect = rectify_grid(img, corners)
        cv2.imwrite(str(RECT_DIR / f"{stem}_rect.png"), rect)

        for idx in range(ROWS * COLS):
            pos_num = idx + 1
            item = posiciones[pos_num]
            clase = item["clase"]

            crop = crop_slot(rect, idx)
            class_dir = CROPS_DIR / clase
            class_dir.mkdir(parents=True, exist_ok=True)

            crop_path = class_dir / f"{stem}_p{pos_num:02d}_{clase}.png"
            cv2.imwrite(str(crop_path), crop)

            registros.append({
                "captura": stem,
                "posicion": pos_num,
                "fila": item["fila"],
                "columna": item["columna"],
                "clase": clase,
                "crop_path": str(crop_path).replace("\\", "/")
            })

    df = pd.DataFrame(registros)
    df.to_csv(MANIFEST_PATH, index=False, encoding="utf-8")
    print(f"Listo: {len(df)} recortes guardados en {MANIFEST_PATH}")


if __name__ == "__main__":
    main()