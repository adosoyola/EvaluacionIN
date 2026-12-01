import json
import re
from pathlib import Path
import pandas as pd

CSV_PATH = Path("outputs/predicciones.csv")
JSON_PATH = Path("outputs/resumen_bandeja.json")


def responder_consulta(pregunta, df, resumen):
    q = pregunta.lower().strip()
    conteo = resumen["conteo_por_categoria"]

    # Preguntar por vacíos / libres
    if any(k in q for k in ["vacio", "vacío", "vacios", "vacíos", "libre", "libres", "hueco"]):
        vacios = df[df["clase_predicha"] == "vacio"]
        coords = ", ".join(f"P{r.posicion}(F{r.fila},C{r.columna})" for _, r in vacios.iterrows())
        return f"Hay {len(vacios)} posiciones vacías/libres." + (f" Ubicaciones: {coords}." if coords else "")

    # Preguntar por qué falta o está en cero
    if any(k in q for k in ["falta", "faltan", "cero", "agotado", "sin stock"]):
        faltantes = [c for c, n in conteo.items() if c != "vacio" and n == 0]
        if faltantes:
            return "Categorías con 0 posiciones detectadas: " + ", ".join(faltantes) + "."
        return "Todas las categorías de herramientas/componentes tienen al menos 1 posición detectada."

    # Preguntar por una fila específica (ej. "fila 2")
    m_fila = re.search(r"fila\s*(\d+)", q)
    if m_fila:
        f_num = int(m_fila.group(1))
        sub = df[df["fila"] == f_num]
        if sub.empty:
            return f"No existe la fila {f_num} en esta bandeja."
        detalle = ", ".join(f"C{r.columna}:{r.clase_predicha}" for _, r in sub.iterrows())
        return f"Fila {f_num}: {detalle}."

    # Preguntar por una herramienta o categoría específica
    for clase in conteo.keys():
        if clase.replace("_", " ") in q or clase in q:
            sub = df[df["clase_predicha"] == clase]
            if sub.empty:
                return f"No se detectó '{clase}' en ninguna posición."
            coords = ", ".join(f"P{r.posicion}(F{r.fila},C{r.columna})" for _, r in sub.iterrows())
            return f"Se detectaron {len(sub)} de '{clase}' en: {coords}."

    # Resumen general
    resumen_txt = ", ".join(f"{k}: {v}" for k, v in conteo.items())
    return (
        f"Resumen ({resumen['total_ocupados']}/{resumen['total_posiciones']} ocupados, "
        f"{resumen['total_vacios']} vacíos): {resumen_txt}."
    )


def main():
    if not CSV_PATH.exists() or not JSON_PATH.exists():
        print("Primero ejecuta src/predecir_bandeja.py para generar outputs/predicciones.csv y resumen_bandeja.json")
        return

    df = pd.read_csv(CSV_PATH)
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        resumen = json.load(f)

    print("Chat de consulta de bandeja iniciado (escribe 'salir' para terminar).")
    print("Ejemplos: 'cuantos vacios hay', 'que falta', 'donde esta multimetro', 'fila 2', 'resumen'\n")

    while True:
        pregunta = input("Tú: ").strip()
        if not pregunta:
            continue
        if pregunta.lower() in {"salir", "exit", "quit"}:
            break
        print("Sistema:", responder_consulta(pregunta, df, resumen), "\n")


if __name__ == "__main__":
    main()