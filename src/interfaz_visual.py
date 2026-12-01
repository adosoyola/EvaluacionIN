import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pandas as pd

from consulta_chat import responder_consulta

CSV_PATH = Path("outputs/predicciones.csv")
JSON_PATH = Path("outputs/resumen_bandeja.json")
IMG_PATH = Path("outputs/bandeja_predicha.png")

HTML_PAGE = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <title>Panel Visual - Bandeja Inteligente</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Segoe UI', Arial, sans-serif;
      background: #0f172a;
      color: #f1f5f9;
      padding: 20px;
    }
    h1 { margin: 0 0 16px 0; font-size: 22px; color: #38bdf8; }
    .layout {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 20px;
      max-width: 1300px;
      margin: 0 auto;
    }
    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 10px;
      padding: 16px;
    }
    .card h2 {
      margin: 0 0 12px 0;
      font-size: 16px;
      color: #cbd5e1;
      border-bottom: 1px solid #334155;
      padding-bottom: 8px;
    }
    .preview-img {
      width: 100%;
      border-radius: 8px;
      border: 1px solid #475569;
      display: block;
    }
    .stats {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
      margin-top: 12px;
    }
    .stat-box {
      background: #0f172a;
      padding: 10px;
      border-radius: 8px;
      text-align: center;
      border: 1px solid #334155;
    }
    .stat-num { font-size: 22px; font-weight: bold; color: #34d399; }
    .stat-label { font-size: 12px; color: #94a3b8; }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    .badge {
      background: #0f172a;
      border: 1px solid #475569;
      padding: 6px 10px;
      border-radius: 999px;
      font-size: 12px;
    }
    .chat-box {
      height: 360px;
      overflow-y: auto;
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .msg {
      padding: 9px 12px;
      border-radius: 8px;
      max-width: 88%;
      font-size: 14px;
      line-height: 1.4;
    }
    .msg.user {
      background: #2563eb;
      align-self: flex-end;
    }
    .msg.bot {
      background: #334155;
      align-self: flex-start;
    }
    .quick-btns {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 10px 0;
    }
    .quick-btns button {
      background: #334155;
      color: #e2e8f0;
      border: 1px solid #475569;
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12px;
      cursor: pointer;
    }
    .quick-btns button:hover { background: #475569; }
    .input-row {
      display: flex;
      gap: 8px;
      margin-top: 8px;
    }
    input[type="text"] {
      flex: 1;
      padding: 10px;
      border-radius: 6px;
      border: 1px solid #475569;
      background: #0f172a;
      color: #f8fafc;
      font-size: 14px;
    }
    button.send {
      background: #2563eb;
      color: white;
      border: none;
      border-radius: 6px;
      padding: 10px 16px;
      font-weight: bold;
      cursor: pointer;
    }
    @media (max-width: 900px) {
      .layout { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div style="max-width:1300px; margin:0 auto;">
    <h1>Inspección Visual de Bandeja (OpenCV + HOG/SVM + Consulta)</h1>
    <div class="layout">
      <div class="card">
        <h2>Resultado Visual de Detección</h2>
        <img class="preview-img" src="/imagen" alt="Bandeja predicha" />
        <div class="stats" id="stats"></div>
        <div class="badges" id="badges"></div>
      </div>

      <div class="card">
        <h2>Chat de Consulta sobre Resultados</h2>
        <div class="chat-box" id="chatBox">
          <div class="msg bot">Hola. Pregúntame sobre el inventario detectado en esta captura (vacíos, faltantes, filas o ubicación de herramientas).</div>
        </div>
        <div class="quick-btns">
          <button onclick="askQuick('resumen')">Resumen general</button>
          <button onclick="askQuick('cuantos vacios hay')">Posiciones vacías</button>
          <button onclick="askQuick('que falta')">¿Qué falta?</button>
          <button onclick="askQuick('donde esta multimetro')">Multímetro</button>
          <button onclick="askQuick('donde esta llave_hexagonal')">Llave hexagonal</button>
          <button onclick="askQuick('fila 1')">Fila 1</button>
        </div>
        <div class="input-row">
          <input type="text" id="questionInput" placeholder="Escribe tu consulta aquí..." onkeydown="if(event.key==='Enter') sendQuestion()" />
          <button class="send" onclick="sendQuestion()">Consultar</button>
        </div>
      </div>
    </div>
  </div>

  <script>
    async function loadSummary() {
      const res = await fetch('/resumen');
      const data = await res.json();
      document.getElementById('stats').innerHTML = `
        <div class="stat-box"><div class="stat-num">${data.total_posiciones}</div><div class="stat-label">Total celdas</div></div>
        <div class="stat-box"><div class="stat-num">${data.total_ocupados}</div><div class="stat-label">Ocupadas</div></div>
        <div class="stat-box"><div class="stat-num" style="color:#fbbf24">${data.total_vacios}</div><div class="stat-label">Vacías</div></div>
      `;
      const badges = document.getElementById('badges');
      badges.innerHTML = Object.entries(data.conteo_por_categoria)
        .map(([k, v]) => `<span class="badge"><strong>${k}:</strong> ${v}</span>`)
        .join('');
    }

    function appendMsg(text, sender) {
      const box = document.getElementById('chatBox');
      const div = document.createElement('div');
      div.className = `msg ${sender}`;
      div.textContent = text;
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    function askQuick(text) {
      document.getElementById('questionInput').value = text;
      sendQuestion();
    }

    async function sendQuestion() {
      const input = document.getElementById('questionInput');
      const pregunta = input.value.trim();
      if (!pregunta) return;
      appendMsg(pregunta, 'user');
      input.value = '';

      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pregunta })
      });
      const data = await res.json();
      appendMsg(data.respuesta, 'bot');
    }

    loadSummary();
  </script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif self.path == "/imagen":
            if IMG_PATH.exists():
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                self.wfile.write(IMG_PATH.read_bytes())
            else:
                self.send_error(404, "Imagen no encontrada")
        elif self.path == "/resumen":
            data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/chat":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            pregunta = body.get("pregunta", "")

            df = pd.read_csv(CSV_PATH)
            resumen = json.loads(JSON_PATH.read_text(encoding="utf-8"))
            respuesta = responder_consulta(pregunta, df, resumen)

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps({"respuesta": respuesta}, ensure_ascii=False).encode("utf-8"))
        else:
            self.send_error(404)


def main():
    if not CSV_PATH.exists() or not JSON_PATH.exists() or not IMG_PATH.exists():
        print("Primero ejecuta src/predecir_bandeja.py para generar los archivos en outputs/.")
        return

    port = 8050
    server = HTTPServer(("127.0.0.1", port), DashboardHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"Interfaz visual activa en {url} (Ctrl + C para detener)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
        server.server_close()


if __name__ == "__main__":
    main()