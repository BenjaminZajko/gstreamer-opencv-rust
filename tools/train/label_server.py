"""Stránka na kontrolu a opravu rámčekov (beží len lokálne na http://127.0.0.1:8765).

Fotky idú v poradí od najneistejších (podľa učiteľa). Opravené rámčeky sa ukladajú do
dataset/labels_ok/<meno>.txt (formát YOLO); pôvodné návrhy učiteľa ostávajú v dataset/labels/.

  .venv/bin/python tools/train/label_server.py
"""
import json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

IMG, LAB, OK = "dataset/images", "dataset/labels", "dataset/labels_ok"
os.makedirs(OK, exist_ok=True)
teacher = json.load(open("dataset/teacher.json"))
# poradie: najprv fotky s neistým rámčekom (najnižšia istota), potom ostatné
order = sorted(teacher, key=lambda f: (min(teacher[f]) if teacher[f] else 0.6))
HTML = open(os.path.join(os.path.dirname(__file__), "label.html"), encoding="utf-8").read()


def read_boxes(name):
    p = os.path.join(OK, name[:-4] + ".txt")
    if not os.path.exists(p):
        p = os.path.join(LAB, name[:-4] + ".txt")
    out = []
    if os.path.exists(p):
        for line in open(p):
            v = line.split()
            if len(v) == 5:
                out.append([int(v[0])] + [float(x) for x in v[1:]])
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def name_ok(self, n):
        return n in teacher and "/" not in n

    def do_GET(self):
        p = unquote(self.path)
        if p == "/":
            return self.send(200, HTML, "text/html; charset=utf-8")
        if p == "/api/list":
            done = {f[:-4] + ".jpg" for f in os.listdir(OK)}
            return self.send(200, json.dumps({"order": order, "done": sorted(done & set(order))}))
        if p.startswith("/api/boxes/"):
            n = p[len("/api/boxes/"):]
            if not self.name_ok(n):
                return self.send(404, "{}")
            reviewed = os.path.exists(os.path.join(OK, n[:-4] + ".txt"))
            return self.send(200, json.dumps({"boxes": read_boxes(n), "conf": [] if reviewed else teacher[n], "reviewed": reviewed}))
        if p.startswith("/img/"):
            n = p[len("/img/"):]
            if not self.name_ok(n):
                return self.send(404, "")
            return self.send(200, open(os.path.join(IMG, n), "rb").read(), "image/jpeg")
        self.send(404, "")

    def do_POST(self):
        p = unquote(self.path)
        if p.startswith("/api/boxes/"):
            n = p[len("/api/boxes/"):]
            if not self.name_ok(n):
                return self.send(404, "{}")
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with open(os.path.join(OK, n[:-4] + ".txt"), "w") as f:
                for c, cx, cy, w, h in data["boxes"]:
                    if w > 0.0005 and h > 0.0005:
                        f.write(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            return self.send(200, "{}")
        self.send(404, "")


if __name__ == "__main__":
    print("Otvor v prehliadači: http://127.0.0.1:8765  (Ctrl+C = koniec)")
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
