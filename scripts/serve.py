"""Local comparison page: one prompt, every scripture model.

    python scripts/serve.py        # then open http://127.0.0.1:8000
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from model import complete, load_run

RUNS = {"bible": "runs/bible-drop3", "torah": "runs/torah", "quran": "runs/quran", "gita": "runs/gita"}
MODELS = {name: load_run(run) for name, run in RUNS.items()}
PAGE = (Path(__file__).parent / "index.html").read_bytes()
MAX_PROMPT, TOKENS = 300, 120


class Handler(BaseHTTPRequestHandler):
    def send(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.send(200, "text/html; charset=utf-8", PAGE)

    def do_POST(self):
        if self.path != "/generate":
            return self.send_error(404)
        length = int(self.headers.get("Content-Length") or 0)
        if length > 4096:
            return self.send_error(413)
        try:
            prompt = json.loads(self.rfile.read(length))["prompt"]
            assert isinstance(prompt, str)
        except (ValueError, KeyError, TypeError, AssertionError):
            return self.send_error(400)
        prompt = prompt[:MAX_PROMPT]
        out = {name: complete(m, tok, prompt, TOKENS) for name, (m, tok) in MODELS.items()}
        self.send(200, "application/json", json.dumps(out).encode())


if __name__ == "__main__":
    # Single-threaded on purpose: one request at a time on the GPU. Bound to localhost only (rule 7).
    print("scriptura: http://127.0.0.1:8000")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
