"""Tiny in-process HTTP deepfake-detector used by the tests (stdlib only)."""
import base64
import json
import threading
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = "secret123"


def fake_prob_for(audio: bytes) -> float:
    return (len(audio) % 100) / 100.0


class _Handler(BaseHTTPRequestHandler):
    flaky_counter = 0

    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        ctype = self.headers.get("Content-Type", "")
        if self.headers.get("Authorization") != "Bearer " + TOKEN:
            return self._send(401, {"error": "unauthorized"})
        extra = None
        if ctype.startswith("multipart"):
            msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
            parts = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                     for p in msg.iter_parts()}
            audio = parts["file"]
            extra = (parts.get("model") or b"").decode() or None
        elif ctype.startswith("application/json"):
            payload = json.loads(body)
            audio = base64.b64decode(payload["audio"])
            extra = payload.get("model")
        else:
            audio = body
        fake = fake_prob_for(audio)
        path = self.path.split("?")[0]
        if path == "/flaky":
            type(self).flaky_counter += 1
            if type(self).flaky_counter % 3 != 0:
                return self._send(503, {"error": "busy"})
        if path == "/hive":
            return self._send(200, {"status": [{"response": {"output": [{"classes": [
                {"class": "not_ai_generated", "score": 1 - fake},
                {"class": "ai_generated", "score": fake}]}]}}]})
        if path == "/percent_real":
            return self._send(200, {"real_pct": (1 - fake) * 100})
        if path == "/label":
            return self._send(200, {"verdict": "Spoof" if fake >= 0.5 else "bonafide"})
        return self._send(200, {"result": {"fake_probability": fake, "extra": extra, "bytes": len(audio)}})


class MockDetectorServer:
    def __enter__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
