"""Local-only preview server. No authentication; MUST NOT be internet-exposed.

Stage 3.1 endpoints additionally reject non-local Host/Origin values.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from .contracts import SpecError, SpecRequest, describe, preview
from .generation import JOB_MANAGER, JobError
from .stage31_jobs import STAGE31_MANAGER, Stage31Error

MAX_BODY_BYTES = 400_000
WEB_ROOT = Path(__file__).resolve().parents[2] / "apps" / "web"
SITE = WEB_ROOT / "index.html"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    def _stage31_origin_ok(self) -> bool:
        # Prevent cross-origin model jobs and DNS rebinding on an unauthenticated
        # localhost-only development server. No permissive CORS responses.
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def _json(self, status: int, payload: dict):
        content = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "mode": "local_preview"})
        elif self.path in ASSETS:
            filename, mime = ASSETS[self.path]
            page = (WEB_ROOT / filename).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(page)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
        elif self.path.startswith("/v1/stage31-jobs/"):
            if not self._stage31_origin_ok():
                self._json(403, {"error": "local_origin_required"})
                return
            bits = self.path.split("/")
            try:
                if len(bits) == 4 and bits[3]:
                    self._json(200, STAGE31_MANAGER.status(bits[3]))
                elif len(bits) == 6 and bits[4] == "artifacts":
                    self._json(200, STAGE31_MANAGER.artifact(bits[3], bits[5]))
                elif len(bits) == 5 and bits[4] == "candidates":
                    self._json(200, STAGE31_MANAGER.candidates(bits[3]))
                else:
                    self._json(404, {"error": "not_found"})
            except Stage31Error as error:
                self._json(404, {"error": "stage31_artifact_not_ready", "detail": str(error)})
        elif self.path.startswith("/v1/generation-jobs/"):
            bits = self.path.split("/")
            try:
                if len(bits) == 4 and bits[3]:
                    self._json(200, JOB_MANAGER.status(bits[3]))
                elif len(bits) == 5 and bits[4] == "candidates":
                    self._json(200, JOB_MANAGER.candidates(bits[3]))
                else:
                    self._json(404, {"error": "not_found"})
            except JobError as error:
                self._json(404, {"error": "job_not_found_or_not_ready", "detail": str(error)})
        else:
            self._json(404, {"error": "not_found"})

    def do_POST(self):
        stage31_route = (self.path == "/v1/stage31-jobs" or
                         (self.path.startswith("/v1/stage31-jobs/") and
                          self.path.rsplit("/", 1)[-1] in ("approve", "cancel", "dimensions", "resume")))
        if self.path not in ("/v1/specs/inspect", "/v1/compilations/preview",
                              "/v1/generation-jobs") and not stage31_route:
            self._json(404, {"error": "not_found"})
            return
        if stage31_route and not self._stage31_origin_ok():
            self._json(403, {"error": "local_origin_required"})
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            self._json(415, {"error": "content_type_must_be_json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "invalid_content_length"})
            return
        if not 0 < length <= MAX_BODY_BYTES:
            self._json(413, {"error": "invalid_payload_size"})
            return
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise SpecError("expected a JSON object")
            if self.path == "/v1/generation-jobs":
                self._json(202, JOB_MANAGER.submit(body))
                return
            if self.path == "/v1/stage31-jobs":
                self._json(202, STAGE31_MANAGER.submit(body))
                return
            if stage31_route:
                bits = self.path.split("/")
                if len(bits) != 5:
                    raise Stage31Error("Invalid Stage 3.1 action endpoint")
                if bits[4] == "approve":
                    self._json(202, STAGE31_MANAGER.approve(bits[3], body))
                elif bits[4] == "cancel":
                    self._json(200, STAGE31_MANAGER.cancel(bits[3]))
                elif bits[4] == "dimensions":
                    self._json(200, STAGE31_MANAGER.edit_dimensions(bits[3], body))
                elif bits[4] == "resume":
                    self._json(202, STAGE31_MANAGER.resume(bits[3], body))
                else:
                    raise Stage31Error("Unknown Stage 3.1 action")
                return
            request = SpecRequest(source=body.get("source", ""),
                                  kind=body.get("kind", "skill"),
                                  method=body.get("method", "auto"))
            output = describe(request) if self.path.endswith("/inspect") else preview(request)
        except (ValueError, TypeError) as error:
            self._json(400, {"error": "invalid_request", "detail": str(error)})
            return
        self._json(200, output)


def serve(port=8000):
    if not 0 < port < 65536:
        raise ValueError("port must be between 1 and 65535")
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Skill-to-LoRA preview: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    serve()
