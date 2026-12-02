"""Offline tests of the new platform; the original pipeline tests are unchanged."""
from __future__ import annotations

from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
import io
import json
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from skill2lora.platform.api import Handler
from skill2lora.platform.cli import main
from skill2lora.platform.contracts import SpecError, SpecRequest, describe, preview


class ContractTests(unittest.TestCase):
    def test_skill_preview_does_not_claim_compilation(self):
        spec = SpecRequest("---\nname: triage\n---\n# Triage\nRoute urgent tickets")
        info = describe(spec)
        self.assertEqual(info["name"], "triage")
        self.assertEqual(info["status"], "inspected_only")
        self.assertFalse(info["verified"])
        self.assertEqual(len(info["source_sha256"]), 64)
        plan = preview(spec)
        self.assertEqual(plan["status"], "preview_only")
        self.assertTrue(all(s["state"] != "completed" for s in plan["steps"]))
        self.assertIn("training_labels", plan["approval_gates"])

    def test_harness(self):
        spec = SpecRequest("Route urgent bugs to support", kind="harness")
        self.assertEqual(describe(spec)["source_kind"], "harness")

    def test_reject_invalid_input(self):
        for source in ("", " ", "x" * 80001):
            with self.subTest(source_size=len(source)), self.assertRaises(SpecError):
                SpecRequest(source)
        with self.assertRaises(SpecError):
            SpecRequest("valid", kind="invalid")
        with self.assertRaises(SpecError):
            SpecRequest("valid", method="magic")

    def test_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "SKILL.md"
            path.write_text("# Reviewer\nReview changed lines")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["preview", str(path)]), 0)
            self.assertEqual(json.loads(buf.getvalue())["name"], "Reviewer")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["inspect", "--harness", "Route tickets"]), 0)
            self.assertEqual(json.loads(buf.getvalue())["source_kind"], "harness")


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def test_health_and_frontend(self):
        with urlopen(self.url + "/health") as r:
            self.assertEqual(json.load(r)["mode"], "local_preview")
        with urlopen(self.url + "/") as r:
            self.assertIn(b"Preview compilation plan", r.read())

    def test_api_plan_and_rejected_requests(self):
        payload = json.dumps({"kind": "skill", "source": "# Triage\nDo not invent evidence"}).encode()
        request = Request(self.url + "/v1/compilations/preview", data=payload,
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request) as r:
            self.assertEqual(json.load(r)["status"], "preview_only")
        bad = Request(self.url + "/v1/specs/inspect", data=b"{}",
                      headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(HTTPError) as exc:
            urlopen(bad)
        self.assertEqual(exc.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
