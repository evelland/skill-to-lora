"""Dependency-free smoke tests for the Vercel/static Phase B workbench."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
import json
import threading
import unittest

from skill2lora.platform.api import Handler

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "apps" / "web"


class WorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_web_assets_are_served_without_exposing_directory(self):
        for route, type_start, token in [
            ("/", "text/html", b"Preview compilation plan"),
            ("/styles.css", "text/css", b".topbar"),
            ("/app.js", "text/javascript", b"download-reviewed"),
        ]:
            with self.subTest(route=route), urlopen(self.url + route) as r:
                self.assertTrue(r.headers.get_content_type() in
                                ("text/html", "text/css", "text/javascript"))
                self.assertTrue(r.headers.get("Content-Type", "").startswith(type_start))
                self.assertIn(token, r.read())
        with self.assertRaises(HTTPError) as exc:
            urlopen(self.url + "/../../README.md")
        self.assertEqual(exc.exception.code, 404)

    def test_expected_navigation_and_privacy_copy(self):
        content = (WEB / "index.html").read_text(encoding="utf-8")
        for tab in ("define", "review", "pipeline"):
            self.assertIn(f'data-tab="{tab}"', content)
            self.assertIn(f'id="page-{tab}"', content)
        self.assertNotIn("page-overview", content)
        self.assertNotIn("THE NEXT WAY TO BUILD AGENTS", content)
        self.assertIn("skill.md", content)
        self.assertIn("pipeline/", content)

    def test_monochrome_palette_and_minimal_tabs(self):
        css = (WEB / "styles.css").read_text()
        html = (WEB / "index.html").read_text()
        self.assertIn("--bg: #080808", css)
        self.assertIn("--white: #f6f6f6", css)
        self.assertNotIn("#7b9", css)
        self.assertEqual(html.count('class="nav-link'), 3)
        self.assertIn('id="source-editor"', html)
        self.assertIn('id="download-reviewed"', html)

    def test_vercel_manifest_is_static_only(self):
        data = json.loads((WEB / "vercel.json").read_text())
        self.assertIn("headers", data)
        self.assertNotIn("functions", data)
        self.assertNotIn("rewrites", data)
        self.assertNotIn("builds", data)

    def test_user_content_never_inserted_as_html_in_client(self):
        js = (WEB / "app.js").read_text()
        self.assertNotIn("innerHTML", js)
        self.assertIn("textContent", js)
        self.assertIn("human_review", js)
        self.assertIn("approve-candidate", js)
        self.assertIn("quality_screen", js)


if __name__ == "__main__":
    unittest.main()
