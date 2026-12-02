"""Offline tests for real teacher-generation jobs; model calls are mocked."""
from __future__ import annotations

import json
import subprocess
import time
import unittest
from http.server import ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path

from skill2lora.platform import generation
from skill2lora.platform.api import Handler

SOURCE = "# Example skill\nReturn JSON only."
PROMPTS = [{"id": "p1", "prompt": "first question"}, {"id": "p2", "prompt": "second question"}]


def fake_distill(prompts, skill_file, model, output, device, tokens):
    assert Path(skill_file).read_text() == SOURCE
    assert model and device and tokens
    rows = [json.loads(line) for line in Path(prompts).read_text().splitlines()]
    with open(output, "w", encoding="utf8") as handle:
        for row in rows:
            handle.write(json.dumps({**row, "response": '{"answer":"ok"}',
                                     "source": "unverified_skill_guided_teacher"}) + "\n")
    return len(rows)


class ValidationTests(unittest.TestCase):
    def test_rejects_invalid_requests(self):
        valid = {"source": SOURCE, "kind": "skill", "prompts": PROMPTS}
        for patch_data in (
            {"source": ""}, {"kind": "harness"}, {"prompts": []},
            {"prompts": PROMPTS * 33}, {"prompts": [{"id": "p1", "prompt": ""}]},
            {"prompts": [{"id": "p1", "prompt": "a"}, {"id": "p1", "prompt": "b"}]},
            {"device": "invalid"}, {"max_new_tokens": 1}, {"model": ""},
        ):
            with self.subTest(data=patch_data), self.assertRaises((ValueError, TypeError)):
                generation.validate_generation({**valid, **patch_data})

    def test_default_device_avoids_unstable_mps(self):
        req = generation.validate_generation({"source": SOURCE, "prompts": PROMPTS})
        self.assertEqual(req["device"], "cpu")
        self.assertEqual(generation.validate_generation(
            {"source": SOURCE, "prompts": PROMPTS, "device": "mps"})["device"], "mps")

    def test_native_mps_crash_isolated_as_failed_job(self):
        manager = generation.GenerationJobs()
        try:
            with patch("skill2lora.platform.generation.subprocess.run",
                       return_value=subprocess.CompletedProcess(args=["worker"], returncode=-6)):
                job_id = manager.submit({"source": SOURCE, "prompts": PROMPTS,
                                         "device": "mps"})["job_id"]
                for _ in range(100):
                    status = manager.status(job_id)
                    if status["status"] == "failed":
                        break
                    time.sleep(.01)
                self.assertEqual(status["status"], "failed")
                self.assertIn("signal 6", status["error"])
                self.assertIn("CPU", status["error"])
        finally:
            manager.shutdown()

    def test_real_worker_process_receives_bounded_files(self):
        manager = generation.GenerationJobs()
        def run_fake_child(args, **kwargs):
            self.assertEqual(args[1:3], ["-m", "skill2lora.platform.worker"])
            work = json.loads(Path(args[3]).read_text(encoding="utf-8"))
            self.assertEqual(work["device"], "cpu")
            fake_distill(work["prompts"], work["skill_file"], work["model"],
                         work["output"], work["device"], work["max_new_tokens"])
            return subprocess.CompletedProcess(args=args, returncode=0)
        try:
            with patch("skill2lora.platform.generation.subprocess.run", side_effect=run_fake_child):
                job_id = manager.submit({"source": SOURCE, "prompts": PROMPTS})["job_id"]
                for _ in range(100):
                    status = manager.status(job_id)
                    if status["status"] in ("completed", "failed"):
                        break
                    time.sleep(.01)
                self.assertEqual(status["status"], "completed", status["error"])
                self.assertEqual(len(manager.candidates(job_id)["rows"]), 2)
        finally:
            manager.shutdown()

    def test_completed_job_preserves_teacher_provenance(self):
        manager = generation.GenerationJobs(distill_fn=fake_distill)
        try:
            start = manager.submit({"source": SOURCE, "prompts": PROMPTS})
            job_id = start["job_id"]
            for _ in range(100):
                status = manager.status(job_id)
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.01)
            self.assertEqual(status["status"], "completed", status.get("error"))
            records = manager.candidates(job_id)["rows"]
            self.assertEqual(len(records), 2)
            self.assertEqual([r["id"] for r in records], ["p1", "p2"])
            self.assertEqual(records[0]["label_status"], "proposed_unverified")
            self.assertEqual(records[0]["label_model"], generation.DEFAULT_MODEL)
            self.assertNotIn("verifier", records[0])
            self.assertNotIn("source", status)
            with self.assertRaises(generation.JobError):
                manager.candidates("a" * 32)
        finally:
            manager.shutdown()

    def test_teacher_failure_surfaces_failed_state_without_rows(self):
        def broken(*args):
            raise RuntimeError("Model weights unavailable")
        manager = generation.GenerationJobs(distill_fn=broken)
        try:
            job_id = manager.submit({"source": SOURCE, "prompts": PROMPTS})["job_id"]
            for _ in range(100):
                state = manager.status(job_id)
                if state["status"] == "failed":
                    break
                time.sleep(0.01)
            self.assertEqual(state["status"], "failed")
            self.assertIn("unavailable", state["error"])
            with self.assertRaises(generation.JobError):
                manager.candidates(job_id)
        finally:
            manager.shutdown()


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = generation.GenerationJobs(distill_fn=fake_distill)
        cls.patch = patch('skill2lora.platform.api.JOB_MANAGER', cls.jobs)
        cls.patch.start()
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)
        cls.patch.stop()
        cls.jobs.shutdown()

    def request(self, path, method='GET', data=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(self.url+path, data=body, method=method,
                          headers={'Content-Type': 'application/json'})
        with urlopen(request) as r:
            return r.status, json.load(r)

    def test_create_poll_and_fetch(self):
        status, job = self.request('/v1/generation-jobs', 'POST',
                                   {'source': SOURCE, 'prompts': PROMPTS})
        self.assertEqual(status, 202)
        self.assertIn(job['status'], ('queued', 'running', 'completed'))
        for _ in range(100):
            status, state = self.request('/v1/generation-jobs/'+job['job_id'])
            if state['status'] == 'completed':
                break
            time.sleep(.01)
        self.assertEqual(state['status'], 'completed')
        status, records = self.request('/v1/generation-jobs/'+job['job_id']+'/candidates')
        self.assertEqual(status, 200)
        self.assertEqual(len(records['rows']), 2)
        self.assertNotIn('verifier', records['rows'][0])

    def test_endpoint_rejects_malformed_and_unknown_jobs(self):
        with self.assertRaises(HTTPError) as exc:
            self.request('/v1/generation-jobs', 'POST', {'source': SOURCE, 'prompts': []})
        self.assertEqual(exc.exception.code, 400)
        with self.assertRaises(HTTPError) as exc:
            self.request('/v1/generation-jobs/'+'f'*32)
        self.assertEqual(exc.exception.code, 404)
        with self.assertRaises(HTTPError) as exc:
            self.request('/../README.md')
        self.assertEqual(exc.exception.code, 404)


if __name__ == '__main__':
    unittest.main()
