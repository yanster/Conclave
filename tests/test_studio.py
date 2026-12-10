from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from swarm_reason.solver import Candidate, Options, Result
from swarm_reason.studio import Studio, StudioHandler, editorial_note, read_brief, read_run_options
from swarm_reason.writing import WritingBrief


class StudioTests(unittest.TestCase):
    def test_repeated_brief_starts_fresh_and_keeps_previous_manuscript(self):
        brief = WritingBrief("The last bus shelter", 50, "Readers", "Direct")
        options = read_run_options({"preset": "quick", "reviewer": "local"}, brief)
        with tempfile.TemporaryDirectory() as tmp:
            studio = Studio(model="dummy", backend="mlx", runs_dir=tmp)
            studio.process = Mock()
            studio._cmd_writer = Mock()
            with patch("swarm_reason.studio.uuid4", side_effect=[UUID(int=1), UUID(int=2)]):
                first = studio.start(brief, options)
                studio.result = studio._save_run(first, {"answer": "First manuscript", "editorial_note": "First review"})
                studio.result_id = first
                studio._history = studio._load_history()
                studio.run["status"] = "complete"
                studio._record_locked({"kind": "complete"})
                second = studio.start(brief, options)
            sent = [call.args[0] for call in studio._cmd_writer.send.call_args_list]
            self.assertNotEqual(first, second)
            self.assertNotEqual(sent[0][3]["seed"], sent[1][3]["seed"])
            self.assertNotIn("seed", options)
            state = studio.state(first, 2)
            self.assertEqual(state["run"]["id"], second)
            self.assertIsNone(state["result_id"])
            self.assertIsNone(studio.result)
            self.assertEqual([e["kind"] for e in state["activity"]["events"]], ["start"])
            self.assertEqual([item["id"] for item in state["history"]], [first])
            self.assertEqual(studio.manuscript(first)["editorial_note"], "First review")

    def test_activity_cursor_reconnect_and_run_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            studio = Studio(model="dummy", backend="mlx", runs_dir=tmp)
            studio.run = {"id": "active", "status": "stopped"}
            studio._activity = [{"kind": "start", "at": 0}, {"kind": "stopped", "at": 1.25}]
            self.assertNotIn("activity", studio.state())
            delta = studio.state("active", 1)["activity"]
            self.assertEqual(delta, {"start": 1, "events": [studio._activity[1]], "elapsed": 1.25})
            self.assertEqual(studio.state("active", 2)["activity"]["events"], [])
            self.assertEqual(studio.state("other", 2)["activity"]["events"], studio._activity)

    def test_read_brief_and_run_options_validation(self):
        brief = read_brief({
            "format": "Strategic memo",
            "topic": "Fund AI team",
            "target_words": 750,
            "audience": "CEO",
            "style": "Direct",
            "context": "Public info",
            "confidential_context": "Private cost $42",
        })
        self.assertEqual(brief.confidential_context, "Private cost $42")
        opts = read_run_options({"preset": "quick", "mode": "latent", "research": True}, brief)
        self.assertEqual(opts["rounds"], 1)
        self.assertEqual(opts["swarms"], 2)
        self.assertTrue(opts["research"])

        spark_opts = read_run_options({"preset": "spark", "mode": "mismatched-latent"}, brief)
        self.assertEqual(spark_opts["steps"], 24)
        self.assertEqual(spark_opts["latent_framing"], "think")
        self.assertEqual(spark_opts["latent_topology"], "hybrid-relay")
        self.assertTrue(spark_opts["latent_only_kv"])
        self.assertTrue(spark_opts["latent_early_stop"])
        self.assertEqual(spark_opts["mode"], "mismatched-latent")

        with self.assertRaises(ValueError):
            read_brief({"format": "Essay", "topic": "x", "target_words": 0, "audience": "a", "style": "s"})
        with self.assertRaises(ValueError):
            read_run_options({"preset": "unknown"}, brief)
        with self.assertRaises(ValueError):
            read_run_options({"preset": "quick", "latent_topology": "bad"}, brief)

    def test_editorial_note_includes_all_parents_and_runner_up(self):
        brief = WritingBrief("Topic", 50, "Readers", "Direct")
        c0 = Candidate(0, "First draft text.", 1, "derive", [], [], 10, 5, False, [], 3)
        c1 = Candidate(1, "Second draft text.", 1, "explore", [], [], 10, 5, False, [], 3)
        c2 = Candidate(2, "Runner up alternative.", 1, "challenge", [], [], 10, 5, False, [], 3)
        c3 = Candidate(3, "Synthesized winner.", 2, "synthesize", [0, 1], [], 10, 5, False, [], 3)
        res = Result(
            answer=c3.text,
            winner=3,
            candidates=[c0, c1, c2, c3],
            comparisons=[
                {"first": 3, "second": 2, "margin": 1.0},
                {"first": 2, "second": 0, "margin": 2.0},
                {"first": 2, "second": 1, "margin": 2.0},
            ],
            seconds=1.0,
            peak_memory_bytes=0,
            latent_agent_steps=0,
            latent_review_steps=0,
            decoded_answer_tokens=0,
            transcription_tokens=0,
            decision_evidence=None,
            decision_transcription=None,
            configuration={},
        )
        solver = Mock()
        solver.chat_template_parts.return_value = ("PRE ", " SUF")
        solver.answer.return_value = ("Good synthesis. Verify assumption X.", 10, 8, False)
        note = editorial_note(solver, brief, res, Options())
        self.assertIn("Good synthesis", note)
        prompt_sent = solver.answer.call_args.kwargs["instruction"]
        self.assertIn("First draft text.", prompt_sent)
        self.assertIn("Second draft text.", prompt_sent)
        self.assertIn("Runner up alternative.", prompt_sent)

    def test_http_security_persistence_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            studio = Studio(model="dummy", backend="mlx", runs_dir=runs_dir, preload=False)
            fake_id = "a1b2c3d4e5f60718"
            studio._save_run(fake_id, {
                "answer": "# Title\n\nSaved body text.",
                "winner": 0,
                "candidates": [{"id": 0, "text": "# Title\n\nSaved body text.", "body_words": 3}],
                "comparisons": [],
                "seconds": 2.5,
                "configuration": {"writing_brief": {"format": "Essay", "topic": "Saved topic", "target_words": 50}},
            })
            # Reload a fresh Studio instance from disk to confirm persistence.
            studio2 = Studio(model="dummy", backend="mlx", runs_dir=runs_dir, preload=False)
            self.assertEqual(studio2.result_id, fake_id)
            self.assertEqual(len(studio2.state()["history"]), 1)
            self.assertIsNone(studio2.manuscript("../etc/passwd"))

            server = ThreadingHTTPServer(("127.0.0.1", 0), StudioHandler)
            server.studio = studio2
            port = server.server_port
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                conn = HTTPConnection("127.0.0.1", port, timeout=5)
                # Valid local GET /api/state
                conn.request("GET", "/api/state", headers={"Host": f"127.0.0.1:{port}"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read())
                self.assertEqual(body["result_id"], fake_id)

                # Reject spoofed Host (DNS rebinding guard)
                conn.request("GET", "/api/state", headers={"Host": "evil.example.com"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 403)
                resp.read()

                # Reject cross-origin POST
                conn.request(
                    "POST",
                    "/api/stop",
                    body=b"{}",
                    headers={
                        "Host": f"127.0.0.1:{port}",
                        "Origin": "http://evil.example.com",
                        "Content-Type": "application/json",
                        "Content-Length": "2",
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 403)
                resp.read()

                # Fetch persisted result by ID
                conn.request("GET", f"/api/result/{fake_id}", headers={"Host": f"127.0.0.1:{port}"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIn("Saved body text.", json.loads(resp.read())["answer"])
                conn.close()
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
