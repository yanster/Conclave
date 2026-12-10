import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from swarm_reason.external_review import (
    DEFAULT_GEMINI_REVIEW_MODEL,
    DEFAULT_LOCAL_JUDGE_MODEL,
    LocalJudgeManager,
    compare_pairs_gemini,
    compare_pairs_local_judge,
    parse_pairwise_verdict,
)
from swarm_reason.solver import Options, Solver
from swarm_reason.studio import read_run_options
from swarm_reason.writing import WritingBrief


def _fake_response(payload):
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}


class ExternalReviewTests(unittest.TestCase):
    def test_parse_pairwise_verdict_handles_winners_ties_clamping_and_fences(self):
        score, reason = parse_pairwise_verdict('```json\n{"winner": "A", "strength": 3.5, "reason": "Sharper."}\n```')
        self.assertEqual(score, 3.5)
        self.assertEqual(reason, "Sharper.")
        score_b, _ = parse_pairwise_verdict('{"winner": "B", "strength": 9.0, "reason": "Better."}')
        self.assertEqual(score_b, -4.0)
        score_tie, _ = parse_pairwise_verdict('{"winner": "TIE", "strength": 2.0, "reason": "Even."}')
        self.assertEqual(score_tie, 0.0)
        score_tiny, _ = parse_pairwise_verdict('{"winner": "A", "strength": 0.0, "reason": "Slight."}')
        self.assertEqual(score_tiny, 0.25)

    def test_compare_pairs_gemini_cancels_position_bias_and_streams_reads(self):
        seen_headers = []
        seen_bodies = []

        def fake_transport(req, timeout):
            seen_headers.append(dict(req.header_items()))
            body = json.loads(req.data.decode("utf-8"))
            text = body["contents"][0]["parts"][0]["text"]
            seen_bodies.append(text)
            # Candidate containing "STRONG" always wins by 3.0 regardless of slot A/B.
            a_part, b_part = text.split("Candidate B:\n", 1)
            if "STRONG" in a_part:
                return _fake_response({"winner": "A", "strength": 3.0, "reason": "Stronger draft."})
            if "STRONG" in b_part:
                return _fake_response({"winner": "B", "strength": 3.0, "reason": "Stronger draft."})
            # Pure positional bias when neither is stronger (A always wins by 2.0) -> cancels to 0.0.
            return _fake_response({"winner": "A", "strength": 2.0, "reason": "Position bias."})

        read_events = []
        margins = compare_pairs_gemini(
            "Brief: write clearly.",
            [("STRONG draft", "weak draft"), ("equal one", "equal two")],
            "\n\nEvaluate both.",
            api_key="test-key",
            model=DEFAULT_GEMINI_REVIEW_MODEL,
            on_reads=lambda start, count, completed: read_events.append((start, count, completed)),
            transport=fake_transport,
        )
        self.assertEqual(margins, [3.0, 0.0])
        self.assertEqual(len(seen_bodies), 4)
        self.assertTrue(all(h.get("X-goog-api-key") == "test-key" for h in seen_headers))
        self.assertEqual(read_events[0][:2], (0, 4))
        self.assertEqual(read_events[-1][2], [3.0, 0.0])

    def test_solver_routes_gemini_reviewer_without_confidential_context_and_keeps_local_option(self):
        solver = object.__new__(Solver)
        solver.model_id = solver.path = "fixture"
        solver.tokenizer = Mock()
        solver.tokenizer.apply_chat_template.return_value = "User __SWARM_PROBLEM_CONTENT__ Assistant"
        solver.encode = list
        solver.append = Mock(return_value=SimpleNamespace(length=5))
        solver.swarm = Mock(return_value=([], [0]))
        solver.compare = Mock(return_value=-1.0)
        solver.answer = Mock(side_effect=[
            ("# Draft 1\n\n" + "word " * 20, 10, 10, False),
            ("# Draft 2\n\n" + "word " * 20, 10, 10, False),
        ])

        brief = WritingBrief(
            "Memo",
            20,
            "CEO",
            "Direct",
            "memo",
            context="Public context.",
            confidential_context="SECRET_BANK_COST_99M",
        )
        captured_brief = []

        def fake_gemini(brief_text, pairs, instruction, **kwargs):
            captured_brief.append(brief_text)
            return [-3.0 for _ in pairs]

        with patch("swarm_reason.solver.compare_pairs_gemini", side_effect=fake_gemini) as mock_gem:
            res = solver.solve(brief, Options(mode="best-of", swarms=2, rounds=1, reviewer="gemini"))

        self.assertEqual(res.winner, 1)
        self.assertEqual(res.latent_review_steps, 0)
        self.assertEqual(res.configuration["reviewer"], "gemini")
        self.assertEqual(res.configuration["review_model"], DEFAULT_GEMINI_REVIEW_MODEL)
        mock_gem.assert_called_once()
        solver.compare.assert_not_called()
        self.assertIn("Public context.", captured_brief[0])
        self.assertNotIn("SECRET_BANK_COST_99M", captured_brief[0])

    def test_studio_read_run_options_validates_reviewer_and_key(self):
        brief = WritingBrief("Memo", 200, "CEO", "Direct", "memo")
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "", "CONCLAVE_GEMINI_API_KEY": "", "CONCLAVE_LOCAL_JUDGE_URL": ""},
            clear=False,
        ):
            opts_default = read_run_options({}, brief)
            self.assertEqual(opts_default["reviewer"], "local")
            with self.assertRaisesRegex(ValueError, "CONCLAVE_LOCAL_JUDGE_URL"):
                read_run_options({"reviewer": "judge"}, brief)
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                read_run_options({"reviewer": "gemini"}, brief)
        with patch.dict(
            os.environ,
            {"CONCLAVE_LOCAL_JUDGE_URL": "http://127.0.0.1:8768", "CONCLAVE_GEMINI_API_KEY": "fake-key"},
            clear=False,
        ):
            opts_default = read_run_options({}, brief)
            self.assertEqual(opts_default["reviewer"], "judge")
            self.assertEqual(opts_default["review_model"], DEFAULT_LOCAL_JUDGE_MODEL)
            opts_gem = read_run_options({"reviewer": "gemini"}, brief)
            self.assertEqual(opts_gem["reviewer"], "gemini")
            self.assertEqual(opts_gem["review_model"], DEFAULT_GEMINI_REVIEW_MODEL)

    def test_local_cot_judge_strips_think_blocks_preserves_confidential_context_and_routes_in_solver(self):
        score, reason = parse_pairwise_verdict(
            '<think>Draft A is sharper.</think>\n{"winner": "A", "strength": 2.5, "reason": "Clearer."}'
        )
        self.assertEqual((score, reason), (2.5, "Clearer."))

        def fake_transport(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            text = body["messages"][0]["content"]
            a_part, b_part = text.split("Candidate B:\n", 1)
            winner = "A" if "BETTER" in a_part else "B" if "BETTER" in b_part else "TIE"
            return {"choices": [{"message": {"content": json.dumps({"winner": winner, "strength": 2.0, "reason": "ok"})}}]}

        margins = compare_pairs_local_judge(
            "Brief",
            [("BETTER draft", "worse draft")],
            "\n\nEvaluate.",
            base_url="http://127.0.0.1:8768",
            model="qwen3.6-35b-a3b",
            transport=fake_transport,
        )
        self.assertEqual(margins, [2.0])

        solver = object.__new__(Solver)
        solver.model_id = solver.path = "fixture"
        solver.tokenizer = Mock()
        solver.tokenizer.apply_chat_template.return_value = "User __SWARM_PROBLEM_CONTENT__ Assistant"
        solver.encode = list
        solver.append = Mock(return_value=SimpleNamespace(length=5))
        solver.swarm = Mock(return_value=([], [0]))
        solver.compare = Mock(return_value=1.0)
        solver.answer = Mock(side_effect=[
            ("# Draft 1\n\n" + "word " * 20, 10, 10, False),
            ("# Draft 2\n\n" + "word " * 20, 10, 10, False),
        ])
        brief = WritingBrief("Memo", 20, "CEO", "Direct", "memo", confidential_context="INTERNAL_COST_42M")
        seen_brief = []

        def fake_local_judge(brief_text, pairs, instruction, **kwargs):
            seen_brief.append(brief_text)
            return [-2.5 for _ in pairs]

        with patch("swarm_reason.solver.compare_pairs_local_judge", side_effect=fake_local_judge):
            res = solver.solve(brief, Options(mode="best-of", swarms=2, rounds=1, reviewer="judge"))
        self.assertEqual(res.winner, 1)
        self.assertEqual(res.configuration["reviewer"], "judge")
        self.assertEqual(res.configuration["review_model"], DEFAULT_LOCAL_JUDGE_MODEL)
        # Local CoT judge is on-box so it receives confidential notes safely.
        self.assertIn("INTERNAL_COST_42M", seen_brief[0])
        solver.compare.assert_not_called()

    def test_lazy_local_judge_manager_only_starts_when_requested_and_stops_cleanly(self):
        brief = WritingBrief("Memo", 200, "CEO", "Direct", "memo")
        with patch.dict(
            os.environ,
            {
                "CONCLAVE_LOCAL_JUDGE_URL": "",
                "CONCLAVE_LOCAL_JUDGE_MODEL_PATH": "/tmp/gemma-4-31b.gguf",
                "CONCLAVE_LOCAL_JUDGE_BIN": "/usr/local/bin/llama-server",
            },
            clear=False,
        ):
            opts_default = read_run_options({}, brief)
            self.assertEqual(opts_default["reviewer"], "judge")
            self.assertEqual(opts_default["review_model"], DEFAULT_LOCAL_JUDGE_MODEL)

            mgr = LocalJudgeManager.from_env()
            self.assertIsNone(mgr._proc)  # Not loaded at startup!

            fake_proc = Mock()
            fake_proc.poll.return_value = None
            with patch("swarm_reason.external_review.subprocess.Popen", return_value=fake_proc) as popen_mock:
                with patch.object(mgr, "_health_ok", side_effect=[False, True, True]):
                    progress = []
                    url = mgr.ensure_running(on_progress=progress.append)
            self.assertEqual(url, "http://127.0.0.1:8768")
            self.assertTrue(any("gemma-4-31b-qat" in p for p in progress))
            popen_mock.assert_called_once()
            cmd = popen_mock.call_args.args[0]
            self.assertIn("/tmp/gemma-4-31b.gguf", cmd)
            self.assertIn("--parallel", cmd)
            ctx_idx = cmd.index("--ctx-size")
            self.assertEqual(cmd[ctx_idx + 1], "24576")  # 12288 per slot × 2 parallel slots

            mgr.stop()
            fake_proc.terminate.assert_called_once()
            self.assertIsNone(mgr._proc)

    def test_local_judge_recovers_symmetrically_from_exceed_context_size_http_400(self):
        import io
        import urllib.error

        seen_prompts = []

        def fake_transport(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            prompt = body["messages"][0]["content"]
            seen_prompts.append(prompt)
            # Simulate llama-server rejecting prompts over 18,000 chars with exact HTTP 400 JSON payload.
            if len(prompt) > 18000:
                err_json = json.dumps({
                    "error": {
                        "code": 400,
                        "message": "request (6411 tokens) exceeds the available context size (6144 tokens), try increasing it",
                        "type": "exceed_context_size_error",
                        "n_prompt_tokens": 6411,
                        "n_ctx": 6144,
                    }
                }).encode("utf-8")
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", {}, io.BytesIO(err_json)
                )
            a_part, b_part = prompt.split("Candidate B:\n", 1)
            winner = "A" if "BETTER_ANCHOR" in a_part else "B" if "BETTER_ANCHOR" in b_part else "TIE"
            return {"choices": [{"message": {"content": json.dumps({"winner": winner, "strength": 3.0, "reason": "ok", "loser_keeper": ""})}}]}

        long_a = "BETTER_ANCHOR opening thesis. " + ("alpha detail sentence. " * 450) + " Closing takeaway."
        long_b = "WEAK_ANCHOR opening thesis. " + ("beta detail sentence. " * 450) + " Closing takeaway."
        margins = compare_pairs_local_judge(
            "Brief: write a clear technical essay. " + ("context note. " * 100),
            [(long_a, long_b)],
            "\n\nEvaluate both drafts.",
            base_url="http://127.0.0.1:8768",
            model="gemma-4-31b-qat",
            transport=fake_transport,
        )
        self.assertEqual(margins, [3.0])
        # Both (A,B) and (B,A) failed once with 400 and succeeded on symmetric retry (4 total calls).
        self.assertEqual(len(seen_prompts), 4)
        retried = [p for p in seen_prompts if len(p) <= 18000]
        self.assertEqual(len(retried), 2)
        for p in retried:
            self.assertIn("middle excerpt omitted to fit judge context", p)
            self.assertIn("Closing takeaway.", p)


if __name__ == "__main__":
    unittest.main()
