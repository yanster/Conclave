from types import SimpleNamespace
from decimal import Decimal
import unittest
from unittest.mock import Mock

from swarm_reason.solver import Options, Solver, decision_method
from swarm_reason.backends import ReviewScores
from swarm_reason.benchmark import final_value
from swarm_reason.writing import WritingBrief, body_word_count


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.solver = object.__new__(Solver)
        self.solver.model_id = self.solver.path = "fixture"
        self.solver.tokenizer = Mock()
        self.solver.tokenizer.apply_chat_template.return_value = "User __SWARM_PROBLEM_CONTENT__ Assistant"
        self.solver.encode = list
        self.solver.append = Mock(return_value=SimpleNamespace(length=5))
        self.solver.swarm = Mock(return_value=([], [0]))
        self.solver.compare = Mock(side_effect=lambda brief, suffix, a, b, steps: 4 if a.id == 1 else -2)

    def test_archive_keeps_previous_winner_and_uses_distinct_parents(self):
        self.solver.answer = Mock(side_effect=[(str(i), 50, 5, False) for i in range(8)])
        result = self.solver.solve("Find the optimum", Options(agents=1, keep=1))
        self.assertEqual(result.winner, 1)
        self.assertEqual(result.candidates[4].parents, [1])
        self.assertEqual(len(set(result.candidates[6].parents)), 2)
        self.assertEqual(result.candidates[7].parents, [])
        self.assertEqual(result.latent_agent_steps, 64)
        self.assertEqual(len(result.comparisons), 28)
        self.assertEqual(result.latent_review_steps, 28 * 16)
        self.assertTrue(all(call.kwargs["enable_thinking"] is False
                            for call in self.solver.tokenizer.apply_chat_template.call_args_list))

    def test_duplicate_empty_and_truncated_candidates(self):
        self.solver.answer = Mock(side_effect=[("done", 3, 1, False), ("done", 3, 1, False),
                                               ("", 3, 0, False), ("partial", 3, 2, True)])
        result = self.solver.solve("Decide", Options(mode="best-of", rounds=1))
        self.assertEqual(result.answer, "done")
        self.assertEqual(result.decoded_answer_tokens, 4)
        self.solver.swarm.assert_not_called()
        self.solver.compare.assert_called_once()

    def test_activity_reconstructs_intermediate_and_final_writer_output(self):
        events = []

        def write(*args, on_preview, **kwargs):
            on_preview("A caf�", False)
            on_preview("A café", False)
            on_preview("A café opens.", True)
            return "A café opens.", 10, 5, False

        self.solver.answer = Mock(side_effect=write)
        brief = WritingBrief("A café", 5, "Readers", "Plain")
        result = self.solver.solve(brief, Options(rounds=1, swarms=2), on_activity=events.append)
        plans = [e for e in events if e["kind"] == "plan"]
        self.assertEqual([e["name"] for e in plans], ["derive", "challenge"])
        self.assertEqual([agent["id"] for agent in plans[1]["agents"]], [2, 3, 4, 5])
        previews = [e for e in events if e["kind"] == "text" and e["group"] == 0]
        text, snapshots = "", []
        for event in previews:
            text = ("" if event["replace"] else text) + event["text"]
            snapshots.append(text)
        self.assertEqual(snapshots, ["A caf�", "A café", result.answer])
        self.assertEqual([e["status"] for e in events if e["kind"] == "candidate"], ["ready", "duplicate"])
        self.assertEqual(events[-1]["id"], result.winner)

    def test_direct_control_only_writes_once(self):
        self.solver.answer = Mock(return_value=("42", 5, 1, True))
        result = self.solver.solve("What is the result?", Options(mode="direct"))
        self.assertEqual(result.answer, "42")
        self.assertTrue(result.candidates[0].hit_limit)
        self.assertEqual(result.latent_agent_steps, 0)
        self.solver.answer.assert_called_once()

    def test_review_reads_span_gpu_batches_and_preserve_pair_margins(self):
        events = []
        scores = ReviewScores(lambda *args: events.append(args))
        scores.begin(3)
        scores.finish([4.0, 2.0, -3.0])
        scores.begin(3)
        scores.finish([3.0, 0.0, 0.0])
        self.assertEqual(events, [(0, 3, None), (0, 3, [1.0]),
                                  (3, 3, None), (3, 3, [-3.0, 0.0])])
        self.assertEqual(scores.margins, [1.0, -3.0, 0.0])

    def test_review_journal_tracks_real_matchups_and_reuses_scores(self):
        def compare(brief, suffix, first, second, steps, *, on_reads):
            scores = ReviewScores(on_reads)
            for score in (first.id, second.id):
                scores.begin(1)
                scores.finish([score])
            return scores.margins[0]

        self.solver.compare = Mock(side_effect=compare)
        self.solver.answer = Mock(side_effect=[(str(i), 10, 1, False) for i in range(4)])
        events = []
        result = self.solver.solve("Decide", Options(mode="best-of", rounds=2, swarms=2,
                                   review_top_k=1, review_steps=0), on_activity=events.append)
        for r, ids in [(1, [[0, 1]]), (2, [[1, 2], [1, 3], [2, 3]])]:
            journal = [e for e in events if e["round"] == r and e["kind"].startswith("review")]
            self.assertEqual(journal[0]["matchups"], ids)
            self.assertEqual(journal[-1]["kind"], "review_complete")
            self.assertEqual(journal[-1]["selected"], max(max(pair) for pair in ids))
            reads = [e for e in journal if e.get("stage") == "read"]
            self.assertEqual([e["start"] for e in reads], list(range(2 * len(ids))))
            self.assertEqual([m for e in reads for m in e["margins"]],
                             [(a - b) / 2 for a, b in ids])
        self.assertEqual(self.solver.compare.call_count, 4)
        self.assertEqual(result.decoded_answer_tokens, 4)

    def test_partial_draft_can_inform_revision_when_a_complete_answer_exists(self):
        self.solver.answer = Mock(side_effect=[
            ("complete", 10, 3, False), ("partial", 10, 4, True),
            ("revision", 12, 3, False), ("alternative", 12, 3, False),
        ])
        result = self.solver.solve("Decide", Options(swarms=2))
        self.assertEqual(result.candidates[2].parents, [1])
        self.assertFalse(result.candidates[result.winner].hit_limit)

    def test_checkable_contradiction_overrides_reviewer_preference(self):
        self.solver.answer = Mock(side_effect=[("Cost: 3 + 4 = 9", 5, 5, False),
                                               ("Cost: 3 + 4 = 7", 5, 5, False)])
        self.solver.compare = Mock(return_value=20)
        result = self.solver.solve("Add the costs", Options(mode="best-of", swarms=2, rounds=1))
        self.assertEqual(result.winner, 1)
        self.assertTrue(result.candidates[0].arithmetic_errors)

    def test_unsupported_decision_table_falls_back_to_latent_search(self):
        self.solver.answer = Mock(side_effect=[("null", 5, 1, False), ("decision", 5, 2, False)])
        result = self.solver.solve("A pilot costs 12. Is it worthwhile?", Options(swarms=1, rounds=1))
        self.assertEqual(result.answer, "decision")
        self.assertEqual(result.transcription_tokens, 1)
        self.assertIsNone(result.decision_evidence)
        self.solver.swarm.assert_called_once()

    def test_memo_uses_writing_roles_and_review_and_feeds_word_count_back(self):
        assignment = WritingBrief("A transit information pilot and its costs", 10, "City council", "Direct",
                                  "memo", "The council will choose the route.")
        long = "# Title\n\n" + "long " * 30
        fitting = "# Approve a pilot\n\n" + "word " * 10
        self.solver.answer = Mock(side_effect=[(body, 10, 12, False) for body in
                                               (long, fitting, fitting + "again", long + "again")])
        self.solver.compare = Mock(return_value=10)
        result = self.solver.solve(assignment, Options(rounds=2, swarms=2))
        self.assertEqual(result.winner, 1)
        self.assertEqual(result.candidates[1].body_words, 10)
        self.assertIn("Prior body length: 10 words", "".join(self.solver.append.call_args_list[1].args[1]))
        self.assertEqual(result.configuration["writing_brief"]["audience"], "City council")
        self.assertIsNone(result.decision_evidence)
        self.assertEqual(result.transcription_tokens, 0)
        self.assertIn(assignment.context, self.solver.answer.call_args.kwargs["instruction"])
        self.assertIn("brief", self.solver.compare.call_args.kwargs["instruction"])

    def test_essay_keeps_its_distinct_voice_in_direct_mode(self):
        assignment = WritingBrief("A day on the bus", 200, "Students", "Literary")
        self.solver.answer = Mock(return_value=("# Title\n\nAt dawn.", 30, 10, False))
        result = self.solver.solve(assignment, Options(mode="direct"))
        self.assertEqual(result.winner, 0)
        self.assertEqual(result.candidates[0].body_words, 2)
        self.assertIn("Literary", self.solver.answer.call_args.kwargs["instruction"])
        self.solver.compare.assert_not_called()

    def test_custom_format_can_have_an_untitled_opening_paragraph(self):
        brief = WritingBrief("Introduce an object", 50, "Visitors", "Conversational", "exhibit label")
        self.assertIn("Format: exhibit label", brief.writer_instruction)
        self.assertEqual(body_word_count("Take a look.\n\nWho used this?"), 6)

    def test_invalid_budgets(self):
        with self.assertRaises(ValueError):
            Options(agents=2, keep=3)
        with self.assertRaises(ValueError):
            Options(steps=0)
        self.solver.context = 30
        with self.assertRaisesRegex(ValueError, "Need 31"):
            self.solver.check_length(31)

    def test_numeric_grading_uses_the_final_line_only(self):
        self.assertEqual(final_value("Cost falls.\n**Final value: 8.6**"), Decimal("8.6"))
        self.assertEqual(final_value("### Final value: 4"), Decimal("4"))
        self.assertIsNone(final_value("Final value: 8.6\nOn second thought..."))

    def test_method_reference_is_conditional_and_contains_no_instance_values(self):
        hint = decision_method("A pilot costs 153 and reveals a signal before we invest.")
        self.assertIn("V1 minus V0", hint)
        self.assertNotIn("153", hint)
        self.assertEqual(decision_method("Find the smallest Hamiltonian cycle."), "")

    def test_soft_length_penalty_allows_strong_mild_miss_to_beat_weak_draft(self):
        assignment = WritingBrief("Memo", 100, "CEO", "Direct", "memo")
        weak_on_target = "# Weak\n\n" + "word " * 100
        strong_mild_miss = "# Strong\n\n" + "better " * 112  # +12% (mild miss)
        self.solver.answer = Mock(side_effect=[(weak_on_target, 10, 10, False), (strong_mild_miss, 10, 10, False)])
        # Reviewer strongly prefers candidate 1 over candidate 0 (margin = -4.0).
        self.solver.compare = Mock(return_value=-4.0)
        result = self.solver.solve(assignment, Options(mode="best-of", swarms=2, rounds=1))
        self.assertEqual(result.winner, 1)

    def test_writing_mode_penalizes_arithmetic_errors_and_avoids_duplicating_long_context(self):
        long_ctx = "Source detail. " * 60  # > 500 chars
        assignment = WritingBrief("Bank memo", 20, "CEO", "Direct", "memo", long_ctx)
        self.assertNotIn(long_ctx.strip(), assignment.writer_instruction)
        bad_math = "# Memo\n\nCost: 10 + 15 = 40\n" + "word " * 14
        good_math = "# Memo\n\nCost: 10 + 15 = 25\n" + "word " * 14
        self.solver.answer = Mock(side_effect=[(bad_math, 10, 10, False), (good_math, 10, 10, False)])
        self.solver.compare = Mock(return_value=10.0)
        result = self.solver.solve(assignment, Options(mode="best-of", swarms=2, rounds=1))
        self.assertEqual(result.winner, 1)

    def test_per_swarm_temperatures_and_zero_review_steps(self):
        from swarm_reason.solver import swarm_temperature

        opts = Options()
        self.assertEqual(swarm_temperature("derive", opts), 0.35)
        self.assertEqual(swarm_temperature("synthesize", opts), 0.50)
        self.assertEqual(swarm_temperature("challenge", opts), 0.65)
        self.assertEqual(swarm_temperature("explore", opts), 0.75)
        self.assertEqual(swarm_temperature("explore", Options(temperature=0.0)), 0.0)
        self.solver.answer = Mock(side_effect=[("draft A", 10, 5, False), ("draft B", 10, 5, False)])
        res = self.solver.solve("Decide", Options(mode="best-of", swarms=2, rounds=1, review_steps=0))
        self.assertEqual(res.latent_review_steps, 0)
        self.assertEqual(self.solver.compare.call_args.args[-1], 0)

    def test_no_latent_control_uses_parents_objectives_and_zero_agent_steps(self):
        brief = WritingBrief("Bank AI memo", 10, "CEO", "Direct", "memo")
        self.solver.answer = Mock(side_effect=[(f"# Title {i}\n\n" + "word " * 10, 10, 12, False) for i in range(6)])
        self.solver.compare = Mock(return_value=1.0)
        res = self.solver.solve(
            brief,
            Options(mode="no-latent", rounds=2, swarms=3, agents=0, keep=0, steps=0, review_steps=0),
        )
        self.assertEqual(res.latent_agent_steps, 0)
        self.assertEqual(res.latent_review_steps, 0)
        self.solver.swarm.assert_not_called()
        # Round 2 candidates receive parents and strategy labels despite 0 latent agents.
        self.assertEqual(res.candidates[3].strategy, "derive")
        self.assertEqual(len(res.candidates[3].parents), 1)
        self.assertEqual(res.candidates[5].strategy, "synthesize")
        self.assertEqual(len(set(res.candidates[5].parents)), 2)
        # Writer receives the swarm objective directly.
        self.assertIn("Bring the strongest compatible ideas together", self.solver.answer.call_args.kwargs["instruction"])

    def test_asymmetric_length_tier_lets_strong_concise_draft_beat_padded_draft(self):
        brief = WritingBrief("Memo", 1200, "CEO", "Direct", "memo")
        # 50%-140% stays in tier 0 with smooth penalty; <50% or >140% demotes to tier 1.
        self.assertEqual(brief.length_tier_and_score_penalty(1200), (0, 0.0))
        tier_concise, pen_concise = brief.length_tier_and_score_penalty(780)  # 65%
        self.assertEqual(tier_concise, 0)
        self.assertAlmostEqual(pen_concise, 0.25, places=6)
        tier_skeletal, _ = brief.length_tier_and_score_penalty(540)  # 45%
        self.assertEqual(tier_skeletal, 1)
        tier_bloated, _ = brief.length_tier_and_score_penalty(1750)  # 146%
        self.assertEqual(tier_bloated, 1)

        # A decisively stronger concise (65%) draft beats a weak on-target (95%) draft.
        concise = "# Sharp\n\n" + "word " * 65
        padded = "# Padded\n\n" + "word " * 95
        small_brief = WritingBrief("Memo", 100, "CEO", "Direct", "memo")
        self.solver.answer = Mock(side_effect=[(concise, 10, 10, False), (padded, 10, 10, False)])
        self.solver.compare = Mock(return_value=4.0)  # Strongly prefers candidate 0 (concise)
        res = self.solver.solve(small_brief, Options(mode="best-of", swarms=2, rounds=1))
        self.assertEqual(res.winner, 0)

    def test_asymmetric_anti_padding_feedback_grounding_and_derive_temp_bump(self):
        from swarm_reason.writing import MANUSCRIPT, REVIEW

        self.assertIn("placeholders", MANUSCRIPT)
        self.assertIn("Do not invent", MANUSCRIPT)
        self.assertIn("concise substance", REVIEW)
        self.assertIn("penalize invented", REVIEW)

        brief = WritingBrief("Memo", 1000, "CEO", "Direct", "memo")
        # Healthy 60%-115% range emits no expansion/tightening directive.
        self.assertEqual(brief.parent_feedback(700), "Prior body length: 700 words. Target: 1000.")
        self.assertEqual(brief.revision_directive([700]), "")
        # Severely short (<60%) emits anti-padding expansion guidance.
        self.assertIn("never pad", brief.parent_feedback(500))
        self.assertIn("Do not copy it verbatim", brief.revision_directive([500]))
        # Over-length (>115%) emits tightening guidance.
        self.assertIn("Tighten prose", brief.parent_feedback(1250))
        self.assertIn("Trim repetition", brief.revision_directive([1250]))

        # Round 2 derive revising a parent receives the revision note and bumps temperature to 0.55.
        short_r1 = "# Short\n\n" + "word " * 40  # 40% of 100
        brief100 = WritingBrief("Memo", 100, "CEO", "Direct", "memo")
        self.solver.answer = Mock(side_effect=[(short_r1, 10, 10, False), (short_r1 + " extra", 10, 12, False)])
        self.solver.compare = Mock(return_value=1.0)
        self.solver.solve(brief100, Options(mode="latent", rounds=2, swarms=1, agents=1, keep=1, steps=1))
        r2_call = self.solver.answer.call_args_list[1]
        self.assertIn("Revision note:", r2_call.kwargs["instruction"])
        self.assertEqual(r2_call.args[2].temperature, 0.55)

    def test_writing_brief_and_solver_inject_current_date_and_time(self):
        from datetime import datetime, timezone
        from swarm_reason.writing import MANUSCRIPT, REVIEW, current_date_context

        fixed_now = datetime(2026, 12, 6, 18, 30, tzinfo=timezone.utc)
        stamp = current_date_context(fixed_now)
        self.assertEqual(stamp, "Current date: December 6, 2026")
        self.assertNotIn("18:30", stamp)
        self.assertNotIn("UTC", stamp)

        brief = WritingBrief("Recursive self-improvement", 800, "Readers", "Clear", "blog post")
        self.assertIn(stamp, brief.render(now=fixed_now))
        self.assertIn("stay within 720–880 words", brief.render(now=fixed_now))
        self.assertIn(stamp, brief.render_public(now=fixed_now))
        self.assertIn(stamp, brief.writer_instruction_for(now=fixed_now))
        self.assertIn("do not describe past years as the present", MANUSCRIPT)
        self.assertIn("do not print the date or time as an opening dateline", MANUSCRIPT)
        self.assertNotIn("[E1], [E2]", MANUSCRIPT)
        self.assertIn("anachronistic dates", REVIEW)

        # Long-context writer_instruction_for also preserves the current date header.
        long_brief = WritingBrief("Topic", 800, "Readers", "Clear", "blog post", context="a" * 600)
        self.assertIn(stamp, long_brief.writer_instruction_for(now=fixed_now))

        # Solver.solve passes the current date into the shared KV brief and writer instruction.
        encoded = []
        self.solver.encode = lambda text: (encoded.append(text), list(text))[1]
        self.solver.answer = Mock(return_value=("Draft body text.", 10, 4, False))
        self.solver.solve(brief, Options(mode="direct"))
        self.assertTrue(any("Current date:" in t for t in encoded))
        self.assertIn("Current date:", self.solver.answer.call_args.kwargs["instruction"])

    def test_placeholder_guidance_scopes_to_internal_formats_and_protects_sourced_figures(self):
        from swarm_reason.writing import MANUSCRIPT, REVIEW

        blog = WritingBrief("Recursive self-improvement", 1200, "General readers", "Clear", "blog post")
        memo = WritingBrief("Fund AI team", 750, "CEO", "Direct", "strategic memo")

        self.assertIn("always use exact numbers", MANUSCRIPT)
        self.assertIn("never insert bracketed placeholders like [$X]", blog.writer_instruction)
        self.assertIn("never insert bracketed placeholders like [$X] or wrap real figures in brackets like [$1.0M]", memo.writer_instruction)
        self.assertIn("plain qualitative framing or prose notes", memo.writer_instruction)
        self.assertIn("bracketed placeholders", REVIEW)

    def test_split_relay_steps_and_spark_default_resolution(self):
        from swarm_reason.solver import split_relay_steps

        self.assertEqual(split_relay_steps(24, 3), [8, 8, 8])
        self.assertEqual(split_relay_steps(8, 3), [3, 3, 2])
        self.assertEqual(split_relay_steps(2, 3), [1, 1])
        self.assertEqual(split_relay_steps(1, 3), [1])

        # Torch/CUDA backend auto-resolves Spark defaults (think framing, latent-only KV, early stop, dedup).
        spark_solver = object.__new__(Solver)
        spark_solver.backend_name = "CUDA"
        cfg = spark_solver._resolve_latent_settings(Options(steps=24, latent_topology="hybrid-relay"))
        self.assertEqual(cfg["framing"], "think")
        self.assertEqual(cfg["topology"], "hybrid-relay")
        self.assertTrue(cfg["latent_only"])
        self.assertTrue(cfg["early_stop"])
        self.assertEqual(cfg["dedup_cosine"], 0.985)

        # Explicit overrides work cleanly, including disabling dedup with 0.0.
        cfg_override = spark_solver._resolve_latent_settings(
            Options(steps=24, latent_framing="user", latent_only_kv=False, latent_early_stop=False, latent_dedup_cosine=0.0)
        )
        self.assertEqual(cfg_override["framing"], "user")
        self.assertFalse(cfg_override["latent_only"])
        self.assertFalse(cfg_override["early_stop"])
        self.assertIsNone(cfg_override["dedup_cosine"])

        # MLX / legacy keeps conservative defaults unless opted in.
        mlx_solver = object.__new__(Solver)
        mlx_solver.backend_name = "MLX"
        mlx_cfg = mlx_solver._resolve_latent_settings(Options(steps=8))
        self.assertEqual(mlx_cfg["framing"], "user")
        self.assertFalse(mlx_cfg["latent_only"])
        self.assertFalse(mlx_cfg["early_stop"])
        self.assertIsNone(mlx_cfg["dedup_cosine"])

        with self.assertRaises(ValueError):
            Options(latent_framing="invalid")
        with self.assertRaises(ValueError):
            Options(latent_topology="mesh")
        with self.assertRaises(ValueError):
            Options(latent_entropy_threshold=1.5)

    def test_hybrid_relay_routes_derive_and_challenge_to_sequential_relay_with_spark_settings(self):
        import numpy as np

        relay_calls = []
        parallel_calls = []
        released = []

        class _FakeSparkBackend:
            backend_name = "CUDA"
            model_id = "fake-mistral4"
            checkpoint_path = "."
            context_length = 32768

            def encode(self, text):
                return [ord(c) % 97 + 3 for c in text] or [3]

            def chat_template_parts(self):
                return "<s>[INST]", "[/INST]"

            def check_length(self, length):
                pass

            def seed(self, value):
                pass

            def reset_peak_memory(self):
                pass

            def peak_memory_bytes(self):
                return 1234

            def clear_cache(self):
                pass

            def release_block(self, block):
                released.append(getattr(block, "tag", "unknown"))

            def append(self, blocks, ids):
                return SimpleNamespace(length=len(ids), tag="brief" if not blocks else "parent")

            def reason_batch(self, prefixes, focus_ids_list, steps, **kwargs):
                parallel_calls.append((len(prefixes), steps, kwargs))
                return [
                    SimpleNamespace(
                        block=SimpleNamespace(length=5, tag=f"par_{i}"),
                        mean=np.eye(max(4, len(prefixes)), dtype=np.float32)[i % max(4, len(prefixes))],
                        steps_used=max(1, steps - 2),
                    )
                    for i in range(len(prefixes))
                ]

            def reason_relay_batch(self, prefixes, stage_focus_ids_list, stage_steps, **kwargs):
                relay_calls.append((prefixes, stage_focus_ids_list, list(stage_steps), kwargs))
                return [
                    SimpleNamespace(
                        block=SimpleNamespace(length=sum(stage_steps), tag=f"rel_{i}"),
                        mean=np.ones(4, dtype=np.float32),
                        steps_used=sum(stage_steps) - 3,
                    )
                    for i in range(len(prefixes))
                ]

            def decode_batch(self, blocks_list, ids_list, max_tokens, temperatures, **kwargs):
                self._call_n = getattr(self, "_call_n", 0) + 1
                return [
                    (f"# Draft R{self._call_n} G{i}\n\n" + f"alpha{self._call_n}{i} " * 12, 50, 20, False)
                    for i in range(len(blocks_list))
                ]

            def compare_pairs_batch(self, brief, pairs, steps, instruction, suffix, **kwargs):
                return [1.0 for _ in pairs]

        backend = _FakeSparkBackend()
        solver = Solver(backend_instance=backend)
        brief = WritingBrief("Fund AI team", 12, "CEO", "Direct", "strategic memo")
        events = []
        res = solver.solve(
            brief,
            Options(
                rounds=2,
                swarms=4,
                agents=4,
                keep=2,
                steps=12,
                review_steps=0,
                latent_topology="hybrid-relay",
            ),
            on_activity=events.append,
        )
        # Round 1 & Round 2 each route derive+challenge (2 swarms) into ONE batched relay call (3 stages: [4, 4, 4])
        # and synthesize+explore (2 swarms × 4 agents = 8) into ONE batched parallel call.
        self.assertEqual(len(relay_calls), 2)
        self.assertEqual(len(parallel_calls), 2)
        for prefixes, stage_focuses, st_steps, kwargs in relay_calls:
            self.assertEqual(len(prefixes), 2)
            self.assertEqual(st_steps, [4, 4, 4])
            self.assertEqual(kwargs["latent_framing"], "think")
            self.assertTrue(kwargs["latent_only"])
            self.assertTrue(kwargs["early_stop"])
            self.assertEqual(kwargs["dedup_cosine"], 0.985)
        # Round 2 challenge relay switches to audit/counter/repair stages.
        r2_plans = [e for e in events if e["kind"] == "plan" and e["round"] == 2]
        self.assertEqual(r2_plans[0].get("topology"), "relay")
        self.assertEqual(r2_plans[1].get("topology"), "relay")
        self.assertEqual([a["stage"] for a in r2_plans[1]["agents"]], ["audit", "counter", "repair"])
        self.assertNotIn("topology", r2_plans[2])
        self.assertNotIn("topology", r2_plans[3])
        # Exact early-stopped steps_used are accumulated: per round = 8*(12-2) + 2*(12-3) = 98 -> 196 across 2 rounds.
        self.assertEqual(res.latent_agent_steps, 196)
        self.assertEqual(res.configuration["latent_config"]["framing"], "think")
        self.assertEqual(res.configuration["latent_config"]["topology"], "hybrid-relay")

    def test_mismatched_latent_causal_control_isolates_agents_on_decoy_brief_while_writer_uses_real_brief(self):
        import numpy as np

        seen_agent_prefixes = []
        seen_writer_blocks = []
        released = []

        class _AuditBackend:
            backend_name = "CUDA"
            model_id = "fake-mistral4"
            checkpoint_path = "."
            context_length = 32768

            def encode(self, text):
                return list(text)

            def chat_template_parts(self):
                return "<s>[INST]", "[/INST]"

            def check_length(self, length):
                pass

            def seed(self, value):
                pass

            def reset_peak_memory(self):
                pass

            def peak_memory_bytes(self):
                return 0

            def clear_cache(self):
                pass

            def release_block(self, block):
                released.append(block.tag)

            def append(self, blocks, ids):
                text = "".join(ids)
                if "mandolin" in text:
                    tag = "decoy_brief"
                elif not blocks:
                    tag = "real_brief"
                else:
                    tag = "real_parent"
                return SimpleNamespace(length=len(ids), tag=tag)

            def reason_batch(self, prefixes, focus_ids_list, steps, **kwargs):
                seen_agent_prefixes.append([[b.tag for b in p] for p in prefixes])
                return [
                    SimpleNamespace(
                        block=SimpleNamespace(length=steps, tag=f"decoy_par_{i}"),
                        mean=np.eye(max(4, len(prefixes)), dtype=np.float32)[i % max(4, len(prefixes))],
                        steps_used=steps,
                    )
                    for i in range(len(prefixes))
                ]

            def reason_relay_batch(self, prefixes, stage_focus_ids_list, stage_steps, **kwargs):
                seen_agent_prefixes.append([[b.tag for b in p] for p in prefixes])
                return [
                    SimpleNamespace(
                        block=SimpleNamespace(length=sum(stage_steps), tag=f"decoy_rel_{i}"),
                        mean=np.ones(4, dtype=np.float32),
                        steps_used=sum(stage_steps),
                    )
                    for i in range(len(prefixes))
                ]

            def decode_batch(self, blocks_list, ids_list, max_tokens, temperatures, **kwargs):
                seen_writer_blocks.append([[b.tag for b in blks] for blks in blocks_list])
                self._round = getattr(self, "_round", 0) + 1
                return [
                    (f"Draft R{self._round} G{i} answer body.", 40, 10, False)
                    for i in range(len(blocks_list))
                ]

            def compare_pairs_batch(self, brief, pairs, steps, instruction, suffix, **kwargs):
                return [1.0 for _ in pairs]

        solver = Solver(backend_instance=_AuditBackend())
        res = solver.solve(
            "Should we build or buy a botanical conservatory pump?",
            Options(
                mode="mismatched-latent",
                rounds=2,
                swarms=4,
                agents=2,
                keep=1,
                steps=6,
                review_steps=0,
                latent_topology="hybrid-relay",
            ),
        )
        self.assertGreaterEqual(len(res.candidates), 4)
        # Every latent agent (both parallel and relay, in both rounds) ONLY ever saw ["decoy_brief"] — never real_brief or real_parent!
        for batch_prefs in seen_agent_prefixes:
            for pref in batch_prefs:
                self.assertEqual(pref, ["decoy_brief"])
        # Meanwhile, every writer STILL started with real_brief (never decoy_brief!) followed by decoy latent blocks.
        for round_blocks in seen_writer_blocks:
            for blks in round_blocks:
                self.assertEqual(blks[0], "real_brief")
                self.assertNotIn("decoy_brief", blks)
                self.assertTrue(any(tag.startswith("decoy_") for tag in blks[1:]))
        # Decoy brief block was released cleanly at end of solve().
        self.assertIn("decoy_brief", released)


if __name__ == "__main__":
    unittest.main()
