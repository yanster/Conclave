import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from swarm_reason.external_review import (
    PairComparison,
    compare_pairs_gemini,
    compare_pairs_local_judge,
    parse_pairwise_read,
)
from swarm_reason.review_feedback import (
    build_pairwise_digest,
    format_strategy_review_note,
    parse_local_synthesis,
)
from swarm_reason.solver import Options, Solver
from swarm_reason.studio import read_run_options
from swarm_reason.writing import WritingBrief


def _gemini_payload(verdict):
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(verdict)}]}}]}


def _openai_payload(verdict):
    return {"choices": [{"message": {"content": json.dumps(verdict)}}]}


def _make_mock_solver():
    solver = object.__new__(Solver)
    solver.model_id = solver.path = "fixture"
    solver.backend = None
    solver.tokenizer = Mock()
    solver.tokenizer.apply_chat_template.return_value = "User __SWARM_PROBLEM_CONTENT__ Assistant"
    solver.encode = list
    solver.append = Mock(return_value=SimpleNamespace(length=5))
    solver.swarm = Mock(return_value=([], [0]))
    return solver


class ReviewFeedbackTests(unittest.TestCase):
    def test_parse_pairwise_read_and_details_out_capture_reasons_and_keepers(self):
        read = parse_pairwise_read(
            '<think>Checking both.</think>\n'
            '{"winner": "A", "strength": 2.5, "reason": "Candidate A gives a concrete tradeoff.", '
            '"loser_keeper": "Strong opening anecdote."}'
        )
        self.assertEqual(read.score, 2.5)
        self.assertEqual(read.reason, "Candidate A gives a concrete tradeoff.")
        self.assertEqual(read.loser_keeper, "Strong opening anecdote.")

        # Trivial non-values normalize to empty string; omitted loser_keeper stays backward-compatible.
        self.assertEqual(
            parse_pairwise_read('{"winner": "B", "strength": 1.0, "reason": "Clearer.", "loser_keeper": "None."}').loser_keeper,
            "",
        )
        self.assertEqual(
            parse_pairwise_read('{"winner": "A", "strength": 1.0, "reason": "Direct."}').loser_keeper,
            "",
        )

        # Verify both compare_pairs_gemini and compare_pairs_local_judge populate details_out.
        def fake_gemini_transport(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            self.assertIn("loser_keeper", body["generationConfig"]["responseSchema"]["properties"])
            text = body["contents"][0]["parts"][0]["text"]
            a_part, _ = text.split("Candidate B:\n", 1)
            if "ALPHA" in a_part:
                return _gemini_payload({
                    "winner": "A",
                    "strength": 3.0,
                    "reason": "Candidate A is sharper.",
                    "loser_keeper": "Candidate B names the regulatory risk.",
                })
            return _gemini_payload({
                "winner": "B",
                "strength": 2.0,
                "reason": "Candidate B is sharper.",
                "loser_keeper": "Candidate A names the regulatory risk.",
            })

        gem_details = []
        gem_margins = compare_pairs_gemini(
            "Brief",
            [("ALPHA draft", "BETA draft")],
            "\n\nEvaluate.",
            api_key="test-key",
            transport=fake_gemini_transport,
            details_out=gem_details,
        )
        self.assertEqual(gem_margins, [2.5])
        self.assertEqual(len(gem_details), 1)
        self.assertEqual(gem_details[0].ab_score, 3.0)
        self.assertEqual(gem_details[0].ba_score, -2.0)
        self.assertIn("sharper", gem_details[0].reason_ab)
        self.assertIn("regulatory risk", gem_details[0].keeper_ab)
        self.assertIn("regulatory risk", gem_details[0].keeper_ba)

        def fake_judge_transport(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            self.assertIn("loser_keeper", body["response_format"]["json_schema"]["schema"]["properties"])
            text = body["messages"][0]["content"]
            a_part, _ = text.split("Candidate B:\n", 1)
            winner = "A" if "ALPHA" in a_part else "B"
            return _openai_payload({
                "winner": winner,
                "strength": 2.0,
                "reason": "Better grounded.",
                "loser_keeper": "Vivid metaphor.",
            })

        judge_details = []
        judge_margins = compare_pairs_local_judge(
            "Brief",
            [("ALPHA draft", "BETA draft")],
            "\n\nEvaluate.",
            base_url="http://127.0.0.1:8768",
            transport=fake_judge_transport,
            details_out=judge_details,
        )
        self.assertEqual(judge_margins, [2.0])
        self.assertEqual(judge_details[0].keeper_ab, "Vivid metaphor.")

    def test_build_pairwise_digest_resolves_ab_labels_separates_splits_and_promotes_eliminated_keepers(self):
        cands = [SimpleNamespace(id=i, strategy="derive") for i in range(4)]
        # Draft 0 dominates Drafts 1, 2, 3; Draft 2 (eliminated #3) has a prized keeper;
        # Draft 0 vs Draft 1 has an order-sensitive split on one pair (captured as tradeoff).
        details = {
            ("v0", 0, 1): PairComparison(
                margin=0.0,
                ab_score=1.5,
                ba_score=1.5,
                reason_ab="Candidate A has crisper executive framing.",
                reason_ba="Candidate A has deeper operational detail.",
                keeper_ab="Candidate B names the fallback option.",
                keeper_ba="Candidate B opens with the decision.",
            ),
            ("v0", 0, 2): PairComparison(
                margin=3.0,
                ab_score=3.0,
                ba_score=-3.0,
                reason_ab="Candidate A maintains consistent voice and stays grounded.",
                reason_ba="Candidate B maintains consistent voice and stays grounded.",
                keeper_ab="Concrete pilot rollback trigger.",
                keeper_ba="Concrete pilot rollback trigger.",
            ),
            ("v0", 0, 3): PairComparison(
                margin=2.5,
                ab_score=2.5,
                ba_score=-2.5,
                reason_ab="Candidate A structures the recommendation clearly.",
                reason_ba="Candidate B structures the recommendation clearly.",
                keeper_ab="Sharp contrast with legacy vendor lock-in.",
                keeper_ba="",
            ),
        }
        digest = build_pairwise_digest(cands, details, "v0", cands)
        self.assertEqual(digest.source, "pairwise")
        # A/B slot labels resolved to stable Draft 1..4 numbers without collision.
        self.assertTrue(any("Draft 1" in s for s in digest.by_draft[0].strengths))
        self.assertFalse(any("Candidate A" in s or "Candidate B" in s for s in digest.by_draft[0].strengths))
        # Deduplicated identical forward/reverse reasons.
        self.assertEqual(len(digest.by_draft[0].strengths), 2)
        # Order-sensitive pair (0, 1) recorded as a split tradeoff, not an order-consistent weakness.
        self.assertEqual(len(digest.split_tradeoffs), 1)
        self.assertIn("Draft 1", digest.split_tradeoffs[0][2])
        self.assertIn("Draft 2", digest.split_tradeoffs[0][3])
        # Eliminated drafts (#3 -> id 2, #4 -> id 3) keepers promoted into donor_ideas.
        donor_ids = [cid for cid, _ in digest.donor_ideas]
        self.assertEqual(donor_ids, [2, 3])
        self.assertIn("rollback trigger", digest.donor_ideas[0][1])

        # Explore stays completely clean.
        self.assertEqual(format_strategy_review_note("explore", [], digest), "")
        # Synthesize gets merge map + outside donor ideas from drafts #3 and #4.
        synth_note = format_strategy_review_note("synthesize", [cands[0], cands[1]], digest)
        self.assertIn("What Draft 1 brings:", synth_note)
        self.assertIn("What Draft 2 adds:", synth_note)
        self.assertIn("Optional ideas from other drafts", synth_note)
        self.assertIn("Draft 3: Concrete pilot rollback trigger.", synth_note)

    def test_parent_selection_promotes_high_substance_draft_with_repairable_length_or_math_error(self):
        # 4-draft Round 1: Draft 0 is 145% of target (tier=1) and Draft 1 has 1 arithmetic error,
        # while Draft 2 and Draft 3 are clean/on-target. Draft 0 wins every pairwise matchup decisively.
        brief = WritingBrief("Board memo", 100, "Board", "Direct", "memo")
        d0_long = "# Strong Thesis\n\n" + "insight " * 145  # tier=1 (+45%)
        d1_math = "# Good Plan\n\nTotal: 5 + 5 = 12\n" + "plan " * 95  # err_count=1
        d2_bland = "# Safe Memo\n\n" + "bland " * 100
        d3_weak = "# Weak Memo\n\n" + "weak " * 100
        r2_fixed = "# Tight Strong Thesis\n\n" + "tight " * 100
        r2_other = "# Alt\n\n" + "alt " * 100

        solver = _make_mock_solver()
        # Rank quality: 0 > 1 > 2 > 3 in R1; R2 drafts beat everyone in R2.
        def fake_compare(brief_blk, suffix, a, b, steps, **kwargs):
            order = {0: 4, 1: 3, 2: 2, 3: 1, 4: 6, 5: 5}
            return 4.0 if order.get(a.id, 0) > order.get(b.id, 0) else -4.0

        solver.compare = Mock(side_effect=fake_compare)
        solver.answer = Mock(side_effect=[
            (d0_long, 10, 15, False),
            (d1_math, 10, 15, False),
            (d2_bland, 10, 15, False),
            (d3_weak, 10, 15, False),
            (r2_fixed, 10, 15, False),
            (r2_other, 10, 15, False),
            ("# Synth\n\n" + "synth " * 100, 10, 15, False),
            ("# Fresh\n\n" + "fresh " * 100, 10, 15, False),
        ])

        res = solver.solve(brief, Options(rounds=2, swarms=4, agents=1, keep=1, steps=1, review_steps=0))
        # Draft 0 (high substance despite tier=1 overrun) is promoted as Round 2 derive parent!
        r2_derive = res.candidates[4]
        self.assertEqual(r2_derive.strategy, "derive")
        self.assertEqual(r2_derive.parents, [0])
        # Draft 0 and Draft 1 (high substance despite 1 fixable math error) feed synthesize!
        r2_synth = res.candidates[6]
        self.assertEqual(r2_synth.strategy, "synthesize")
        self.assertEqual(r2_synth.parents, [0, 1])
        # Final winner still requires clean compliance (Draft 4 tightened to 100 words).
        self.assertEqual(res.winner, 4)

        # Verify in a 1-round run that final selection STILL rejects tier=1 Draft 0 in favor of tier=0 Draft 2.
        solver2 = _make_mock_solver()
        solver2.compare = Mock(side_effect=fake_compare)
        solver2.answer = Mock(side_effect=[
            (d0_long, 10, 15, False),
            (d1_math, 10, 15, False),
            (d2_bland, 10, 15, False),
            (d3_weak, 10, 15, False),
        ])
        res_r1 = solver2.solve(brief, Options(rounds=1, swarms=4, agents=1, keep=1, steps=1, review_steps=0))
        self.assertEqual(res_r1.winner, 2)

    def test_solver_routes_strategy_specific_pairwise_feedback_and_keeps_reviewer_brief_unmodified(self):
        brief = WritingBrief(
            "Approve AI pilot",
            20,
            "CEO",
            "Direct",
            "memo",
            context="Public vendor landscape.",
            confidential_context="INTERNAL_BUDGET_9M",
        )
        solver = _make_mock_solver()
        r1_texts = [
            "# D1\n\n" + "alpha " * 20,
            "# D2\n\n" + "beta " * 20,
            "# D3\n\n" + "gamma " * 20,
            "# D4\n\n" + "delta " * 20,
        ]
        r2_texts = [
            "# R2 Derive\n\n" + "rev1 " * 20,
            "# R2 Challenge\n\n" + "rev2 " * 20,
            "# R2 Synth\n\n" + "rev3 " * 20,
            "# R2 Explore\n\n" + "rev4 " * 20,
        ]
        solver.answer = Mock(side_effect=[(t, 10, 20, False) for t in (r1_texts + r2_texts)])

        seen_review_briefs = []

        def fake_gemini(brief_text, pairs, instruction, *, details_out=None, **kwargs):
            seen_review_briefs.append(brief_text)
            margins = []
            for a_text, b_text in pairs:
                rank_map = {"rev1": 8, "rev2": 7, "rev3": 6, "rev4": 5, "alpha": 4, "beta": 3, "gamma": 2, "delta": 1}
                sa = next((v for k, v in rank_map.items() if k in a_text), 0)
                sb = next((v for k, v in rank_map.items() if k in b_text), 0)
                if sa > sb:
                    m, ab, ba = 2.5, 2.5, -2.5
                    rab = "Candidate A states a clear decision and tradeoff."
                    rba = "Candidate B states a clear decision and tradeoff."
                    kab = "Strong rollback gate from losing draft." if "gamma" in b_text else "Concrete vendor benchmark."
                    kba = kab
                else:
                    m, ab, ba = -2.5, -2.5, 2.5
                    rab = "Candidate B states a clear decision and tradeoff."
                    rba = "Candidate A states a clear decision and tradeoff."
                    kab = "Strong rollback gate from losing draft." if "gamma" in a_text else "Concrete vendor benchmark."
                    kba = kab
                margins.append(m)
                if details_out is not None:
                    details_out.append(PairComparison(m, ab, ba, rab, rba, kab, kba))
            return margins

        with patch("swarm_reason.solver.compare_pairs_gemini", side_effect=fake_gemini):
            res = solver.solve(
                brief,
                Options(rounds=2, swarms=4, agents=1, keep=1, steps=1, reviewer="gemini"),
            )

        # Stage 1: Comparison records include captured reasons and keepers.
        self.assertTrue(any("reason_ab" in c and "keeper_ab" in c for c in res.comparisons))
        self.assertEqual(len(res.review_digests), 1)
        self.assertEqual(res.review_digests[0]["source"], "pairwise")

        # Inspect Round 2 writer calls (indices 4..7): derive, challenge, synthesize, explore.
        r2_calls = solver.answer.call_args_list[4:8]
        derive_inst = r2_calls[0].kwargs["instruction"]
        challenge_inst = r2_calls[1].kwargs["instruction"]
        synth_inst = r2_calls[2].kwargs["instruction"]
        explore_inst = r2_calls[3].kwargs["instruction"]

        self.assertIn("Strengths to preserve:", derive_inst)
        self.assertIn("confidential facts take precedence", derive_inst)
        # Round 2 derive revising a parent uses derive_revision temperature (0.55) to avoid verbatim copying.
        self.assertEqual(r2_calls[0].args[2].temperature, 0.55)

        self.assertIn("Alternative angle", challenge_inst)
        self.assertIn("Revision goal: write a substantially reworked draft", challenge_inst)
        self.assertIn("What Draft 1 brings:", synth_inst)
        self.assertIn("What Draft 2 adds:", synth_inst)
        self.assertIn("Optional ideas from other drafts", synth_inst)
        self.assertIn("rollback gate", synth_inst)

        # Explore stays completely unanchored.
        self.assertNotIn("Editorial guidance from prior round review", explore_inst)

        # Anti-Goodharting: Round 2 reviewer brief is identical to Round 1 and never embeds review guidance.
        self.assertEqual(len(seen_review_briefs), 2)
        self.assertEqual(seen_review_briefs[0], seen_review_briefs[1])
        self.assertNotIn("Editorial guidance", seen_review_briefs[1])
        self.assertNotIn("INTERNAL_BUDGET_9M", seen_review_briefs[1])

    def test_local_review_synthesis_promotes_ideas_and_tracks_transcription_tokens(self):
        brief = WritingBrief("Grid costs", 20, "Readers", "Clear", "essay")
        solver = _make_mock_solver()
        solver.compare = Mock(side_effect=lambda b, s, first, second, st, **kw: 2.0 if first.id < second.id else -2.0)

        synth_json = json.dumps({
            "leader_strengths": ["Clear causal chain from auction to bill"],
            "leader_weaknesses": ["Skips how regulators phase tariff changes"],
            "runner_up_value": ["Concrete household bill example"],
            "donor_ideas": [{"draft": 3, "idea": "Contrast summer peak demand against winter heating"}],
        })
        r1 = [f"# R1 {i}\n\n" + f"word{i} " * 20 for i in range(4)]
        r2 = [f"# R2 {i}\n\n" + f"rev{i} " * 20 for i in range(4)]
        solver.answer = Mock(side_effect=[
            *((t, 10, 20, False) for t in r1),
            (synth_json, 10, 35, False),  # round-boundary local synthesis call
            *((t, 10, 20, False) for t in r2),
        ])

        res = solver.solve(
            brief,
            Options(rounds=2, swarms=4, agents=1, keep=1, steps=1, reviewer="local", review_synthesis=True),
        )
        # Synthesis tokens tracked under transcription_tokens, not decoded_answer_tokens.
        self.assertEqual(res.transcription_tokens, 35)
        self.assertEqual(res.decoded_answer_tokens, 8 * 20)
        self.assertEqual(len(res.review_digests), 1)
        self.assertEqual(res.review_digests[0]["source"], "synthesized")

        r2_calls = solver.answer.call_args_list[5:9]
        self.assertIn("Clear causal chain", r2_calls[0].kwargs["instruction"])
        self.assertIn("Skips how regulators phase tariff changes", r2_calls[1].kwargs["instruction"])
        self.assertIn("Concrete household bill example", r2_calls[2].kwargs["instruction"])
        self.assertIn("winter heating", r2_calls[2].kwargs["instruction"])
        self.assertNotIn("Editorial guidance from prior round review", r2_calls[3].kwargs["instruction"])

        # Malformed synthesis JSON degrades safely to empty digest.
        self.assertFalse(parse_local_synthesis("not json", leader_id=0, runner_up_id=1, valid_ids=[0, 1]).has_feedback())

    def test_batched_round_routes_feedback_and_respects_review_feedback_opt_out(self):
        brief = WritingBrief("Memo", 20, "CEO", "Direct", "memo")
        decoded_prompts = []

        class FakeBackend:
            backend_name = "FAKE"
            model_id = "fake-model"
            checkpoint_path = "fake"
            context_length = 4096

            def encode(self, text):
                return [text]

            def chat_template_parts(self):
                return ("PRE ", " SUF")

            def check_length(self, length):
                pass

            def seed(self, value):
                pass

            def reset_peak_memory(self):
                pass

            def peak_memory_bytes(self):
                return 0

            def append(self, blocks, ids):
                return SimpleNamespace(length=5)

            def reason_batch(self, prefixes, focus_ids_list, steps, **kwargs):
                return [SimpleNamespace(block=SimpleNamespace(length=2), mean=[float(i), 1.0]) for i in range(len(prefixes))]

            def decode_batch(self, blocks_list, ids_list, max_tokens, temperatures, **kwargs):
                decoded_prompts.append((ids_list, list(temperatures)))
                round_no = len(decoded_prompts)
                return [(f"# R{round_no} D{i}\n\n" + f"tok{round_no}_{i} " * 20, 10, 20, False) for i in range(len(ids_list))]

            def release_block(self, block):
                pass

            def clear_cache(self):
                pass

        def fake_judge(brief_text, pairs, instruction, *, details_out=None, **kwargs):
            margins = []
            for idx, _pair in enumerate(pairs):
                margins.append(2.0)
                if details_out is not None:
                    details_out.append(
                        PairComparison(
                            2.0,
                            2.0,
                            -2.0,
                            "Candidate A gives sharper evidence.",
                            "Candidate B gives sharper evidence.",
                            "Memorable closing question.",
                            "Memorable closing question.",
                        )
                    )
            return margins

        solver = Solver(backend_instance=FakeBackend())
        with patch("swarm_reason.solver.compare_pairs_local_judge", side_effect=fake_judge):
            res = solver.solve(brief, Options(rounds=2, swarms=4, agents=1, keep=1, steps=1, reviewer="judge"))

        self.assertEqual(len(res.review_digests), 1)
        r2_ids, r2_temps = decoded_prompts[1]
        self.assertIn("Strengths to preserve:", r2_ids[0][0])
        self.assertEqual(r2_temps[0], 0.55)
        self.assertIn("What Draft 1 brings:", r2_ids[2][0])
        self.assertIn("Memorable closing question.", r2_ids[2][0])
        self.assertNotIn("Editorial guidance", r2_ids[3][0])

        # Opting out via review_feedback=False injects no editorial guidance.
        decoded_prompts.clear()
        with patch("swarm_reason.solver.compare_pairs_local_judge", side_effect=fake_judge):
            res_off = solver.solve(
                brief, Options(rounds=2, swarms=4, agents=1, keep=1, steps=1, reviewer="judge", review_feedback=False)
            )
        self.assertEqual(res_off.review_digests, [])
        self.assertTrue(all("Editorial guidance" not in ids[0] for ids in decoded_prompts[1][0]))

    def test_round2_breaks_draft0_anchoring_and_filters_near_parent_clones(self):
        brief = WritingBrief("Memo", 120, "CEO", "Direct", "memo")
        recorded_batches = []
        # Distinct 90-word prose drafts for R1 so near-clone filtering exercises real trigram logic.
        def prose(seed_word, count=90):
            return "# Title " + seed_word + "\n\n" + " ".join(f"{seed_word}{i}" for i in range(count)) + "."

        r1_d0 = prose("alpha", 95)
        r1_d1 = prose("beta", 95)
        r1_d2 = prose("gamma", 95)
        r1_d3 = prose("delta", 95)
        # R2 group 0 is a 96%-identical clone of r1_d0 (only 1 word changed, no new citation) -> filtered!
        r2_clone = r1_d0.replace("alpha94", "alpha94_tweak")
        r2_chall = prose("reworked", 95)
        r2_synth = prose("merged", 95)
        r2_expl = prose("fresh", 95)

        block_counter = [0]

        class InspectBackend:
            backend_name = "FAKE"
            model_id = "fake-model"
            checkpoint_path = "fake"
            context_length = 4096

            def encode(self, text):
                return [text]

            def chat_template_parts(self):
                return ("PRE ", " SUF")

            def check_length(self, length):
                pass

            def seed(self, value):
                pass

            def reset_peak_memory(self):
                pass

            def peak_memory_bytes(self):
                return 0

            def append(self, blocks, ids):
                block_counter[0] += 1
                tag = "brief" if not blocks else ("p0" if "alpha0" in ids[0] else "p1")
                return SimpleNamespace(length=5, tag=tag, seq=block_counter[0])

            def reason_batch(self, prefixes, focus_ids_list, steps, **kwargs):
                return [SimpleNamespace(block=SimpleNamespace(length=2, tag=f"trace{i}"), mean=[float(i), 1.0]) for i in range(len(prefixes))]

            def decode_batch(self, blocks_list, ids_list, max_tokens, temperatures, *, source_token_pools_list=None, **kwargs):
                recorded_batches.append((
                    [[b.tag for b in blks] for blks in blocks_list],
                    [ids[0] for ids in ids_list],
                    [len(p) for p in (source_token_pools_list or [])],
                ))
                if len(recorded_batches) == 1:
                    return [(t, 10, 95, False) for t in (r1_d0, r1_d1, r1_d2, r1_d3)]
                return [(t, 10, 95, False) for t in (r2_clone, r2_chall, r2_synth, r2_expl)]

            def compare_pairs_batch(self, brief_blk, pairs, steps, instruction, suffix, **kwargs):
                out = []
                for a, b in pairs:
                    score = lambda t: 4 if "alpha0" in t else (3 if "beta0" in t else (2 if "gamma0" in t else 1))
                    out.append(2.0 if score(a) >= score(b) else -2.0)
                return out

            def release_block(self, block):
                pass

            def clear_cache(self):
                pass

        solver = Solver(backend_instance=InspectBackend())
        res = solver.solve(brief, Options(rounds=2, swarms=4, agents=2, keep=1, steps=1, reviewer="local"))

        r2_blocks, r2_prompts, r2_pool_lens = recorded_batches[1]
        # derive omits verbatim p0 from writer KV cache and token pools (reads p0 in latent phase + receives outline)
        self.assertNotIn("p0", r2_blocks[0])
        self.assertEqual(r2_pool_lens[0], 0)
        self.assertIn("Revision goal: substantially revise", r2_prompts[0])
        self.assertIn("Prior draft outline to evolve", r2_prompts[0])
        # challenge omits p0 from writer KV cache and token pools so it cannot copy Draft 0 verbatim!
        self.assertNotIn("p0", r2_blocks[1])
        self.assertEqual(r2_pool_lens[1], 0)
        self.assertIn("Revision goal: write a substantially reworked draft", r2_prompts[1])
        # synthesize reverses parents to [p1, p0] to break Draft 0 primacy anchoring.
        self.assertEqual(r2_blocks[2][:3], ["brief", "p1", "p0"])
        self.assertIn("Revision goal: integrate the strongest distinct ideas", r2_prompts[2])
        # explore stays clean.
        self.assertNotIn("Revision goal:", r2_prompts[3])

        # The 96% verbatim clone in R2 group 0 was dropped before pairwise review (7 candidates, not 8).
        self.assertEqual(len(res.candidates), 7)
        self.assertFalse(any("alpha94_tweak" in c.text for c in res.candidates))

    def test_studio_read_run_options_enables_local_synthesis_only_for_multi_round_local_runs(self):
        brief = WritingBrief("Memo", 200, "CEO", "Direct", "memo")
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "fake-key", "CONCLAVE_LOCAL_JUDGE_URL": "http://127.0.0.1:8768"},
            clear=False,
        ):
            opts_local_std = read_run_options({"preset": "standard", "reviewer": "local"}, brief)
            self.assertTrue(opts_local_std["review_feedback"])
            self.assertTrue(opts_local_std["review_synthesis"])

            opts_local_quick = read_run_options({"preset": "quick", "reviewer": "local"}, brief)
            self.assertFalse(opts_local_quick["review_synthesis"])

            opts_judge_std = read_run_options({"preset": "standard", "reviewer": "judge"}, brief)
            self.assertTrue(opts_judge_std["review_feedback"])
            self.assertFalse(opts_judge_std["review_synthesis"])

            opts_gem_std = read_run_options({"preset": "standard", "reviewer": "gemini"}, brief)
            self.assertTrue(opts_gem_std["review_feedback"])
            self.assertFalse(opts_gem_std["review_synthesis"])


if __name__ == "__main__":
    unittest.main()
