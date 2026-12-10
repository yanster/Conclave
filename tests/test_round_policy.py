from dataclasses import asdict
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from swarm_reason.external_review import PairComparison
from swarm_reason.review_feedback import DraftFeedback, RoundReviewDigest
from swarm_reason.round_policy import (
    RoundBudget,
    RoundController,
    RoundTelemetry,
    collect_round_telemetry,
    estimate_round_bounds,
    evaluate_shadow_trace,
)
from swarm_reason.solver import Candidate, Options, Solver
from swarm_reason.writing import WritingBrief


def _telemetry(**overrides) -> RoundTelemetry:
    base = dict(
        round_number=1,
        elapsed_s=10.0,
        last_round_s=10.0,
        winner_id=0,
        winner_round=1,
        prev_winner_id=None,
        winner_hit_limit=False,
        winner_error_count=0,
        winner_length_tier=0,
        winner_length_ratio=1.0,
        substance_constraint_split=False,
        winner_snapshot_id="v0",
        active_snapshot_id="v0",
        unestablished_claim_count=0,
        new_unique_count=4,
        attempted_swarms=4,
        pool_size=4,
        leader_margin_gap=0.60,
        leader_order_clean_rate=1.0,
        incumbent_h2h_gain=None,
        incumbent_beaten_by_any=False,
        leader_weakness_count=0,
        top_split_tradeoff_count=0,
        donor_idea_count=0,
        has_digest=False,
    )
    base.update(overrides)
    return RoundTelemetry(**base)


def _make_mock_solver() -> Solver:
    solver = object.__new__(Solver)
    solver.model_id = solver.path = "fixture"
    solver.backend = None
    solver.tokenizer = Mock()
    solver.tokenizer.apply_chat_template.return_value = "User __SWARM_PROBLEM_CONTENT__ Assistant"
    solver.encode = list
    solver.append = Mock(return_value=SimpleNamespace(length=5))
    solver.swarm = Mock(return_value=([], [0]))
    return solver


class RoundPolicyTests(unittest.TestCase):
    def test_estimate_round_bounds_scales_with_brief_mode_and_research(self):
        direct = estimate_round_bounds(None, mode="direct")
        self.assertEqual((direct.min_rounds, direct.max_rounds), (1, 1))

        calc_decision = estimate_round_bounds(None, mode="latent", has_decision_evidence=True)
        self.assertEqual((calc_decision.min_rounds, calc_decision.max_rounds), (1, 2))

        short_rich = WritingBrief("Topic", 400, "Readers", "Plain", context="x" * 500)
        b_short = estimate_round_bounds(short_rich, research=False)
        self.assertEqual((b_short.min_rounds, b_short.max_rounds), (1, 3))

        long_brief = WritingBrief("Topic", 1500, "Readers", "Analytical")
        b_long = estimate_round_bounds(long_brief, research=False)
        self.assertEqual((b_long.min_rounds, b_long.max_rounds), (2, 4))

        research_brief = WritingBrief("Topic", 600, "Readers", "Analytical")
        b_res = estimate_round_bounds(research_brief, research=True)
        self.assertEqual((b_res.min_rounds, b_res.max_rounds), (2, 4))

        # Planned rounds expands max_rounds so calibration runs observe real signals.
        b_cal = estimate_round_bounds(short_rich, planned_rounds=5)
        self.assertEqual(b_cal.max_rounds, 5)

    def test_layer0_guardrails_and_layer1_mandatory_revisions(self):
        ctrl = RoundController(RoundBudget(min_rounds=2, max_rounds=3, time_budget_s=25.0))

        self.assertEqual(ctrl.evaluate(_telemetry(round_number=1), mode="direct").reason_code, "direct_mode")
        self.assertEqual(ctrl.evaluate(_telemetry(round_number=1)).reason_code, "min_rounds_not_met")
        self.assertEqual(
            ctrl.evaluate(_telemetry(round_number=2, elapsed_s=18.0, last_round_s=10.0)).reason_code,
            "time_budget_exceeded",
        )
        self.assertEqual(ctrl.evaluate(_telemetry(round_number=3)).reason_code, "max_rounds_reached")

        # Layer 1 triggers (fresh evidence, defects, substance-constraint split)
        ctrl1 = RoundController(RoundBudget(min_rounds=1, max_rounds=4))
        ev_dec = ctrl1.evaluate(_telemetry(round_number=1, winner_snapshot_id="v0", active_snapshot_id="v1"))
        self.assertEqual((ev_dec.action, ev_dec.reason_code), ("continue", "new_evidence_published"))

        def_dec = ctrl1.evaluate(_telemetry(round_number=2, winner_error_count=1))
        self.assertEqual((def_dec.action, def_dec.reason_code), ("continue", "winner_defect"))
        self.assertEqual(def_dec.hints.strategies, ("derive", "challenge"))

        len_dec = ctrl1.evaluate(_telemetry(round_number=1, winner_length_ratio=0.52))
        self.assertEqual((len_dec.action, len_dec.reason_code), ("continue", "winner_defect"))

        split_dec = ctrl1.evaluate(_telemetry(round_number=1, substance_constraint_split=True))
        self.assertEqual((split_dec.action, split_dec.reason_code), ("continue", "substance_constraint_split"))
        self.assertEqual(split_dec.hints.strategies, ("derive", "challenge"))

        # Round 2 substance_constraint_split must NOT force Round 3 when Round 2 already converged cleanly
        split_r2 = ctrl1.evaluate(
            _telemetry(
                round_number=2,
                winner_id=6,
                prev_winner_id=1,
                substance_constraint_split=True,
                leader_margin_gap=0.30,
                leader_order_clean_rate=1.0,
            )
        )
        self.assertEqual((split_r2.action, split_r2.reason_code), ("stop", "converged"))

    def test_layer2_stagnation_and_patience_and_layer3_voi_rules(self):
        # Round 1 clean sweep -> stop
        ctrl = RoundController(RoundBudget(min_rounds=1, max_rounds=4))
        d1 = ctrl.evaluate(_telemetry(round_number=1, leader_margin_gap=0.60, leader_order_clean_rate=1.0))
        self.assertEqual((d1.action, d1.reason_code), ("stop", "converged_round_1"))

        # Round 1 with donor ideas -> actionable continue
        d1_donor = ctrl.evaluate(_telemetry(round_number=1, leader_margin_gap=0.60, donor_idea_count=1))
        self.assertEqual((d1_donor.action, d1_donor.reason_code), ("continue", "actionable_round_1"))

        # Round 1 contested -> continue with synthesis-heavy hints
        d1_split = ctrl.evaluate(_telemetry(round_number=1, leader_margin_gap=0.08, top_split_tradeoff_count=1))
        self.assertEqual((d1_split.action, d1_split.reason_code), ("continue", "contested_field"))
        self.assertEqual(d1_split.hints.strategies, ("synthesize", "challenge", "derive"))

        # Round 2 stagnation (all clones) -> stop
        d2_stag = ctrl.evaluate(_telemetry(round_number=2, prev_winner_id=0, new_unique_count=0))
        self.assertEqual((d2_stag.action, d2_stag.reason_code), ("stop", "population_stagnated"))

        # Round 2 incumbent held with patience=2 requires two consecutive non-improving rounds
        ctrl_p2 = RoundController(RoundBudget(min_rounds=1, max_rounds=4, patience=2))
        r2 = ctrl_p2.evaluate(
            _telemetry(
                round_number=2,
                winner_id=0,
                prev_winner_id=0,
                incumbent_h2h_gain=0.0,
                incumbent_beaten_by_any=False,
                leader_margin_gap=0.18,
                leader_order_clean_rate=0.67,
            )
        )
        # First non-improving round falls through Layer 2 into diminishing_returns (gain 0.0 < 0.12)
        self.assertEqual((r2.action, r2.reason_code), ("stop", "diminishing_returns"))
        self.assertEqual(ctrl_p2.non_improving_streak, 1)
        r3 = ctrl_p2.evaluate(
            _telemetry(
                round_number=3,
                winner_id=0,
                prev_winner_id=0,
                incumbent_h2h_gain=0.0,
                incumbent_beaten_by_any=False,
                leader_margin_gap=0.50,
            )
        )
        self.assertEqual((r3.action, r3.reason_code), ("stop", "incumbent_held"))

        # Round 2 decisive sweep stops cleanly instead of burning Round 3; contested strong momentum continues
        ctrl_v = RoundController(RoundBudget(min_rounds=1, max_rounds=4))
        self.assertEqual(
            ctrl_v.evaluate(
                _telemetry(
                    round_number=2,
                    winner_id=4,
                    prev_winner_id=0,
                    incumbent_h2h_gain=0.81,
                    incumbent_beaten_by_any=True,
                    leader_margin_gap=0.30,
                    leader_order_clean_rate=1.0,
                )
            ).reason_code,
            "converged",
        )
        self.assertEqual(
            ctrl_v.evaluate(
                _telemetry(
                    round_number=2,
                    winner_id=4,
                    prev_winner_id=0,
                    incumbent_h2h_gain=0.65,
                    incumbent_beaten_by_any=True,
                    leader_margin_gap=0.16,
                    leader_order_clean_rate=0.75,
                )
            ).reason_code,
            "momentum_improving",
        )
        self.assertEqual(
            ctrl_v.evaluate(
                _telemetry(
                    round_number=2,
                    winner_id=4,
                    prev_winner_id=0,
                    incumbent_h2h_gain=0.05,
                    incumbent_beaten_by_any=True,
                    leader_margin_gap=0.16,
                    leader_order_clean_rate=0.75,
                )
            ).reason_code,
            "diminishing_returns",
        )
        self.assertEqual(
            ctrl_v.evaluate(
                _telemetry(
                    round_number=2,
                    winner_id=4,
                    prev_winner_id=0,
                    incumbent_h2h_gain=0.20,
                    incumbent_beaten_by_any=True,
                    leader_margin_gap=0.16,
                    leader_order_clean_rate=0.75,
                )
            ).reason_code,
            "gray_zone_default_stop",
        )

        # Layer 1 new_evidence_published must NOT loop forever once Round 2 reviewed on the new snapshot
        ctrl_ev = RoundController(RoundBudget(min_rounds=1, max_rounds=4))
        r2_inc = ctrl_ev.evaluate(
            _telemetry(
                round_number=2,
                winner_id=0,
                prev_winner_id=0,
                winner_snapshot_id="v0",
                active_snapshot_id="v1",
                comparison_snapshot_id="v1",
                incumbent_h2h_gain=0.0,
                incumbent_beaten_by_any=False,
            )
        )
        self.assertEqual((r2_inc.action, r2_inc.reason_code), ("stop", "incumbent_held"))

    def test_collect_round_telemetry_uses_order_consistency_and_h2h_gain(self):
        c0 = Candidate(0, "draft zero", 1, "derive", [], [0], 10, 5, False, [], 500, [], "v0")
        c1 = Candidate(1, "draft one", 1, "challenge", [], [1], 10, 5, False, [], 500, [], "v0")
        c2 = Candidate(2, "draft two", 2, "synthesize", [0, 1], [0], 12, 6, False, [], 505, [], "v0")
        brief = WritingBrief("Topic", 500, "Readers", "Plain")

        comparisons = {("v0", 0, 1): 2.0, ("v0", 0, 2): -3.0, ("v0", 1, 2): -1.0}
        details = {
            ("v0", 0, 1): PairComparison(margin=2.0, ab_score=2.0, ba_score=-2.0),
            ("v0", 0, 2): PairComparison(margin=-3.0, ab_score=-3.0, ba_score=3.0),
            ("v0", 1, 2): PairComparison(margin=-1.0, ab_score=0.5, ba_score=2.5),  # order-inconsistent split
        }
        digest = RoundReviewDigest(
            by_draft={2: DraftFeedback(strengths=("Cohesive",), weaknesses=("Ending abrupt",))},
            split_tradeoffs=((1, 2, "A clearer", "B deeper"),),
            donor_ideas=((1, "Concrete example"),),
            source="pairwise",
        )
        scores = {0: 0.1, 1: -0.9, 2: 1.4}
        tel = collect_round_telemetry(
            round_number=2,
            elapsed_s=22.5,
            last_round_s=11.0,
            ranking=[c2, c0, c1],
            parent_ranking=[c2, c0, c1],
            winner=c2,
            prev_winner_id=0,
            pool=[c0, c1, c2],
            round_new_ids=[2],
            attempted_swarms=2,
            played={0: 2, 1: 2, 2: 2},
            eff_score_fn=scores.__getitem__,
            comparisons=comparisons,
            comparison_details=details,
            active_snapshot_id="v0",
            assignment=brief,
            round_digest=digest,
        )
        self.assertEqual(tel.winner_id, 2)
        self.assertEqual(tel.leader_order_clean_rate, 0.5)  # clean vs c0, split vs c1
        self.assertGreater(tel.incumbent_h2h_gain, 0.9)  # tanh(3.0 / 2) ≈ 0.9051
        self.assertTrue(tel.incumbent_beaten_by_any)
        self.assertEqual(tel.leader_weakness_count, 1)
        self.assertEqual(tel.top_split_tradeoff_count, 1)
        self.assertEqual(tel.donor_idea_count, 1)

    def test_solver_records_shadow_decisions_without_altering_fixed_rounds(self):
        solver = _make_mock_solver()
        # 3 rounds * 2 swarms = 6 drafts. Draft 1 sweeps Round 1 and holds #1 across Rounds 2 and 3.
        solver.answer = Mock(side_effect=[(f"candidate text {i}", 20, 5, False) for i in range(6)])
        solver.compare = Mock(side_effect=lambda brief, suffix, a, b, steps: 4.0 if a.id == 1 else (-4.0 if b.id == 1 else 0.0))

        result = solver.solve("Decide optimal order", Options(rounds=3, swarms=2, agents=1, keep=1))

        # Shadow mode must NEVER stop early: all 6 drafts across 3 fixed rounds still run.
        self.assertEqual(len(result.candidates), 6)
        self.assertEqual(result.winner, 1)
        self.assertEqual(len(result.round_decisions), 3)
        self.assertIn("round_budget", result.configuration)
        self.assertTrue(all(d["shadow"] for d in result.round_decisions))
        self.assertEqual(result.round_decisions[0]["action"], "stop")
        self.assertEqual(result.round_decisions[0]["reason_code"], "converged_round_1")
        self.assertEqual(result.round_decisions[1]["action"], "stop")
        self.assertEqual(result.round_decisions[1]["reason_code"], "incumbent_held")
        self.assertEqual(result.round_decisions[2]["reason_code"], "max_rounds_reached")

        summary = evaluate_shadow_trace(asdict(result))
        self.assertEqual(summary["actual_rounds"], 3)
        self.assertEqual(summary["shadow_stop_round"], 1)
        self.assertEqual(summary["shadow_winner"], 1)
        self.assertTrue(summary["winner_matched"])
        self.assertEqual(summary["rounds_saved"], 2)
        self.assertIsNone(summary["missed_h2h_margin"])

    def test_evaluate_shadow_trace_reports_missed_margin_when_late_round_wins(self):
        solver = _make_mock_solver()
        # Draft 1 dominates Round 1, then Draft 3 (Round 2) beats Draft 1 by +3.0.
        solver.answer = Mock(side_effect=[(f"draft {i}", 20, 5, False) for i in range(4)])

        def compare(brief, suffix, a, b, steps):
            rank = {0: 0, 1: 2, 2: 1, 3: 5}
            return float(rank[a.id] - rank[b.id])

        solver.compare = Mock(side_effect=compare)
        result = solver.solve("Pick plan", Options(rounds=2, swarms=2, agents=1, keep=1))
        self.assertEqual(result.winner, 3)

        summary = evaluate_shadow_trace(asdict(result))
        self.assertEqual(summary["shadow_stop_round"], 1)
        self.assertEqual(summary["shadow_winner"], 1)
        self.assertFalse(summary["winner_matched"])
        self.assertEqual(summary["missed_h2h_margin"], 3.0)

    def test_solver_shadow_mode_with_judge_details_does_not_leak_stale_digest(self):
        solver = _make_mock_solver()
        brief = WritingBrief("Explain active inference", 10, "General readers", "Clear")
        solver.answer = Mock(
            side_effect=[
                ("One two three four five six seven eight nine ten.", 20, 10, False),
                ("Alpha beta gamma delta epsilon zeta eta theta iota kappa.", 20, 10, False),
                ("Revised one two three four five six seven eight nine ten.", 25, 10, False),
                ("Fresh alpha beta gamma delta epsilon zeta eta theta iota.", 25, 10, False),
            ]
        )

        def fake_judge(brief_text, pairs, review_inst, **kwargs):
            details_out = kwargs["details_out"]
            margins = []
            for a_text, b_text in pairs:
                # Round 1: split tradeoff between Draft 0 and Draft 1.
                # Round 2: Revised Draft 2 cleanly beats everyone with no splits or keepers.
                if "Revised" in a_text:
                    details_out.append(PairComparison(margin=3.0, ab_score=3.0, ba_score=-3.0, reason_ab="Draft A clearer", reason_ba="Draft B clearer"))
                    margins.append(3.0)
                elif "Revised" in b_text:
                    details_out.append(PairComparison(margin=-3.0, ab_score=-3.0, ba_score=3.0, reason_ab="Draft B clearer", reason_ba="Draft A clearer"))
                    margins.append(-3.0)
                else:
                    details_out.append(PairComparison(margin=0.0, ab_score=1.0, ba_score=1.0, reason_ab="A stronger voice", reason_ba="B stronger voice"))
                    margins.append(0.0)
            return margins

        with patch("swarm_reason.solver.compare_pairs_local_judge", side_effect=fake_judge):
            result = solver.solve(brief, Options(rounds=2, swarms=2, agents=1, keep=1, reviewer="judge"))

        self.assertEqual(len(result.round_decisions), 2)
        # Round 1 saw the split tradeoff -> contested_field
        self.assertEqual(result.round_decisions[0]["reason_code"], "contested_field")
        self.assertGreater(result.round_decisions[0]["telemetry"]["top_split_tradeoff_count"], 0)
        # Round 2 evaluated fresh pairwise digest (winner=2 had 0 split tradeoffs)
        self.assertEqual(result.round_decisions[1]["telemetry"]["winner_id"], 2)
        self.assertEqual(result.round_decisions[1]["telemetry"]["top_split_tradeoff_count"], 0)
        self.assertGreater(result.round_decisions[1]["telemetry"]["incumbent_h2h_gain"], 0.9)

    def test_adaptive_mode_stops_after_round_1_and_skips_local_synthesis(self):
        solver = _make_mock_solver()
        brief = WritingBrief("Short clear essay", 10, "Readers", "Plain")
        # Only 2 drafts should be written if Round 1 stops early (not 6 across max_rounds=3).
        solver.answer = Mock(
            side_effect=[
                ("One two three four five six seven eight nine ten.", 20, 10, False),
                ("Alpha beta gamma delta epsilon zeta eta theta iota kappa.", 20, 10, False),
            ]
        )
        solver.compare = Mock(side_effect=lambda b, s, a, bb, st, **kw: 4.0 if a.id == 0 else -4.0)
        events = []
        progress = []

        result = solver.solve(
            brief,
            Options(
                round_policy="adaptive",
                min_rounds=1,
                max_rounds=3,
                swarms=2,
                agents=1,
                keep=1,
                review_synthesis=True,
            ),
            on_activity=events.append,
            on_progress=progress.append,
        )

        self.assertEqual(len(result.candidates), 2)
        self.assertEqual(solver.answer.call_count, 2)  # No Round 2 drafts and no local review synthesis call!
        self.assertEqual(result.configuration["rounds_completed"], 1)
        self.assertEqual(len(result.round_decisions), 1)
        self.assertFalse(result.round_decisions[0]["shadow"])
        self.assertEqual(result.round_decisions[0]["action"], "stop")
        self.assertEqual(result.round_decisions[0]["reason_code"], "converged_round_1")
        dec_events = [e for e in events if e.get("kind") == "round_decision"]
        self.assertEqual(len(dec_events), 1)
        self.assertEqual(dec_events[0]["action"], "stop")
        self.assertTrue(any("up to 3" in msg for msg in progress))

    def test_adaptive_mode_expands_on_momentum_stops_on_incumbent_held_and_bounds_pairs(self):
        solver = _make_mock_solver()
        # 4 swarms/round, max_rounds=4:
        # - Round 1 (ids 0..3): close contest between 0 and 1 -> continues (contested_field)
        # - Round 2 (ids 4..7): draft 4 beats prior leader 1 strongly, while draft 5 stays close (gap < 0.20)
        #   -> continues (momentum_improving)
        # - Round 3 (ids 8..11): draft 4 holds #1 against all new challengers -> stops (incumbent_held)
        # Total rounds should be 3 (never 4), and bounded top-K=3 keeps pairs well below C(12, 2)=66.
        solver.answer = Mock(side_effect=[(f"unique draft variant {i}", 20, 5, False) for i in range(16)])
        strengths = {
            0: 2.0, 1: 2.1, 2: 0.0, 3: 0.0,   # Round 1 close race (gap small)
            4: 5.0, 5: 4.5, 6: 1.0, 7: 1.0,   # Round 2 strong leap over D1, but D5 is close (gap < 0.20)
            8: 2.0, 9: 1.5, 10: 1.0, 11: 0.5, # Round 3 all lose to Draft 4
        }
        solver.compare = Mock(side_effect=lambda b, s, a, bb, st: float(strengths[a.id] - strengths[bb.id]))

        result = solver.solve(
            "Choose the best plan",
            Options(round_policy="adaptive", min_rounds=1, max_rounds=4, swarms=4, agents=1, keep=1),
        )

        self.assertEqual(result.configuration["rounds_completed"], 3)
        self.assertEqual(len(result.candidates), 12)  # Stopped before Round 4!
        self.assertEqual(result.winner, 4)
        self.assertEqual(
            [d["reason_code"] for d in result.round_decisions],
            ["contested_field", "momentum_improving", "incumbent_held"],
        )
        # With default adaptive review_top_k=3: R1=6 pairs, R2<=18 new pairs, R3<=18 new pairs (<=42 << 66)
        self.assertLessEqual(solver.compare.call_count, 42)

    def test_adaptive_decoupled_research_stops_on_empty_followup_and_continues_on_new_evidence(self):
        from swarm_reason.research import EvidenceRecord, EvidenceSnapshot

        brief = WritingBrief("AI self-improvement", 10, "Readers", "Plain")

        # Case A: Round 1 sweeps cleanly + follow-up research returns [] -> stops after Round 1.
        solver_a = _make_mock_solver()
        solver_a.answer = Mock(
            side_effect=[
                ("One two three four five six seven eight nine ten.", 20, 10, False),
                ("Alpha beta gamma delta epsilon zeta eta theta iota kappa.", 20, 10, False),
            ]
        )
        solver_a.compare = Mock(side_effect=lambda b, s, a, bb, st, **kw: 4.0 if a.id == 0 else -4.0)
        solver_a._maybe_run_research_claims = Mock(return_value=([], 12))

        res_a = solver_a.solve(
            brief,
            Options(
                round_policy="adaptive",
                min_rounds=1,
                max_rounds=3,
                swarms=2,
                agents=1,
                keep=1,
                research=True,
                upfront_research=False,
            ),
        )
        self.assertEqual(res_a.configuration["rounds_completed"], 1)
        self.assertEqual(res_a.round_decisions[0]["reason_code"], "converged_round_1")
        solver_a._maybe_run_research_claims.assert_called_once()

        # Case B: Round 1 sweeps cleanly, BUT follow-up research publishes new evidence v1 -> forces Round 2!
        solver_b = _make_mock_solver()
        solver_b.answer = Mock(
            side_effect=[
                ("One two three four five six seven eight nine ten.", 20, 10, False),
                ("Alpha beta gamma delta epsilon zeta eta theta iota kappa.", 20, 10, False),
                ("Revised one two three four five six seven eight nine [E1].", 22, 10, False),
                ("Another alpha beta gamma delta epsilon zeta eta theta [E1].", 22, 10, False),
                ("Third round one two three four five six seven eight [E1].", 24, 10, False),
                ("Third round alpha beta gamma delta epsilon zeta eta [E1].", 24, 10, False),
            ]
        )
        solver_b.compare = Mock(side_effect=lambda b, s, a, bb, st, **kw: 4.0 if a.id in (0, 2) and bb.id != 2 else -4.0)
        new_snap = EvidenceSnapshot(
            snapshot_id="v1",
            claim="Empirical check",
            falsification="Counter",
            records=[EvidenceRecord("E1", "Empirical check", "https://example.org", "Example", "Verified quote.", stance="supports")],
            finding="Verified.",
            phase="followup",
        )
        solver_b._maybe_run_research_claims = Mock(side_effect=[([new_snap], 20), ([], 10)])

        res_b = solver_b.solve(
            brief,
            Options(
                round_policy="adaptive",
                min_rounds=1,
                max_rounds=3,
                swarms=2,
                agents=1,
                keep=1,
                research=True,
                upfront_research=False,
            ),
        )
        # Round 2 Draft 2 sweeps cleanly on v1 -> stops cleanly at Round 2 (converged) instead of wasting Round 3!
        self.assertEqual(res_b.configuration["rounds_completed"], 2)
        self.assertEqual(res_b.round_decisions[0]["action"], "continue")
        self.assertEqual(res_b.round_decisions[0]["reason_code"], "new_evidence_published")
        self.assertEqual(res_b.round_decisions[1]["action"], "stop")
        self.assertEqual(res_b.round_decisions[1]["reason_code"], "converged")

    def test_cli_and_studio_parse_adaptive_round_options(self):
        from swarm_reason.cli import main as cli_main
        from swarm_reason.studio import read_run_options

        brief = WritingBrief("Memo", 600, "CEO", "Direct", "memo")
        std = read_run_options({"preset": "standard", "reviewer": "local"}, brief)
        self.assertEqual(std["round_policy"], "adaptive")
        self.assertEqual(std["max_rounds"], 3)
        self.assertTrue(std["review_synthesis"])

        fixed_override = read_run_options({"preset": "standard", "round_policy": "fixed", "reviewer": "local"}, brief)
        self.assertEqual(fixed_override["round_policy"], "fixed")
        self.assertIsNone(fixed_override["max_rounds"])

        quick = read_run_options({"preset": "quick", "reviewer": "local"}, brief)
        self.assertEqual(quick["round_policy"], "fixed")
        self.assertFalse(quick["review_synthesis"])

        with self.assertRaises(ValueError):
            read_run_options({"preset": "standard", "round_policy": "bogus", "reviewer": "local"}, brief)
        with self.assertRaises(ValueError):
            read_run_options({"preset": "standard", "min_rounds": 4, "max_rounds": 2, "reviewer": "local"}, brief)

        captured_opts = []
        fake_result = SimpleNamespace(
            answer="Done",
            winner=0,
            candidates=[SimpleNamespace(id=0, hit_limit=False, body_words=10)],
        )

        class FakeSolver:
            def __init__(self, *args, **kwargs):
                pass

            def solve(self, problem, opts):
                captured_opts.append(opts)
                return fake_result

        with patch("swarm_reason.cli.Solver", FakeSolver):
            cli_main(["Decide X", "--rounds", "auto", "--min-rounds", "1", "--max-rounds", "4", "--time-budget", "180"])
        self.assertEqual(len(captured_opts), 1)
        self.assertEqual(captured_opts[0].round_policy, "adaptive")
        self.assertEqual(captured_opts[0].min_rounds, 1)
        self.assertEqual(captured_opts[0].max_rounds, 4)
        self.assertEqual(captured_opts[0].time_budget_s, 180.0)


if __name__ == "__main__":
    unittest.main()
