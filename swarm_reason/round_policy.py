"""Dynamic round policy, shadow telemetry collection, and offline calibration helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import tanh
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class RoundBudget:
    """Bounds and thresholds governing dynamic round stopping/continuation."""

    policy: str = "adaptive"  # "fixed" | "adaptive"
    min_rounds: int = 1
    max_rounds: int = 4
    time_budget_s: float | None = None
    patience: int = 1
    clear_margin_threshold: float = 0.5
    round1_dominance_gap: float = 0.45
    round2_decisive_gap: float = 0.20
    momentum_gain_threshold: float = 0.55
    diminishing_gain_threshold: float = 0.12
    contested_gap_threshold: float = 0.15

    def __post_init__(self) -> None:
        if self.policy not in ("fixed", "adaptive"):
            raise ValueError("RoundBudget policy must be 'fixed' or 'adaptive'")
        if self.min_rounds < 1 or self.max_rounds < self.min_rounds:
            raise ValueError("Require 1 <= min_rounds <= max_rounds")
        if self.patience < 1:
            raise ValueError("patience must be positive")
        if self.time_budget_s is not None and self.time_budget_s <= 0:
            raise ValueError("time_budget_s must be positive when set")


@dataclass(frozen=True)
class NextRoundHints:
    """Advisory adjustments for the next round (logged in shadow mode; applied in adaptive mode)."""

    strategies: tuple[str, ...] | None = None
    temperature_scale: float = 1.0
    focus_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategies": list(self.strategies) if self.strategies is not None else None,
            "temperature_scale": self.temperature_scale,
            "focus_note": self.focus_note,
        }


@dataclass(frozen=True)
class RoundTelemetry:
    """Normalized round-boundary measurements across deterministic checks, tournament, and review digest."""

    round_number: int
    elapsed_s: float
    last_round_s: float
    winner_id: int
    winner_round: int
    prev_winner_id: int | None
    winner_hit_limit: bool
    winner_error_count: int
    winner_length_tier: int
    winner_length_ratio: float | None
    substance_constraint_split: bool
    winner_snapshot_id: str
    active_snapshot_id: str
    unestablished_claim_count: int
    new_unique_count: int
    attempted_swarms: int
    pool_size: int
    leader_margin_gap: float
    leader_order_clean_rate: float
    incumbent_h2h_gain: float | None
    incumbent_beaten_by_any: bool
    leader_weakness_count: int
    top_split_tradeoff_count: int
    donor_idea_count: int
    has_digest: bool
    comparison_snapshot_id: str = "v0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoundDecision:
    """Auditable stop/continue recommendation emitted at a round boundary."""

    round_number: int
    action: str  # "continue" | "stop"
    reason_code: str
    summary: str
    shadow: bool = True
    telemetry: dict[str, Any] = field(default_factory=dict)
    hints: NextRoundHints = field(default_factory=NextRoundHints)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_number,
            "action": self.action,
            "reason_code": self.reason_code,
            "summary": self.summary,
            "shadow": self.shadow,
            "telemetry": dict(self.telemetry),
            "hints": self.hints.to_dict(),
        }


def estimate_round_bounds(
    assignment: Any | None,
    *,
    mode: str = "latent",
    research: bool = False,
    has_decision_evidence: bool = False,
    planned_rounds: int | None = None,
    policy: str = "adaptive",
    time_budget_s: float | None = None,
) -> RoundBudget:
    """Compute a prior (min_rounds, max_rounds) envelope from the brief, mode, and research config."""
    if mode == "direct":
        return RoundBudget(policy=policy, min_rounds=1, max_rounds=1, time_budget_s=time_budget_s)

    if assignment is not None:
        context_len = len((getattr(assignment, "context", "") or "").strip())
        target_words = int(getattr(assignment, "target_words", 500) or 500)
        if target_words <= 450 and context_len >= 400 and not research:
            min_rounds, max_rounds = 1, 3
        elif target_words >= 1200 or research:
            min_rounds, max_rounds = 2, 4
        else:
            min_rounds, max_rounds = 1, 3
    elif has_decision_evidence:
        min_rounds, max_rounds = 1, 2
    elif mode == "best-of":
        min_rounds, max_rounds = 1, 3
    else:
        min_rounds, max_rounds = 1, 3

    if planned_rounds is not None and planned_rounds >= 1:
        max_rounds = max(max_rounds, int(planned_rounds))
    min_rounds = min(min_rounds, max_rounds)
    return RoundBudget(
        policy=policy,
        min_rounds=min_rounds,
        max_rounds=max_rounds,
        time_budget_s=time_budget_s,
    )


def resolve_round_budget(
    opts: Any,
    assignment: Any | None,
    *,
    has_decision_evidence: bool = False,
) -> RoundBudget:
    """Resolve effective RoundBudget from Options (supporting both fixed shadow and adaptive modes)."""
    policy = getattr(opts, "round_policy", "fixed")
    mode = getattr(opts, "mode", "latent")
    research = bool(getattr(opts, "research", False))
    time_budget_s = getattr(opts, "time_budget_s", None)
    explicit_min = getattr(opts, "min_rounds", None)
    explicit_max = getattr(opts, "max_rounds", None)

    if mode == "direct":
        return RoundBudget(policy=policy, min_rounds=1, max_rounds=1, time_budget_s=time_budget_s)

    if policy == "adaptive":
        base = estimate_round_bounds(
            assignment,
            mode=mode,
            research=research,
            has_decision_evidence=has_decision_evidence,
            policy="adaptive",
            time_budget_s=time_budget_s,
        )
        max_rounds = int(explicit_max) if explicit_max is not None else base.max_rounds
        min_rounds = int(explicit_min) if explicit_min is not None else min(base.min_rounds, max_rounds)
        if max_rounds < min_rounds:
            max_rounds = min_rounds
        return RoundBudget(
            policy="adaptive",
            min_rounds=min_rounds,
            max_rounds=max_rounds,
            time_budget_s=time_budget_s,
        )

    planned = 1 if mode == "direct" else int(getattr(opts, "rounds", 2))
    return estimate_round_bounds(
        assignment,
        mode=mode,
        research=research,
        has_decision_evidence=has_decision_evidence,
        planned_rounds=planned,
        policy="fixed",
        time_budget_s=time_budget_s,
    )


def _lookup_h2h_margin(
    comparisons: Mapping[tuple[str, int, int], float],
    snapshot_id: str,
    first_id: int,
    second_id: int,
) -> float | None:
    if first_id == second_id:
        return 0.0
    fwd = comparisons.get((snapshot_id, first_id, second_id))
    if fwd is not None:
        return float(fwd)
    rev = comparisons.get((snapshot_id, second_id, first_id))
    if rev is not None:
        return -float(rev)
    return None


def collect_round_telemetry(
    *,
    round_number: int,
    elapsed_s: float,
    last_round_s: float,
    ranking: Sequence[Any],
    parent_ranking: Sequence[Any],
    winner: Any,
    prev_winner_id: int | None,
    pool: Sequence[Any],
    round_new_ids: Sequence[int],
    attempted_swarms: int,
    played: Mapping[int, int],
    eff_score_fn: Callable[[int], float],
    comparisons: Mapping[tuple[str, int, int], float],
    comparison_details: Mapping[tuple[str, int, int], Any],
    active_snapshot_id: str,
    comparison_snapshot_id: str | None = None,
    assignment: Any | None = None,
    evidence_snapshots: Sequence[Any] = (),
    round_digest: Any | None = None,
    clear_margin_threshold: float = 0.5,
) -> RoundTelemetry:
    """Gather normalized round-boundary telemetry from solver state without running inference."""
    comp_snap = comparison_snapshot_id or active_snapshot_id
    winner_error_count = len(winner.arithmetic_errors) + len(winner.citation_errors)
    if assignment is not None and winner.body_words is not None:
        winner_length_tier, _ = assignment.length_tier_and_score_penalty(winner.body_words)
        winner_length_ratio: float | None = round(winner.body_words / max(1, assignment.target_words), 4)
    else:
        winner_length_tier = 0
        winner_length_ratio = None

    substance_constraint_split = bool(parent_ranking) and parent_ranking[0].id != winner.id
    unestablished_claim_count = sum(
        1 for snap in evidence_snapshots if not getattr(snap, "has_verified_evidence", False)
    )

    pool_ids = {c.id for c in pool}
    denom = max(1, len(pool_ids) - 1)
    runner_up = next((c for c in ranking if c.id != winner.id and c.id in pool_ids), None)
    if runner_up is not None and len(pool_ids) >= 2:
        leader_margin_gap = round((eff_score_fn(winner.id) - eff_score_fn(runner_up.id)) / denom, 4)
    else:
        leader_margin_gap = 0.0

    # Order-consistency / clean-win rate for winner against every active opponent in pool.
    total_matchups = 0
    clean_wins = 0
    for (snap, a_id, b_id), margin in comparisons.items():
        if snap != comp_snap:
            continue
        if winner.id not in (a_id, b_id):
            continue
        if a_id not in pool_ids or b_id not in pool_ids:
            continue
        total_matchups += 1
        w_is_a = a_id == winner.id
        detail = comparison_details.get((snap, a_id, b_id))
        if detail is not None and (detail.ab_score != 0.0 or detail.ba_score != 0.0):
            is_clean = (
                (detail.ab_score > 0 and detail.ba_score < 0)
                if w_is_a
                else (detail.ab_score < 0 and detail.ba_score > 0)
            )
        else:
            w_margin = margin if w_is_a else -margin
            is_clean = w_margin >= clear_margin_threshold
        if is_clean:
            clean_wins += 1
    leader_order_clean_rate = round(clean_wins / total_matchups, 4) if total_matchups > 0 else 0.0

    incumbent_h2h_gain: float | None = None
    incumbent_beaten_by_any = False
    new_id_set = set(round_new_ids)
    if prev_winner_id is not None:
        if winner.id == prev_winner_id:
            incumbent_h2h_gain = 0.0
        else:
            direct_margin = _lookup_h2h_margin(comparisons, comp_snap, winner.id, prev_winner_id)
            if direct_margin is not None:
                incumbent_h2h_gain = round(tanh(direct_margin / 2.0), 4)
            elif played.get(prev_winner_id, 0) > 0:
                incumbent_h2h_gain = round((eff_score_fn(winner.id) - eff_score_fn(prev_winner_id)) / denom, 4)

        if winner.id != prev_winner_id and winner.id in new_id_set:
            incumbent_beaten_by_any = True
        else:
            for cid in round_new_ids:
                m = _lookup_h2h_margin(comparisons, comp_snap, cid, prev_winner_id)
                if m is not None and m >= 0.0:
                    incumbent_beaten_by_any = True
                    break

    has_digest = bool(round_digest is not None and round_digest.has_feedback())
    leader_weakness_count = 0
    top_split_tradeoff_count = 0
    donor_idea_count = 0
    if has_digest and round_digest is not None:
        leader_fb = round_digest.by_draft.get(winner.id)
        if leader_fb is not None:
            leader_weakness_count = len(leader_fb.weaknesses)
        top_split_tradeoff_count = sum(
            1 for a_id, b_id, _, _ in round_digest.split_tradeoffs if winner.id in (a_id, b_id)
        )
        donor_idea_count = len(round_digest.donor_ideas)

    return RoundTelemetry(
        round_number=round_number,
        elapsed_s=round(elapsed_s, 3),
        last_round_s=round(last_round_s, 3),
        winner_id=winner.id,
        winner_round=winner.round,
        prev_winner_id=prev_winner_id,
        winner_hit_limit=bool(winner.hit_limit),
        winner_error_count=winner_error_count,
        winner_length_tier=winner_length_tier,
        winner_length_ratio=winner_length_ratio,
        substance_constraint_split=substance_constraint_split,
        winner_snapshot_id=getattr(winner, "evidence_snapshot", "v0"),
        active_snapshot_id=active_snapshot_id,
        comparison_snapshot_id=comp_snap,
        unestablished_claim_count=unestablished_claim_count,
        new_unique_count=len(round_new_ids),
        attempted_swarms=attempted_swarms,
        pool_size=len(pool_ids),
        leader_margin_gap=leader_margin_gap,
        leader_order_clean_rate=leader_order_clean_rate,
        incumbent_h2h_gain=incumbent_h2h_gain,
        incumbent_beaten_by_any=incumbent_beaten_by_any,
        leader_weakness_count=leader_weakness_count,
        top_split_tradeoff_count=top_split_tradeoff_count,
        donor_idea_count=donor_idea_count,
        has_digest=has_digest,
    )


class RoundController:
    """Deterministic-first round-boundary controller supporting shadow and adaptive modes."""

    def __init__(self, budget: RoundBudget) -> None:
        self.budget = budget
        self._non_improving_streak = 0

    @property
    def non_improving_streak(self) -> int:
        return self._non_improving_streak

    def _make_decision(
        self,
        telemetry: RoundTelemetry,
        action: str,
        reason_code: str,
        summary: str,
        *,
        shadow: bool,
        hints: NextRoundHints | None = None,
    ) -> RoundDecision:
        return RoundDecision(
            round_number=telemetry.round_number,
            action=action,
            reason_code=reason_code,
            summary=summary,
            shadow=shadow,
            telemetry=telemetry.to_dict(),
            hints=hints or NextRoundHints(),
        )

    def evaluate(
        self,
        telemetry: RoundTelemetry,
        *,
        mode: str = "latent",
        shadow: bool = True,
    ) -> RoundDecision:
        """Evaluate round telemetry through the Layer 0–3 priority waterfall."""
        b = self.budget
        r = telemetry.round_number

        if (
            r >= 2
            and telemetry.prev_winner_id is not None
            and telemetry.winner_id == telemetry.prev_winner_id
            and not telemetry.incumbent_beaten_by_any
        ):
            self._non_improving_streak += 1
        else:
            self._non_improving_streak = 0

        # Layer 0 — Hard Guardrails
        if mode == "direct":
            return self._make_decision(
                telemetry, "stop", "direct_mode", "Direct mode runs a single draft.", shadow=shadow
            )
        if b.policy == "fixed" and not shadow:
            if r >= b.max_rounds:
                return self._make_decision(
                    telemetry, "stop", "fixed_policy", f"Reached fixed round count ({b.max_rounds}).", shadow=shadow
                )
            return self._make_decision(
                telemetry, "continue", "fixed_policy", f"Fixed policy continues to round {r + 1} of {b.max_rounds}.", shadow=shadow
            )
        if r >= b.max_rounds:
            return self._make_decision(
                telemetry, "stop", "max_rounds_reached", f"Reached max round bound ({b.max_rounds}).", shadow=shadow
            )
        if b.time_budget_s is not None and (telemetry.elapsed_s + telemetry.last_round_s) > b.time_budget_s:
            return self._make_decision(
                telemetry,
                "stop",
                "time_budget_exceeded",
                f"Projected next round exceeds time budget ({b.time_budget_s:.1f}s).",
                shadow=shadow,
            )
        if r < b.min_rounds:
            return self._make_decision(
                telemetry,
                "continue",
                "min_rounds_not_met",
                f"Round {r} is below minimum round bound ({b.min_rounds}).",
                shadow=shadow,
            )

        # Layer 1.5 — Population Stagnation (always stop if a revision round produced zero unique drafts)
        if r >= 2 and telemetry.new_unique_count == 0:
            return self._make_decision(
                telemetry,
                "stop",
                "population_stagnated",
                f"Round {r} produced no unique non-clone candidates.",
                shadow=shadow,
            )

        # Layer 1 — Mandatory Revision (Fresh Evidence & Fixable Defects)
        # Only mandate a fresh-evidence round when new evidence was published AFTER this round's
        # comparisons (so the current winner has not yet been tested against drafts using it).
        evidence_updated_post_review = (
            telemetry.winner_snapshot_id != telemetry.active_snapshot_id
            and (
                telemetry.active_snapshot_id != telemetry.comparison_snapshot_id
                or r == 1
            )
        )
        if evidence_updated_post_review:
            return self._make_decision(
                telemetry,
                "continue",
                "new_evidence_published",
                f"Evidence updated to {telemetry.active_snapshot_id}; winner was drafted on {telemetry.winner_snapshot_id}.",
                shadow=shadow,
            )

        length_defect = telemetry.winner_length_tier > 0 or (
            telemetry.winner_length_ratio is not None
            and (telemetry.winner_length_ratio < 0.60 or telemetry.winner_length_ratio > 1.15)
        )
        if telemetry.winner_hit_limit or telemetry.winner_error_count > 0 or length_defect:
            reasons = []
            if telemetry.winner_hit_limit:
                reasons.append("hit token limit")
            if telemetry.winner_error_count > 0:
                reasons.append(f"{telemetry.winner_error_count} check error(s)")
            if length_defect:
                reasons.append(f"length ratio {telemetry.winner_length_ratio}")
            hints = NextRoundHints(strategies=("derive", "challenge")) if r >= 2 else NextRoundHints()
            return self._make_decision(
                telemetry,
                "continue",
                "winner_defect",
                f"Winning draft has fixable defect(s): {', '.join(reasons)}.",
                shadow=shadow,
                hints=hints,
            )

        if r == 1 and telemetry.substance_constraint_split:
            return self._make_decision(
                telemetry,
                "continue",
                "substance_constraint_split",
                "A higher-substance candidate was demoted by a fixable constraint penalty.",
                shadow=shadow,
                hints=NextRoundHints(strategies=("derive", "challenge")),
            )

        # Layer 2 — Hard Convergence (Round >= 2)
        if r >= 2 and self._non_improving_streak >= b.patience:
            return self._make_decision(
                telemetry,
                "stop",
                "incumbent_held",
                f"Prior leader (Draft {telemetry.winner_id + 1}) held #1 against all Round {r} challengers.",
                shadow=shadow,
            )

        # Layer 3 — Value-of-Information (Convergence vs. Momentum)
        if r == 1:
            if (
                telemetry.pool_size >= 2
                and telemetry.leader_order_clean_rate >= 1.0
                and telemetry.leader_margin_gap >= b.round1_dominance_gap
                and telemetry.top_split_tradeoff_count == 0
                and telemetry.donor_idea_count == 0
            ):
                return self._make_decision(
                    telemetry,
                    "stop",
                    "converged_round_1",
                    f"Round 1 winner swept cleanly (gap {telemetry.leader_margin_gap:.2f}) with no defects or donor ideas.",
                    shadow=shadow,
                )
            if telemetry.top_split_tradeoff_count > 0 or (
                telemetry.pool_size >= 2 and telemetry.leader_margin_gap < b.contested_gap_threshold
            ):
                return self._make_decision(
                    telemetry,
                    "continue",
                    "contested_field",
                    f"Round 1 field is contested (gap {telemetry.leader_margin_gap:.2f}, splits {telemetry.top_split_tradeoff_count}).",
                    shadow=shadow,
                    hints=NextRoundHints(strategies=("synthesize", "challenge", "derive")),
                )
            return self._make_decision(
                telemetry,
                "continue",
                "actionable_round_1",
                "Round 1 has room for revision or idea synthesis in Round 2.",
                shadow=shadow,
            )

        # Round >= 2: a clean decisive sweep with no splits or donor ideas means the revision already landed.
        if (
            telemetry.pool_size >= 2
            and telemetry.leader_order_clean_rate >= 1.0
            and telemetry.leader_margin_gap >= b.round2_decisive_gap
            and telemetry.top_split_tradeoff_count == 0
            and telemetry.donor_idea_count == 0
        ):
            return self._make_decision(
                telemetry,
                "stop",
                "converged",
                f"Round {r} winner swept cleanly (gap {telemetry.leader_margin_gap:.2f}) with no defects or splits.",
                shadow=shadow,
            )
        if telemetry.incumbent_h2h_gain is not None and telemetry.incumbent_h2h_gain >= b.momentum_gain_threshold:
            return self._make_decision(
                telemetry,
                "continue",
                "momentum_improving",
                f"Round {r} winner improved over prior leader (h2h gain {telemetry.incumbent_h2h_gain:+.2f}).",
                shadow=shadow,
            )
        if telemetry.top_split_tradeoff_count > 0 or (
            telemetry.pool_size >= 2 and telemetry.leader_margin_gap < b.contested_gap_threshold
        ):
            return self._make_decision(
                telemetry,
                "continue",
                "contested_field",
                f"Round {r} top drafts remain contested (gap {telemetry.leader_margin_gap:.2f}, splits {telemetry.top_split_tradeoff_count}).",
                shadow=shadow,
                hints=NextRoundHints(strategies=("synthesize", "challenge", "derive")),
            )
        if telemetry.incumbent_h2h_gain is not None and telemetry.incumbent_h2h_gain < b.diminishing_gain_threshold:
            return self._make_decision(
                telemetry,
                "stop",
                "diminishing_returns",
                f"Round {r} improvement over prior leader is small (h2h gain {telemetry.incumbent_h2h_gain:+.2f}).",
                shadow=shadow,
            )

        return self._make_decision(
            telemetry,
            "stop",
            "gray_zone_default_stop",
            f"Round {r} landed in the mid-band gray zone with a clean leader; defaulting to stop.",
            shadow=shadow,
        )


def evaluate_shadow_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize hypothetical early-stop accuracy on a saved multi-round trace for calibration."""
    candidates = trace.get("candidates") or []
    decisions = trace.get("round_decisions") or []
    comparisons = trace.get("comparisons") or []
    actual_winner = trace.get("winner")

    by_id = {c["id"]: c for c in candidates if isinstance(c, Mapping) and "id" in c}
    actual_rounds = max((int(c.get("round", 0)) for c in candidates if isinstance(c, Mapping)), default=0)
    if decisions:
        actual_rounds = max(actual_rounds, max(int(d.get("round", 0)) for d in decisions))
    actual_winner_round = by_id[actual_winner].get("round") if actual_winner in by_id else None

    first_stop = next((d for d in decisions if d.get("action") == "stop"), None)
    if first_stop is not None:
        shadow_stop_round = int(first_stop["round"])
        shadow_stop_reason = str(first_stop.get("reason_code", ""))
        shadow_winner = (first_stop.get("telemetry") or {}).get("winner_id")
    else:
        shadow_stop_round = actual_rounds
        shadow_stop_reason = "never_stopped"
        shadow_winner = actual_winner

    missed_h2h_margin: float | None = None
    if shadow_winner is not None and actual_winner is not None and shadow_winner != actual_winner:
        for comp in comparisons:
            a_id, b_id = comp.get("first"), comp.get("second")
            margin = comp.get("margin")
            if margin is None:
                continue
            if a_id == actual_winner and b_id == shadow_winner:
                missed_h2h_margin = round(float(margin), 4)
                break
            if a_id == shadow_winner and b_id == actual_winner:
                missed_h2h_margin = round(-float(margin), 4)
                break

    return {
        "actual_rounds": actual_rounds,
        "actual_winner": actual_winner,
        "actual_winner_round": actual_winner_round,
        "shadow_stop_round": shadow_stop_round,
        "shadow_stop_reason": shadow_stop_reason,
        "shadow_winner": shadow_winner,
        "winner_matched": shadow_winner == actual_winner,
        "rounds_saved": max(0, actual_rounds - shadow_stop_round),
        "missed_h2h_margin": missed_h2h_margin,
    }
