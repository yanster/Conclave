"""Compare generation modes on fixed numerical decision problems using the same model."""

import argparse
from dataclasses import asdict
from decimal import Decimal
import json
import re
import statistics
import sys

# Expected values are only read after solve() returns. Keep the instructions
# separate from the answers so a result is independently checkable.
CASES = {
    "capacity": (
        "Orders can be outsourced for $31 each, or produced internally for $19 each "
        "after a fixed setup charge of $923. Demand is a whole number. What is the "
        "smallest demand for which in-house production is strictly cheaper?", "77"),
    "information": (
        "Demand at a location is equally likely to be high or low. You must choose one "
        "of two plans before learning its demand. Plan X earns 180 "
        "under high demand and -60 under low demand. Plan Y earns 40 in either state. "
        "What is the maximum a risk-neutral planner should pay for perfect demand "
        "information for that location?", "50"),
    "minimax": (
        "Three feasible strategies have payoffs across the same three scenarios. "
        "A: (12, 1, 8). B: (8, 8, 6). C: (4, 10, 9). Under minimax regret, "
        "what is the maximum regret of the strategy you would choose?", "4"),
    "contingency": (
        "A repair service can inspect either of two failed components first. Exactly one "
        "is defective. A is defective with probability 0.7 and costs 8 to inspect. "
        "B costs 3 to inspect. A regulation requires the defective part itself be "
        "inspected even if its identity can be inferred. Stop when it is found. "
        "What is the lowest expected inspection cost?", "8.6"),
    "pilot": (
        "A launch earns 180 in high demand and loses 80 in low demand. High demand has "
        "prior probability 40%. A pilot costs 15. Its signal is positive with probability "
        "80% in high demand and 20% in low demand. Declining earns zero. Identify the "
        "best contingent action and the break-even fee. What is the expected net payoff "
        "of the best policy at the quoted fee?", "33"),
}
FINAL = re.compile(r"Final value:\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)


def final_value(text):
    lines = text.rstrip().splitlines()
    if not lines:
        return None
    # Formatting is immaterial to numerical correctness. Only grade the last
    # line, so intermediate calculations cannot accidentally pass a case.
    line = lines[-1].replace("**", "").replace("`", "").strip()
    line = re.sub(r"^#{1,6}\s+", "", line)
    match = FINAL.fullmatch(line)
    return Decimal(match[1]) if match else None


def main():
    from .solver import DEFAULT_MODEL, Options, Solver

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--cache-dir", default=".swarm-cache")
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument(
        "--mode",
        choices=["direct", "latent", "mismatched-latent", "no-latent", "best-of"],
        action="append",
    )
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--swarms", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--latent-framing", choices=["auto", "think", "user"], default="auto")
    parser.add_argument("--latent-topology", choices=["parallel", "hybrid-relay", "relay"], default="parallel")
    parser.add_argument("--latent-only-kv", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--latent-early-stop", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--latent-dedup-cosine", type=float, default=None)
    args = parser.parse_args()
    solver = Solver(args.model, args.cache_dir, backend=args.backend, micro_batch_size=args.micro_batch)
    mode_means = {}
    for mode in args.mode or ["direct", "latent", "mismatched-latent", "best-of"]:
        opts = Options(
            **{
                k: getattr(args, k)
                for k in (
                    "agents",
                    "keep",
                    "steps",
                    "rounds",
                    "swarms",
                    "max_tokens",
                    "seed",
                    "latent_framing",
                    "latent_topology",
                    "latent_only_kv",
                    "latent_early_stop",
                    "latent_dedup_cosine",
                )
            },
            mode=mode,
        )
        scores = []
        for name in args.case or CASES:
            question, expected = CASES[name]
            problem = question + "\nGive a short justification. End with a plain line 'Final value: NUMBER'."
            result = solver.solve(problem, opts)
            correct = final_value(result.answer) == Decimal(expected)
            scores.append(correct)
            print(json.dumps({"case": name, "correct": correct, "expected": expected,
                              **asdict(result)}), flush=True)
        mean_acc = statistics.mean(scores)
        mode_means[mode] = mean_acc
        print(f"{mode} exact answers: {sum(scores)}/{len(scores)} ({mean_acc:.0%})", file=sys.stderr)
    if "latent" in mode_means and "mismatched-latent" in mode_means:
        delta = mode_means["latent"] - mode_means["mismatched-latent"]
        print(
            f"Causal pairing delta (latent - mismatched-latent): {delta:+.1%}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
