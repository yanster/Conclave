import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from .external_review import resolve_gemini_api_key, resolve_local_judge_url
from .solver import Options, Solver
from .writing import WritingBrief


def _parse_rounds(value: str):
    cleaned = str(value).strip().lower()
    if cleaned == "auto":
        return "auto"
    try:
        parsed = int(cleaned)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("rounds must be a positive integer or 'auto'") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("rounds must be positive")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Conclave: write for a specific audience or solve a decision problem with local latent swarms."
    )
    parser.add_argument("problem", nargs="?", help="problem or topic text (or pipe it to stdin)")
    parser.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto",
                        help="model runtime backend (default: auto-detect CUDA vs MLX)")
    parser.add_argument("--model", default=None, help="local checkpoint directory or HuggingFace Hub ID")
    parser.add_argument("--cache-dir", default=".swarm-cache", help="directory for the fitted alignment")
    parser.add_argument("--micro-batch", type=int, default=4, help="GPU microbatch size for latent agents (torch backend)")
    parser.add_argument("--trace", type=Path, help="save candidates, comparisons, timing and configuration as JSON")
    parser.add_argument("--format", type=str.strip, default="decision",
                        help="writing format, e.g. essay, memo or letter; 'decision' runs the decision solver")
    parser.add_argument("--words", type=int, help="target manuscript body length")
    parser.add_argument("--audience", help="reader or decision maker")
    parser.add_argument("--style", help="writing style or voice")
    parser.add_argument("--context", help="public background, source material or constraints for the piece")
    parser.add_argument("--confidential-context", default="", help="private notes never sent to external web queries")
    parser.add_argument("--research", action="store_true", help="enable planned upfront and between-rounds public web research")
    parser.add_argument("--no-upfront-research", dest="upfront_research", action="store_false", default=True,
                        help="skip Round 0 upfront research and run between-rounds claim checks only")
    parser.add_argument("--research-llm", choices=["auto", "gemini", "local", "judge"], default="auto",
                        help="model for web research link checking, HTML extraction, and verification: auto (Gemini if API key set, else local), gemini, local, or judge")
    parser.add_argument("--research-model", default=None,
                        help="optional model ID override for --research-llm gemini or judge")
    parser.add_argument("--searxng-url", default=None, help="base URL of SearXNG instance for web research (empty string disables SearXNG)")
    defaults = Options()
    for key in ("agents", "keep", "steps", "swarms", "seed"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=getattr(defaults, key))
    parser.add_argument("--rounds", type=_parse_rounds, default=None,
                        help="fixed number of rounds or 'auto' for adaptive stopping (default: 2)")
    parser.add_argument("--min-rounds", type=int, default=None,
                        help="minimum rounds when using adaptive stopping")
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="maximum rounds when using adaptive stopping")
    parser.add_argument("--time-budget", dest="time_budget_s", type=float, default=None,
                        help="optional wall-clock time budget in seconds for adaptive stopping")
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--max-tokens", type=int, help="override the per-draft output token limit")
    parser.add_argument("--review-steps", type=int, default=0, help="latent steps per pairwise review order (default: 0 direct logit comparison)")
    parser.add_argument("--review-top-k", type=int, default=None, help="limit Round 2+ comparisons to top-K prior leaders + new drafts")
    parser.add_argument("--reviewer", choices=["auto", "judge", "local", "gemini"], default="auto",
                        help="pairwise review engine: auto (local CoT judge if configured, else local writer), judge, local, or gemini")
    parser.add_argument("--local-judge-url", default=None,
                        help="base URL of a local OpenAI-compatible CoT judge server (e.g. http://127.0.0.1:8768)")
    parser.add_argument("--review-model", default=None,
                        help="model ID for --reviewer judge or gemini")
    parser.add_argument("--no-review-feedback", dest="review_feedback", action="store_false", default=True,
                        help="disable routing prior-round review takeaways into revision rounds")
    parser.add_argument("--review-synthesis", dest="review_synthesis", action=argparse.BooleanOptionalAction, default=None,
                        help="synthesize local logit review takeaways between rounds (auto in multi-round local writing)")
    parser.add_argument(
        "--mode",
        choices=["latent", "mismatched-latent", "no-latent", "direct", "best-of"],
        default=defaults.mode,
    )
    parser.add_argument(
        "--latent-framing",
        choices=["auto", "think", "user"],
        default=defaults.latent_framing,
        help="latent rollout chat-turn framing: auto (assistant/[THINK] on Torch/Spark, user otherwise), think, or user",
    )
    parser.add_argument(
        "--latent-topology",
        choices=["parallel", "hybrid-relay", "relay"],
        default=defaults.latent_topology,
        help="intra-swarm latent topology: parallel, hybrid-relay (Plan->Critique->Refine on derive/challenge), or relay",
    )
    parser.add_argument(
        "--latent-only-kv",
        action=argparse.BooleanOptionalAction,
        default=defaults.latent_only_kv,
        help="slice agent KV blocks to continuous latent steps only (default: auto-enabled on Torch/Spark)",
    )
    parser.add_argument(
        "--latent-early-stop",
        action=argparse.BooleanOptionalAction,
        default=defaults.latent_early_stop,
        help="halt latent steps early on cosine-drift plateau or low simplex entropy (default: auto-enabled on Torch/Spark)",
    )
    parser.add_argument(
        "--latent-dedup-cosine",
        type=float,
        default=defaults.latent_dedup_cosine,
        help="drop consecutive latent KV steps with cosine similarity >= threshold (0 disables; default: 0.985 on Torch/Spark)",
    )
    args = parser.parse_args(argv)
    if args.searxng_url is not None:
        os.environ["CONCLAVE_SEARXNG_URL"] = args.searxng_url
    if args.local_judge_url is not None:
        os.environ["CONCLAVE_LOCAL_JUDGE_URL"] = args.local_judge_url
    if args.reviewer == "auto":
        args.reviewer = "judge" if resolve_local_judge_url() else "local"
    if args.research_llm == "auto":
        args.research_llm = "gemini" if (args.research and resolve_gemini_api_key()) else "local"
    problem = args.problem
    if problem is None:
        if sys.stdin.isatty():
            parser.error("supply the problem as an argument or pipe it to stdin")
        problem = sys.stdin.read()
    if not problem.strip():
        parser.error("the problem must contain text")
    try:
        assignment = None
        if args.format.casefold() != "decision":
            assignment = WritingBrief(
                problem,
                args.words if args.words is not None else 500,
                args.audience if args.audience is not None else "General readers",
                args.style if args.style is not None else "Clear and direct",
                args.format,
                args.context or "",
                args.confidential_context or "",
            )
        elif any(value is not None for value in (args.words, args.audience, args.style, args.context)):
            parser.error("specify a writing format with --format when using writing options")
        if args.rounds == "auto":
            args.round_policy = "adaptive"
            args.rounds = defaults.rounds
        elif args.rounds is None:
            if any(v is not None for v in (args.min_rounds, args.max_rounds, args.time_budget_s)):
                args.round_policy = "adaptive"
            else:
                args.round_policy = "fixed"
            args.rounds = defaults.rounds
        else:
            args.round_policy = "fixed"
        if args.max_tokens is None:
            args.max_tokens = assignment.generation_budget if assignment else defaults.max_tokens
        multi_round_possible = (
            (args.round_policy == "adaptive" and (args.max_rounds is None or args.max_rounds > 1))
            or args.rounds > 1
        )
        if args.review_synthesis is None:
            args.review_synthesis = bool(
                assignment is not None
                and multi_round_possible
                and args.reviewer == "local"
                and args.mode in ("latent", "mismatched-latent", "no-latent")
            )
        opts = Options(
            **{key: getattr(args, key) for key in asdict(defaults) if hasattr(args, key)}
        )
        solver = Solver(
            args.model,
            args.cache_dir,
            backend=args.backend,
            micro_batch_size=args.micro_batch,
        )
        result = solver.solve(assignment or problem, opts)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"conclave: {error}\n")
    if args.trace:
        args.trace.write_text(json.dumps({"problem": problem, **asdict(result)}, indent=2) + "\n")
    winner = next(c for c in result.candidates if c.id == result.winner)
    if winner.hit_limit:
        print("Answer reached --max-tokens. Increase the limit for a complete answer.", file=sys.stderr)
    if assignment and assignment.length_penalty(winner.body_words):
        print(f"Draft contains {winner.body_words} body words for a target of {assignment.target_words}.", file=sys.stderr)
    print(result.answer)


if __name__ == "__main__":
    main()
