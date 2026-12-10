# Conclave

**Conclave** is a local-first multi-agent writing studio and latent reasoning engine for essays, strategic memos, blog posts, manuscripts, and quantitative decision problems. It runs locally on **Apple silicon (MLX)** and **NVIDIA CUDA** (including unified-memory workstations such as DGX Spark).

Instead of generating a single draft in one forward pass, Conclave runs competing swarms of agents that think in **continuous latent space** (without intermediate token sampling), selects diverse reasoning trajectories by geometric distance, transfers their KV-cache states into a writer via rotary position relocation, and ranks competing manuscripts through **order-debiased pairwise editorial review** across multiple rounds.

---

## Key Capabilities

- **Local Writing Studio (`conclave-studio`)**: Browser UI with the **Swarm Room** live diagram, timeline scrubbing and **History** replay, interactive **Pairwise Editorial Review** matrix, side-by-side manuscript previews, **Saved manuscripts**, and **The Draft Arcade** (`/play`) interactive walkthrough.
- **Continuous Latent Multi-Agent Search**: Implements the latent-space reasoning mechanics of [SwarmEvolve (arXiv:2611.08483)](https://arxiv.org/pdf/2611.08483) — ridge-regressed output-to-input alignment, hidden-state stepping without vocabulary sampling, centered cosine farthest-point trajectory selection, and rotary KV-cache relocation.
- **Multi-Round Editorial Evolution**: Four specialized swarms per round (`derive`, `challenge`, `synthesize`, `explore`), anti-anchoring cold challenge agents, verbatim-clone suppression, structured between-round editorial feedback digests, and adaptive round stopping (`--rounds auto`).
- **Flexible Pairwise Review**: Compares every candidate pair in both presentation orders `(A, B)` and `(B, A)` to cancel positional bias, using your choice of:
  - **Local writer logit scoring** (default, zero extra memory footprint),
  - **On-demand local Chain-of-Thought judge** (`llama-server`, e.g. Gemma 4 31B, spawned lazily only when requested), or
  - **External Gemini API reviewer** (privacy-filtered to exclude confidential notes).
- **Grounded Public Web Research (`--research`)**: Optional SearXNG-backed research agent with a 4-gate anti-noise funnel, SSRF protection, confidential-data egress firewall, SQLite WAL caching, and bounded 2-wave evidence refinement.
- **Deterministic Quantitative Grounding**: Exact rational-arithmetic (`fractions.Fraction`) decision-table evaluation for Value-of-Information / contingent-policy problems and AST-based arithmetic checking on explicit equations.
- **Dual Hardware Backends**:
  - **Apple silicon (MLX)**: Dense Qwen3 checkpoints (default `mlx-community/Qwen3-14B-4bit`).
  - **NVIDIA CUDA (PyTorch)**: Streaming `compressed-tensors` INT4 loader, fused Triton W4A16 Split-K GEMV and MoE kernels, Multi-Head Latent Attention (MLA) YaRN RoPE KV relocation, and EAGLE-3 + n-gram prompt-lookup speculative decoding (targeting `cyankiwi/Mistral-Small-4-119B-2603-AWQ-4bit`).

---

## Quick Start

### Installation

Requires **Python 3.10+** (Python 3.12 recommended).

**Apple silicon (MLX):**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
```

**NVIDIA CUDA (PyTorch / DGX Spark):**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[torch]"
```

### Launch the Writing Studio

```sh
.venv/bin/conclave-studio
```

Open [http://127.0.0.1:8767](http://127.0.0.1:8767).

- **Write draft** launches a fresh run (with a new sampling seed) in the **Swarm room**, showing active swarms, retained vs. set-aside trajectories (solid vs. dashed paths), and each writer's developing manuscript.
- **Live** follows the active round and reviewer; **History** freezes the playhead so you can scrub the timeline or use the round-grouped **Jump to** picker while the run continues.
- **Editorial review** displays the pairwise matrix as reads arrive. Each cell shows both reading orders; select any pair to inspect excerpts or **Preview both drafts** side by side.
- **Public web research** enables upfront discovery searches, parallel source extraction, and between-round verification linked directly to passages in the draft.
- **Saved manuscripts** preserves previous runs and timelines in `.conclave-runs/`.
- Visit [http://127.0.0.1:8767/play](http://127.0.0.1:8767/play) for **The Draft Arcade**, an interactive browser simulation of one writing round.

Useful studio flags:

```sh
# Smaller test checkpoint for fast local iteration on Apple silicon
.venv/bin/conclave-studio --model mlx-community/Qwen3-0.6B-4bit --port 8767

# Expose on LAN and preload the model at startup
.venv/bin/conclave-studio --host 0.0.0.0 --preload
```

### Run from the Command Line

**Write from a brief:**

```sh
.venv/bin/conclave \
  "Explain why a familiar place feels different after dark." \
  --format "blog post" \
  --words 500 \
  --audience "General readers" \
  --style "Observational"
```

Pass `--context` for public background/source notes, `--confidential-context` for private notes that are never sent to external search or cloud reviewers, `--research` to enable public web verification, and `--trace run.json` to export the full search trace (candidates, parent lineage, retained agents, pairwise margins, token counts, timings, peak memory, and evidence snapshots).

**Solve a quantitative decision problem:**

```sh
.venv/bin/conclave \
  "A plant can buy a part for 31 dollars or make it for 19 dollars after a 923 dollar setup fee. At what integer order size should it switch? Justify the decision."
```

Longer prompts can also be piped via `stdin`. To run a lightweight smoke search:

```sh
.venv/bin/conclave "Summarize tradeoffs of local vs hosted inference." \
  --format "memo" --words 250 --model mlx-community/Qwen3-0.6B-4bit \
  --swarms 2 --rounds 1 --steps 4 --agents 2 --keep 2
```

---

## Configuration & Environment Variables

| Variable | Purpose |
|---|---|
| `CONCLAVE_SEARXNG_URL` / `SEARXNG_URL` | Base URL of a SearXNG instance for `--research` (empty string disables SearXNG). |
| `CONCLAVE_LOCAL_JUDGE_URL` | Base URL of a local OpenAI-compatible CoT judge server (e.g. `http://127.0.0.1:8768`). |
| `CONCLAVE_LOCAL_JUDGE_MODEL` | Model alias for the local CoT judge (default `gemma-4-31b-qat`). |
| `CONCLAVE_LOCAL_JUDGE_MODEL_PATH` | GGUF path for lazy on-demand `llama-server` spawning (only started when `--reviewer judge` is used). |
| `CONCLAVE_LOCAL_JUDGE_BIN` | Path to the `llama-server` binary for on-demand judge spawning. |
| `CONCLAVE_LOCAL_JUDGE_PARALLEL` | Parallel review slots for the local CoT judge (default `2`). |
| `CONCLAVE_GEMINI_API_KEY` / `GEMINI_API_KEY` | API key for `--reviewer gemini` or `--research-llm gemini`. |
| `CONCLAVE_GEMINI_REVIEW_MODEL` | Model ID for Gemini review/research (default `gemini-4-neon`). |
| `CONCLAVE_GEMINI_THINKING_LEVEL` | Thinking budget for Gemini pairwise review (`low`, `medium`, `high`, `xhigh`; default `low`). |

Most flags can also be supplied directly on the CLI (run `.venv/bin/conclave --help` or `.venv/bin/conclave-studio --help`).

---

## Underlying Research & How It Works

Conclave synthesizes several lines of inference-time reasoning and evaluation research into one cohesive local system. For full mathematical details, architecture diagrams, and design rationale, see:

- **[Conclave Architecture & Research Foundations (`docs/conclave-design.md`)](docs/conclave-design.md)**
- **[Research Agent Architecture (`docs/research-agent-design.md`)](docs/research-agent-design.md)**

### 1. Continuous Latent Reasoning ([SwarmEvolve, arXiv:2611.08483](https://arxiv.org/pdf/2611.08483))

Conclave implements Equations 2 and 4–6 of SwarmEvolve directly on top of local transformer backbones:

1. **Output-to-Input Ridge Alignment (Eq. 2):** Before the first latent run on a checkpoint, Conclave fits a ridge-regularized linear map $W = (E_{\text{out}}^\top E_{\text{out}} + \rho I)^{-1} E_{\text{out}}^\top E_{\text{in}}$ ($\rho = 10^{-3}$) across the vocabulary in chunks, along with the mean input embedding norm $\bar{r}$. The alignment is cached per checkpoint SHA-256 fingerprint under `.swarm-cache/`.
2. **Continuous Hidden-State Stepping:** Each agent in a swarm receives a distinct editorial focus and steps the transformer backbone for $T$ continuous iterations (default 8). At every step, the final hidden state is projected by $W$, unit-normalized, rescaled to $\bar{r}$, and fed directly back into the model's KV cache — with no vocabulary head or token sampler in the loop.
3. **Centered Cosine Farthest-Point Selection (Eq. 4):** Each agent trajectory is summarized by its mean latent representation. Conclave mean-centers all agent vectors in the swarm, seeds with the trajectory closest to the swarm centroid, and greedily selects the remaining $k-1$ trajectories (default 3 of 4) that maximize minimum cosine distance — ensuring diverse internal reasoning paths without redundant collapse.
4. **Rotary KV-Cache Relocation (Eqs. 5–6):** Retained focus-and-latent KV blocks are stitched directly after the shared brief and parent blocks. Because moving a cached block changes its token positions by a uniform shift $\Delta = \text{dest} - \text{origin}$, Conclave rotates cached keys in place by $\Delta$:
   - On **Qwen3 (MLX)**, standard RoPE rotates the full key tensor.
   - On **Mistral-Small-4 (PyTorch CUDA)**, which uses Multi-Head Latent Attention (MLA), Conclave leaves the compressed content tensor intact and rotates only the decoupled rotary key component under YaRN RoPE.

### 2. Multi-Swarm Evolutionary Search & Review Feedback

Each round runs four swarms with complementary strategic objectives:

- **`derive`**: Develops or substantially elevates the leading draft.
- **`challenge`**: Critically probes weak reasoning and assumptions (including a cold agent that sees only the original brief so a flawed parent cannot anchor the entire group).
- **`synthesize`**: Combines compatible strengths and donor ideas from top parents into a unified draft.
- **`explore`**: Starts fresh from the original brief and evidence to preserve global exploration.

Between rounds, Conclave extracts a structured `RoundReviewDigest` (leader strengths to protect, concrete weaknesses to repair, split tradeoffs, and standout donor ideas from lower-ranked drafts), prevents near-verbatim copying via structural outlines and clone filtering, and uses an **adaptive round policy** (`round_policy.py`) to stop early when a draft wins decisively or continue when the top contenders remain close.

### 3. Order-Debiased Pairwise Editorial Review

LLM evaluators exhibit strong first-position bias when comparing two candidates. Conclave evaluates every distinct candidate pair $(i, j)$ in **both** presentation orders — $(i, j)$ and $(j, i)$ — and combines the scores via $m_{ij} = (s_{ij} - s_{ji}) / 2$, cancelling constant positional bias.

Final ranking applies a principled hierarchy:
1. Completed drafts (reached EOS) before truncated drafts.
2. Fewest deterministic verification flags (arithmetic contradictions or invalid citations).
3. Soft body-length fidelity (drafts within ±10% of the target body word count, excluding a leading Markdown title, are treated equally).
4. Highest accumulated order-debiased pairwise margin.

### 4. Deterministic Quantitative & Public Evidence Grounding

- **Decision Tables (`decision.py`):** For risk-neutral decision problems with an optional noisy observation or pilot, Conclave can transcribe states, prior probabilities, action payoffs, signal likelihoods, and observation fee into a finite decision table. A deterministic verifier checks dimensions, probability normalization, and source-number provenance, then solves for the best unconditional action, Bayes-optimal contingent policy, expected net payoff, and exact break-even observation fee using arbitrary-precision rational arithmetic (`fractions.Fraction`).
- **Arithmetic Verification (`arithmetic.py`):** Parses explicit numeric equalities via Python's AST without executing model code, feeding verified contradictions back into revision rounds.
- **Public Web Research (`research/`):** Runs a deterministic 4-gate anti-noise funnel (SearXNG SERP triage → content-root/table/arXiv extraction with hard relevance floor → authority & paraphrase deduplication → fail-closed XML-fenced verification) protected by a mandatory confidentiality egress guard and SSRF IP/redirect validator.

---

## Repository Structure

```text
swarm_reason/
├── cli.py                 # `conclave` CLI entry point
├── studio.py              # `conclave-studio` local/LAN HTTP server & run history
├── solver.py              # Multi-round latent search, drafting, research & review orchestration
├── latent.py              # MLX ridge alignment (Eq. 2) & RoPE KV-cache relocation (Eqs. 5–6)
├── backends.py            # Unified backend protocol, farthest-point selection (Eq. 4), ReviewScores
├── torch_backend.py       # PyTorch/CUDA backend (MLA YaRN RoPE, batched latent/decode/review)
├── packed_int4.py         # Streaming compressed-tensors INT4 loader (dense & 3D MoE)
├── triton_w4a16.py        # Fused Triton W4A16 Split-K GEMV & tiled MoE CUDA kernels
├── eagle3.py              # EAGLE-3 2-layer speculative drafter & n-gram prompt-lookup index
├── writing.py             # Writing briefs, editorial objectives, soft length scoring
├── review_feedback.py     # Between-round editorial digest aggregation & local synthesis
├── round_policy.py        # Adaptive round stopping & round-boundary telemetry
├── external_review.py     # On-demand local CoT judge (llama-server) & Gemini pairwise reviewer
├── decision.py            # Exact rational-arithmetic finite decision-table evaluator
├── arithmetic.py          # AST-based explicit numerical equality checker
├── benchmark.py           # Direct vs. best-of vs. no-latent vs. latent benchmark harness
├── research/              # Modular SearXNG + 4-gate anti-noise public web research package
│   ├── types.py           # Immutable claim, hit, record, snapshot, and budget types
│   ├── searxng.py         # JSON-first SearXNG client, SSRF-safe fetcher, SQLite WAL cache
│   ├── extract.py         # Gates 1–3: SERP triage, content-root extraction, dedup/clustering
│   ├── verify.py          # Privacy firewall, ResearchLLM adapters, Gate 4 fail-closed verifier
│   ├── agent.py           # Bounded 2-wave ResearchAgent & KV-budgeted dossier renderer
│   └── activity.py        # Swarm Room research event formatting
└── web/                   # Studio, Swarm Room, Pairwise Review & Draft Arcade frontend assets
docs/
├── conclave-design.md     # Full architecture, mathematical foundations & research references
└── research-agent-design.md # Public web research agent architecture & anti-noise funnel
tests/                     # Unit tests covering latent ops, research, review, policy & backends
```

---

## Testing & Benchmarking

Run the unit test suite:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Run the benchmark harness comparing `direct`, `best-of`, `no-latent`, and `latent` search on matched checkpoints and output budgets:

```sh
.venv/bin/python -m swarm_reason.benchmark --case minimax --rounds 1 --swarms 2 > results.jsonl
```

The benchmark records elapsed wall-clock time, decoded tokens, latent steps, and pairwise selection outcomes so compute-normalized comparisons are transparent.

---

## References & License

- **SwarmEvolve:** Latent-space alignment, centered cosine farthest-point trajectory selection, and rotary KV-cache transfer implement Equations 2 and 4–6 of [arXiv:2611.08483](https://arxiv.org/pdf/2611.08483).
- Released under the [MIT License](LICENSE).
