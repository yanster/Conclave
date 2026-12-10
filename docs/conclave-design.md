# Conclave: Architecture & Research Foundations

**Related Docs:** [README](../README.md) · [Research Agent Architecture](research-agent-design.md)

Conclave is a local multi-agent writing studio and latent reasoning engine. Given a writing brief (topic, format, audience, style, target length, optional public and confidential context) or a quantitative decision problem, it explores multiple distinct reasoning trajectories in continuous latent space, drafts competing candidates across iterative rounds, optionally verifies material public claims, and selects the strongest result via order-debiased pairwise review.

This document describes the system architecture, the algorithms implemented across `swarm_reason/`, and the research ideas that underlie them.

---

## 1. Design Philosophy

Single-pass autoregressive decoding commits to a framing, structure, and argument on the first few tokens. Standard chain-of-thought prompting explores more compute, but remains bottlenecked by discrete token sampling and single-trajectory anchoring.

Conclave addresses this with four core design choices:

1. **Think before speaking, in latent space:** Multiple agents diverge silently in continuous hidden-state space without emitting intermediate tokens, retaining geometrically diverse internal trajectories before a single writer decodes prose.
2. **Compete rather than overwrite:** Across rounds, distinct swarms develop, challenge, synthesize, and re-explore from scratch. An earlier draft remains eligible to win if later revisions fail to beat it in head-to-head review.
3. **Separate generation from evaluation:** Candidates are judged pairwise in both reading orders `(A, B)` and `(B, A)` so positional preference cancels out. When an external cloud reviewer or public web search is enabled, private author notes remain strictly isolated on the local machine.
4. **Inspectable editorial provenance:** Every run records an auditable trace — candidate lineage, retained vs. pruned latent trajectories, pairwise margins, round-boundary telemetry, and verified evidence passages linked to the exact text they support.

---

## 2. End-to-End Pipeline

```mermaid
flowchart TB
    BRIEF["Writing Brief / Decision Problem (writing.py, decision.py)"] --> PREFILL["Shared Prefix Encoding (Once per Snapshot)"]
    PREFILL --> UPFRONT{"Optional Upfront Web Research (research/)"}
    UPFRONT --> ROUND

    subgraph ROUND["Iterative Search Round (solver.py)"]
        direction TB
        SWARMS["4 Specialized Swarms: derive · challenge · synthesize · explore"]
        LATENT["Continuous Latent Stepping (Eq. 2) — T steps, no token sampler"]
        FPS["Centered Cosine Farthest-Point Selection (Eq. 4) — keep k of N"]
        ROPE["Rotary KV-Cache Relocation (Eqs. 5–6) — shift keys by dest - origin"]
        DECODE["Writer Draft Decoding — complete candidate + arithmetic/citation audit"]
        SWARMS --> LATENT --> FPS --> ROPE --> DECODE
    end

    ROUND --> REVIEW["Order-Debiased Pairwise Review: (A, B) and (B, A) via Local Logits / Local CoT Judge / Gemini"]
    REVIEW --> POLICY{"Adaptive Round Policy (round_policy.py)"}
    POLICY -->|"Continue"| FEEDBACK["Review Feedback Digest (review_feedback.py) + Optional Follow-up Research"]
    FEEDBACK --> ROUND
    POLICY -->|"Stop"| FINAL["Lexicographic Ranking -> Selected Manuscript & Full Trace"]
```

---

## 3. Underlying Research & Core Algorithms

### 3.1 Continuous Latent Reasoning (SwarmEvolve, [arXiv:2611.08483](https://arxiv.org/pdf/2611.08483))

Conclave's latent search directly implements **Equations 2 and 4–6** of SwarmEvolve, adapted for open-ended long-form writing and quantitative decision analysis.

#### Output-to-Input Ridge Alignment (Equation 2)
During standard autoregressive inference, the transformer's final hidden state $h_t \in \mathbb{R}^d$ lives in the *output* space read by the language-model head $E_{\text{out}} \in \mathbb{R}^{V \times d}$, whereas feeding a vector back into the transformer requires the *input* embedding space spanned by $E_{\text{in}} \in \mathbb{R}^{V \times d}$.

To map hidden states directly back into the input embedding manifold without discretizing to a token, Conclave solves a ridge-regularized least-squares problem across the full vocabulary $V$ (computed in memory-bounded chunks of 1,024 rows in FP32, dequantizing quantized weights on the fly):

$$W = \left(E_{\text{out}}^\top E_{\text{out}} + \rho I\right)^{-1} E_{\text{out}}^\top E_{\text{in}}, \qquad \rho = 10^{-3}$$

Along with $W$, Conclave computes the mean Euclidean norm of the input embeddings:

$$\bar{r} = \frac{1}{V} \sum_{v=1}^{V} \| (E_{\text{in}})_v \|_2$$

At each latent step, the next continuous input embedding is computed by projecting and rescaling to the input-embedding hypersphere:

$$\tilde{e}_{t+1} = \bar{r} \cdot \frac{h_t W}{\max(\|h_t W\|_2, 10^{-12})}$$

- **Implementation:** [`Alignment` in `swarm_reason/latent.py`](../swarm_reason/latent.py) (MLX) and [`TorchAligner` in `swarm_reason/torch_backend.py`](../swarm_reason/torch_backend.py) (PyTorch).
- **Caching:** The fitted `(W, norm)` tensors are atomically cached as `.safetensors` under `.swarm-cache/`, keyed by a SHA-256 fingerprint of `config.json` and the checkpoint's weight file sizes and modification timestamps.

#### In-Manifold Vocabulary-Simplex Alignment (Untied Sparse MoE Checkpoints)
On untied Mixture-of-Experts checkpoints (such as `Mistral-Small-4-119B`), unconstrained linear ridge projections can push continuous inputs slightly off the model's trained embedding manifold, perturbing MoE expert routing. For MoE and untied PyTorch checkpoints, `TorchBackend` automatically selects [`VocabSimplexAligner`](../swarm_reason/torch_backend.py):
1. Project $h_t$ through `lm_head`, masking EOS, BOS/PAD, and thinking-boundary tokens (`[THINK]`, `[/THINK]`, `<think>`, `</think>`).
2. Take the top-$K$ logits ($K = 32$) scaled by temperature $T = 0.7$ and compute the softmax distribution $p_t$.
3. Return the convex combination $\tilde{e}_{t+1} = \sum_{j=1}^{K} p_{t,j} (E_{\text{in}})_{v_j}$ alongside its normalized entropy $H(p_t) / \log K \in [0, 1]$ at zero extra forward-pass cost.

Because every latent vector is a convex combination of real token embeddings, MoE router entropy and active-expert diversity remain stable across deep rollouts (verified via `check_latent_health`).

#### Assistant / Thinking-Manifold Framing, Sequential Relays & Early Halting
Each agent in a swarm receives the shared brief KV prefix (and, in revision rounds, at most one parent draft) plus a distinct editorial focus prompt from `writing.FOCUSES` (e.g., structural alternatives, reader-centric gap detection, fact-vs-assumption audit, concrete detail, counter-perspective, voice/pacing, ending alignment).

Conclave supports four latent-execution controls (resolved automatically to Spark-optimized defaults on `TorchBackend` and configurable via CLI flags or `Options`):

1. **Assistant / Thinking-Turn Framing (`--latent-framing auto|think|user`):** On `TorchBackend` (`auto` → `think`), Conclave closes the user prompt with the checkpoint's assistant thinking opener (e.g. `[/INST][THINK]` on Mistral-4 or `<|im_start|>assistant\n<think>\n` on Qwen3) before latent stepping so continuous projections sample the assistant's trained reasoning distribution rather than user-turn continuations. Boundary tokens are stripped during block extraction so they never leak into the writer's decode prefix.
2. **Sequential Latent Relays (`--latent-topology parallel|hybrid-relay|relay`):** While `parallel` runs $N$ independent agents per swarm, `hybrid-relay` runs `derive` and `challenge` as 3-stage sequential latent relays (`Plan → Critique → Refine`, or `Audit → Counter → Repair` when `challenge` revises a parent draft) on a single contiguous growing KV cache — eliminating inter-stage RoPE rotation and batching across relay swarms in `reason_relay_batch` while keeping `synthesize` and `explore` parallel for breadth.
3. **Latent-Only KV Slicing & Step Deduplication (`--latent-only-kv`, `--latent-dedup-cosine`):** On CUDA/Spark (`latent_only_kv=True`, `dedup_cosine=0.985` by default), extracted agent blocks retain only continuous latent KV positions (dropping repeated focus-prompt headers and thinking boundary tokens) and prune consecutive latent steps whose hidden-state cosine similarity meets or exceeds the threshold, applying exact RoPE deltas so the compacted block remains rotary-contiguous. This preserves KV headroom under the `8 GiB` batched decode cap.
4. **Simplex-Entropy & Cosine-Drift Early Halting (`--latent-early-stop`):** After `latent_min_steps` (default `4`), an agent halts early if consecutive cosine drift $1 - \hat{h}_t^\top \hat{h}_{t-1} < 0.015$ or normalized top-$K$ simplex entropy drops below `0.15` for two consecutive steps, trimming wasted steps on straightforward briefs while preventing representation collapse. Actual executed steps are tracked per trace in `Result.latent_agent_steps`.

#### Centered Cosine Farthest-Point Selection (Equation 4)
After $T$ latent steps, each agent $i \in \{1, \dots, N\}$ is represented by its mean latent vector $\mu_i \in \mathbb{R}^d$. To keep the $k$ most complementary trajectories (default `keep=3` of `agents=4`) while discarding redundant collapses:

1. Compute the swarm centroid $\bar{\mu} = \frac{1}{N}\sum_{i=1}^N \mu_i$ and mean-center every agent vector: $c_i = \mu_i - \bar{\mu}$.
2. Normalize to unit vectors $\hat{c}_i = c_i / \max(\|c_i\|_2, 10^{-12})$ and form the pairwise cosine distance matrix $D_{ij} = 1 - \hat{c}_i^\top \hat{c}_j$.
3. Seed the selected set $S$ with the agent closest to the centroid: $i_1 = \arg\min_i \|c_i\|_2$ (anchoring the writer in a coherent central trajectory).
4. Greedily add the remaining $k-1$ agents via farthest-point sampling:

$$i_m = \arg\max_{j \notin S} \min_{s \in S} D_{js}$$

- **Implementation:** [`diverse_traces` in `swarm_reason/backends.py`](../swarm_reason/backends.py).

#### Rotary KV-Cache Relocation (Equations 5–6)
A retained agent's KV-cache block was generated at starting position `origin` (immediately following its own prefix). When Conclave assembles the writer's prompt cache — concatenating `[shared_brief, parent_blocks..., retained_agent_blocks..., writer_instruction]` — each retained block moves to a new destination offset `dest`.

Under Rotary Position Embeddings (RoPE; Su et al., 2021), inner products depend only on relative positions. Because every token inside a contiguous block shifts by the exact same offset $\Delta = \text{dest} - \text{origin}$, the cached keys can be relocated without recomputing attention forward passes by rotating them by $\Delta$:

$$k' = R(\Delta)\, k$$

Conclave handles two distinct attention architectures:

- **Standard GQA / RoPE (Qwen3 on MLX):** Rotates the entire per-layer key tensor via a singleton-time-axis RoPE call (`rotate_keys` in [`swarm_reason/latent.py`](../swarm_reason/latent.py)). Values require no rotation.
- **Multi-Head Latent Attention / YaRN RoPE (Mistral-Small-4 on PyTorch CUDA):** In MLA (DeepSeek-V2 / Mistral-4), the KV cache stores a **compressed content latent** (`c_kv`) separately from the **decoupled rotary key** (`k_pe`). Applying RoPE to the compressed content tensor would corrupt semantics. Conclave's PyTorch backend keeps the content latent untouched and applies the YaRN-scaled rotary delta strictly to `k_pe`, verified by dedicated unit tests in [`tests/test_torch_backend.py`](../tests/test_torch_backend.py).

---

### 3.2 Multi-Swarm Evolutionary Search & Review Feedback

Each round executes four swarms (`writing.SWARMS`) with complementary roles:

| Swarm | Objective | Role in Search |
|---|---|---|
| `derive` | Develop / refine | Builds a complete initial draft (Round 1) or substantially elevates the leading parent (Round 2+). |
| `challenge` | Probe & repair | Attacks weak reasoning and unverified assumptions. Includes a cold agent given only the original brief so a flawed incumbent cannot anchor the entire group. |
| `synthesize` | Combine strengths | Merges compatible insights from the top two parents and standout donor ideas from lower-ranked drafts. |
| `explore` | Fresh perspective | Starts independently from the original brief and active evidence snapshot to escape local optima. |

#### Anti-Cloning & Between-Round Review Digests (`review_feedback.py`)
Naive multi-round prompting often causes revision swarms to copy the winning draft nearly verbatim with cosmetic tweaks. Conclave counters this in three ways:
1. **Structural Outlines (`parent_structural_outline`):** Supplies compact outlines alongside revision goals that explicitly prohibit surface copying.
2. **Clone Deduplication:** Near-duplicate candidates (e.g., high verbatim overlap with an existing draft) are filtered before pairwise review so compute is not wasted comparing clones.
3. **Structured Editorial Digests (`RoundReviewDigest`):** After each round's pairwise review, Conclave aggregates per-draft strengths (to protect), concrete weaknesses (to fix), split tradeoffs between close contenders, and donor ideas from non-winning drafts. When using the local logit reviewer in multi-round writing mode, an optional compact JSON synthesis pass (`LOCAL_SYNTHESIS_REQUEST`) distills these signals for the next round's revision swarms.

---

### 3.3 Order-Debiased Pairwise Review & Ranking

Autoregressive LLM judges display systematic position bias — often favoring whichever draft appears first (or second) regardless of quality (Zheng et al., 2023; Wang et al., 2023).

Conclave compares every distinct pair $(i, j)$ in **both** presentation orders:
- Forward read: `Candidate A = draft i`, `Candidate B = draft j` → score $s_{ij}$
- Reverse read: `Candidate A = draft j`, `Candidate B = draft i` → score $s_{ji}$

The combined preference margin for $i$ over $j$ is:

$$m_{ij} = \frac{s_{ij} - s_{ji}}{2}$$

Any constant additive order bias $b$ present in both reads cancels identically: $((s_{ij}^* + b) - (s_{ji}^* + b))/2 = (s_{ij}^* - s_{ji}^*)/2$.

#### Three Reviewer Modes
1. **Local Logit Reviewer (`reviewer="local"`):** Computes the log-odds difference $\log P(\text{"A"}) - \log P(\text{"B"})$ directly from the local writer model's next-token logits (optionally preceded by `--review-steps` continuous latent steps). Zero extra VRAM required.
2. **Local CoT Judge (`reviewer="judge"`):** Queries an OpenAI-compatible local server (`llama-server`, default `gemma-4-31b-qat`) with strict JSON schema output (`winner`, `strength` $\in [0, 4]$, `reason`, `loser_keeper`). `LocalJudgeManager` manages the server lazily — spawning it only when a run actually selects `reviewer="judge"` and shutting it down when switching reviewers or exiting Studio. Because it runs on-box, it can safely evaluate drafts containing confidential context.
3. **External Gemini Reviewer (`reviewer="gemini"`):** Evaluates pairs in parallel waves via the Gemini API (`gemini-4-neon`, configurable thinking level). Strictly receives `brief.render_public()` — confidential notes are never transmitted off-machine.

In Round 2+, `--review-top-k` bounds quadratic pairwise growth by comparing new drafts against each other and the top-$K$ prior leaders.

#### Lexicographic Candidate Ranking
Candidates are ranked by a deterministic hierarchy before accumulated pairwise margin breaks ties:
1. **Completion:** Drafts that terminated cleanly (EOS) outrank drafts that hit `--max-tokens`.
2. **Verification errors:** Fewer deterministic arithmetic errors or invalid `[E#]` citations.
3. **Soft length fidelity (writing mode):** Drafts whose body word count (excluding a leading `# Title` Markdown heading) falls within ±10% of `target_words` receive tier 0 (equal treatment); drafts further outside the band incur tiered penalties.
4. **Accumulated pairwise margin:** Sum of debiased margins across all comparisons.

---

### 3.4 Adaptive Round Stopping (`round_policy.py`)

Fixed round budgets waste compute on easy briefs and under-invest on contested ones. When `--rounds auto` (or Studio's `standard`/`thorough` presets) is active, `RoundBudget` inspects normalized round-boundary `RoundTelemetry` — leader margin gap, order-consistency rate, head-to-head incumbent gain, verification flags, length-band compliance, active evidence snapshot alignment, and elapsed wall-clock budget — to emit an auditable `RoundDecision` (`continue` or `stop` with an explicit reason code and advisory `NextRoundHints`).

---

### 3.5 Deterministic Quantitative Grounding (`decision.py`, `arithmetic.py`)

- **Finite Decision-Table Evaluator (`decision.py`):** For risk-neutral decision problems with states, priors, action payoffs, optional noisy signal likelihoods $P(y \mid s)$, and an observation fee, the model can transcribe the problem into a compact JSON table. Conclave deterministically validates dimensions, probability sums, and numeric provenance against the source prompt (allowing binary complements $1 - p$), then computes using exact rational arithmetic (`fractions.Fraction`):
  - Expected payoff of every unconditional action,
  - Posterior state distributions $P(s \mid y)$ and Bayes-optimal contingent policy per signal,
  - Expected Value of Sample Information (EVSI), net expected payoff after the fee, and the exact break-even observation fee.
  Computed results are injected back into the shared prompt so latent agents verify rather than guess arithmetic. Unsupported problems fall back transparently to pure latent search.
- **Explicit Arithmetic Checker (`arithmetic.py`):** Parses purely numeric equalities written in candidate answers via Python's `ast` module (never `eval()`), evaluating both sides in exact rational arithmetic with a small tolerance for ordinary decimal rounding. Contradictions are flagged in candidate metadata and routed as feedback into subsequent revision rounds.

---

### 3.6 Grounded Public Web Research (`swarm_reason/research/`)

When `--research` is enabled, Conclave runs a modular, SearXNG-first research subsystem designed to inject verified, balanced public evidence into the shared KV prefix without leaking noise or confidential data.

See **[Research Agent Architecture](research-agent-design.md)** for the full specification of:
- The **4-Gate Anti-Noise Funnel** (pre-fetch SERP triage, content-root/table/arXiv extraction with a hard relevance floor, 3-tier authority & paraphrase deduplication, and XML-fenced fail-closed verification),
- The **Privacy Firewall** (`ConfidentialityGuard` + Round-1 `DraftRedactor`) and **SSRF Guard** (blocking loopback/private/metadata IPs on all fetches and redirects),
- The **SQLite WAL Cache** (`.swarm-cache/research_cache.sqlite`) with negative TTLs and per-domain WAF cooldowns, and
- **Bounded 2-Wave Refinement** (`ONE_SIDED`, `UNDER_EVIDENCED`, `CONFLICTED`, `ALL_NOISE`) and post-draft citation attribution auditing.

---

## 4. Dual-Backend Hardware Architecture

Conclave isolates search, brief handling, research, feedback digests, and ranking inside `Solver` (`solver.py`), delegating tokenization, prefix caching, latent stepping, rotary KV relocation, decoding, and logit scoring behind a batch-first backend protocol (`backends.py`).

### Apple Silicon Backend (`latent.py`, `backends.py`)
- Built on **MLX** (`mlx-lm`) for unified-memory Apple silicon Macs.
- Supports dense Qwen3 checkpoints using standard RoPE (default `mlx-community/Qwen3-14B-4bit`; `mlx-community/Qwen3-0.6B-4bit` for rapid iteration).
- Uses `KVCache` / `ConcatenateKVCache` assembly with chunked FP32 alignment fitting.

### NVIDIA CUDA Backend (`torch_backend.py`, `packed_int4.py`, `triton_w4a16.py`, `eagle3.py`)
Designed for high-memory single-GPU and unified-memory NVIDIA systems (such as **DGX Spark GB10** with 128 GB unified memory) running large sparse MoE checkpoints like `cyankiwi/Mistral-Small-4-119B-2603-AWQ-4bit`:

- **Streaming Packed-INT4 Loader (`packed_int4.py`):** Loads `compressed-tensors` symmetric 4-bit weights packed 8-per-int32 directly onto GPU for both dense linear layers and 3D Mixture-of-Experts weights, skipping unused vision-tower shards in multimodal wrapper configs (`Mistral3Config` wrapping `Mistral4Config`).
- **Fused Triton W4A16 Kernels (`triton_w4a16.py`):** Eliminates intermediate BF16 dequantization buffers and host-device synchronizations using a Split-K W4A16 GEMV kernel for single-token decode (`M=1`) and tiled MoE kernels for micro-batched latent stepping (`M <= 16`).
- **EAGLE-3 & Prompt-Lookup Speculative Decoding (`eagle3.py`):** Pairs a 2-layer EAGLE-3 speculative draft head (sharing target embeddings and `lm_head`, with calibration gating) alongside a zero-cost n-gram `PromptLookupIndex` for fast revision decoding.
- **Spark Latent Defaults & Studio Preset:** `TorchBackend` auto-resolves assistant/`[THINK]` latent framing, latent-only KV slicing, consecutive-step cosine deduplication (`0.985`), and free simplex-entropy + cosine-drift early halting (`studio.py` also exposes a `spark` preset combining `steps=24` with `latent_topology="hybrid-relay"`).
- **Memory Co-Residency:** Automatically reserves headroom when a local CoT judge is configured alongside the CUDA backend (`set_per_process_memory_fraction`) and packs batched decodes under an `8 GiB` KV ceiling (`_pack_decode_chunks`).

---

## 5. Local Studio & Observability (`studio.py`, `web/`)

`conclave-studio` runs a zero-external-dependency Python `ThreadingHTTPServer` backed by a warm persistent worker process so repeated runs reuse the loaded model weights and alignment cache:

- **Swarm Room:** Live visualization of swarm topologies, retained vs. set-aside trajectories, streaming draft excerpts, writer-raised research questions, and search history.
- **Timeline & History Replay:** Every activity event is timestamped and persisted to `.conclave-runs/<run_id>.json`. Authors can scrub any past moment or revisit any pair read without regenerating tokens.
- **Pairwise Matrix:** Displays both reading orders per cell, combined margin, rationale (when using a CoT judge or Gemini), and full side-by-side draft comparison.
- **The Draft Arcade (`/play`):** A self-contained interactive browser game that teaches how trajectory routing, revision, and two-order pairwise voting work in Conclave.

---

## 6. Evaluation & Benchmarking Methodology

Conclave ships with a reproducible CLI benchmark harness (`swarm_reason/benchmark.py`) comparing five search modes under identical checkpoints, briefs, and per-draft output limits:

| Mode | Description |
|---|---|
| `direct` | Single-pass direct generation baseline. |
| `best-of` | Independent sampled drafts ranked by the same order-debiased pairwise reviewer. |
| `no-latent` | Multi-swarm evolutionary search without continuous latent stepping (ablation). |
| `mismatched-latent` | Causal pairing control: latent agents run on an unrelated decoy brief while the writer still receives the real brief, real parents, and decoy latent KV blocks — isolating semantic KV transfer (`latent - mismatched-latent`) from generic cache-perturbation effects. |
| `latent` | Full Conclave continuous latent search + trajectory selection / sequential relays + rotary KV transfer. |

For rigorous evaluation of open-ended writing quality:
1. Hold the checkpoint, brief, evidence snapshot, and wall-clock compute budget constant across modes.
2. Evaluate across held-out memos, essays, and technical posts with multiple random seeds.
3. Blind human or frontier evaluators to the generating mode and score factual accuracy, handling of counterarguments, structural clarity, voice consistency, length adherence, and citation grounding.

---

## 7. Research References

1. **SwarmEvolve (2026):** Continuous latent-space multi-agent reasoning, vocabulary ridge alignment (Eq. 2), centered cosine farthest-point trajectory selection (Eq. 4), and rotary KV-cache relocation (Eqs. 5–6). [arXiv:2611.08483](https://arxiv.org/pdf/2611.08483)
2. **RoFormer / RoPE (Su et al., 2021):** Rotary Position Embeddings enabling relative-offset key rotation without attention recomputation. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
3. **YaRN (Peng et al., 2023):** Context-window extension scaling for rotary embeddings used in long-context MLA checkpoints. [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)
4. **DeepSeek-V2 / Multi-Head Latent Attention (DeepSeek-AI, 2024):** Decoupled compressed KV latent and rotary key architecture informing Conclave's MLA cache relocation. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
5. **EAGLE-3 (Li et al., 2025):** Lightweight multi-layer feature-fusion speculative drafting adapted in `eagle3.py`. [arXiv:2503.01840](https://arxiv.org/abs/2503.01840)
6. **Position Bias in LLM-as-a-Judge (Zheng et al., 2023; Wang et al., 2023):** Motivation for bi-directional `(A, B)` / `(B, A)` pairwise scoring to cancel order effects. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) · [arXiv:2305.17926](https://arxiv.org/abs/2305.17926)
7. **Causal Auditing of Relayed KV Caches (Cheng et al., 2026):** Mismatched/decoy KV-cache controls separating generic cache-perturbation effects from true semantic pairing transfer in private-information regimes (`mismatched-latent` mode). [arXiv:2608.04893](https://arxiv.org/abs/2608.04893)
8. **Value of Information & Statistical Decision Theory (Raiffa & Schlaifer, 1961):** Bayesian contingent policies and break-even observation fees implemented in exact rational arithmetic in `decision.py`.
