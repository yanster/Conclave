"""Batch-first model backend protocol, diversity selection, and MLX/Torch factories."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import platform
from typing import Any, Callable, Protocol, Sequence

import numpy as np


class RunCancelled(Exception):
    """Raised cooperatively when the user stops a run without tearing down the warm model."""


class DraftPreview:
    """Publish changes to the decoded writer output at token checkpoints."""

    def __init__(self, tokenizer, notify):
        self.tokenizer = tokenizer
        self.notify = notify
        self.count = 0
        self.finished = False

    def update(self, tokens, *, finished=False):
        if self.finished or (not finished and self.count and len(tokens) - self.count < 24):
            return
        self.count = len(tokens)
        self.finished = finished
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        self.notify(text, finished)


ReviewObserver = Callable[[int, int, list[float] | None], None]


def pair_observer(observer, pair_index):
    """Translate the two reads of a single pair into round-wide read indices."""
    if observer is None:
        return None
    return lambda start, count, margins: observer(2 * pair_index + start, count, margins)


class ReviewScores:
    """Combine forward/reverse scores, publishing each actual batch boundary."""

    def __init__(self, observer: ReviewObserver | None = None):
        self.observer = observer
        self.raw = []
        self.margins = []

    def begin(self, count):
        if self.observer:
            self.observer(len(self.raw), count, None)

    def finish(self, scores):
        start = len(self.raw)
        self.raw.extend(scores)
        # A batch may end after a forward read, leaving its reverse for the next batch.
        first_reverse = start if start % 2 else start + 1
        completed = [(self.raw[i - 1] - self.raw[i]) / 2 for i in range(first_reverse, len(self.raw), 2)]
        self.margins.extend(completed)
        if self.observer:
            self.observer(start, len(scores), completed)


def diverse_traces(traces: Sequence[Any], keep: int) -> list[int]:
    """Centered cosine farthest-point trajectory selection (SwarmEvolve Eq. 4)."""
    if not 1 <= keep <= len(traces):
        raise ValueError("keep must be between one and the number of agents")
    means = np.stack([np.asarray(trace.mean, dtype=np.float32) for trace in traces])
    centered = means - means.mean(axis=0)
    norms = np.linalg.norm(centered, axis=1)
    unit = centered / np.maximum(norms[:, None], 1e-12)
    distances = 1.0 - unit @ unit.T
    chosen = [int(np.argmin(norms))]
    nearest = distances[chosen[0]].copy()
    while len(chosen) < keep:
        nearest[chosen] = -np.inf
        index = int(np.argmax(nearest))
        chosen.append(index)
        nearest = np.minimum(nearest, distances[index])
    return chosen


class ModelBackend(Protocol):
    backend_name: str
    model_id: str
    checkpoint_path: Path
    context_length: int

    def encode(self, text: str) -> list[int]: ...
    def chat_template_parts(self) -> tuple[str, str]: ...
    def check_length(self, length: int) -> None: ...
    def seed(self, value: int) -> None: ...
    def reset_peak_memory(self) -> None: ...
    def peak_memory_bytes(self) -> int: ...
    def append(self, blocks: Sequence[Any], ids: Sequence[int]) -> Any: ...
    def reason_batch(
        self,
        prefixes: Sequence[Sequence[Any]],
        focus_ids_list: Sequence[Sequence[int]],
        steps: int,
        *,
        latent_framing: str = "user",
        latent_only: bool = False,
        early_stop: bool = False,
        min_steps: int = 4,
        drift_threshold: float = 0.015,
        entropy_threshold: float = 0.15,
        dedup_cosine: float | None = None,
        stop_event: Any = None,
    ) -> list[Any]: ...
    def reason_relay_batch(
        self,
        prefixes: Sequence[Sequence[Any]],
        stage_focus_ids_list: Sequence[Sequence[Sequence[int]]],
        stage_steps: Sequence[int],
        *,
        latent_framing: str = "user",
        latent_only: bool = False,
        early_stop: bool = False,
        min_steps: int = 4,
        drift_threshold: float = 0.015,
        entropy_threshold: float = 0.15,
        dedup_cosine: float | None = None,
        stop_event: Any = None,
    ) -> list[Any]: ...
    def decode(
        self,
        blocks: Sequence[Any],
        ids: Sequence[int],
        max_tokens: int,
        temperature: float,
        *,
        source_token_pools: Sequence[Sequence[int]] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[str, bool], None] | None = None,
        stop_event: Any = None,
    ) -> tuple[str, int, int, bool]: ...
    def decode_batch(
        self,
        blocks_list: Sequence[Sequence[Any]],
        ids_list: Sequence[Sequence[int]],
        max_tokens: int,
        temperature: float,
        *,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[int, str, bool], None] | None = None,
        stop_event: Any = None,
    ) -> list[tuple[str, int, int, bool]]: ...
    def compare_pair(
        self,
        brief: Any,
        suffix: str,
        first_text: str,
        second_text: str,
        steps: int,
        instruction: str,
        *,
        on_reads: ReviewObserver | None = None,
        stop_event: Any = None,
    ) -> float: ...
    def compare_pairs_batch(
        self,
        brief: Any,
        pairs: Sequence[tuple[str, str]],
        steps: int,
        instruction: str,
        suffix: str,
        *,
        on_progress: Callable[[str], None] | None = None,
        on_reads: ReviewObserver | None = None,
        stop_event: Any = None,
    ) -> list[float]: ...
    def release_block(self, block: Any) -> None: ...
    def clear_cache(self) -> None: ...


class MlxBackend:
    """Apple Silicon MLX backend wrapping dense Qwen3 latent reasoning."""

    backend_name = "MLX"

    def __init__(self, model_id: str, cache_dir: str | Path = ".swarm-cache") -> None:
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from mlx_lm import load

        from .latent import Alignment, weight_rows

        self._mx = mx
        path = Path(model_id).expanduser()
        if path.is_dir():
            self.checkpoint_path = path.resolve()
        else:
            try:
                self.checkpoint_path = Path(snapshot_download(model_id, local_files_only=True))
            except LocalEntryNotFoundError:
                self.checkpoint_path = Path(
                    snapshot_download(
                        model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
                    )
                )

        mx.set_cache_limit(512 * 1024**2)
        self.model, self.tokenizer = load(str(self.checkpoint_path))
        args = self.model.args
        scaling = getattr(args, "rope_scaling", None) or {}
        rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        if self.model.model_type != "qwen3" or rope_type != "default":
            raise ValueError("Select a dense Qwen3 checkpoint with standard unscaled RoPE")
        self.context_length = int(args.max_position_embeddings)
        self.cache_dir = Path(cache_dir)
        self._alignment: Alignment | None = None
        self.model_id = str(model_id)
        labels = [self.encode(label) for label in ("A", "B")]
        if any(len(ids) != 1 for ids in labels):
            raise ValueError("The reviewer requires single-token labels A and B")
        head = self.model.model.embed_tokens if args.tie_word_embeddings else self.model.lm_head
        self.label_weights = mx.concatenate([weight_rows(head, ids[0], ids[0] + 1) for ids in labels])
        self.forbid_ids = [ids[0] for t in ("<think>", "</think>") if len(ids := self.encode(t)) == 1]

    @property
    def alignment(self):
        if self._alignment is None:
            from .latent import Alignment

            self._alignment = Alignment.for_checkpoint(self.model, self.checkpoint_path, self.cache_dir)
        return self._alignment

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def chat_template_parts(self) -> tuple[str, str]:
        marker = "__SWARM_PROBLEM_CONTENT__"
        template = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": marker}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prefix, suffix = template.split(marker, 1)
        return prefix, suffix

    def check_length(self, length: int) -> None:
        if length > self.context_length:
            raise ValueError(
                f"Need {length} context positions, checkpoint supports {self.context_length}. "
                "Shorten the problem or reduce --keep / --max-tokens."
            )

    def seed(self, value: int) -> None:
        self._mx.random.seed(int(value))

    def reset_peak_memory(self) -> None:
        self._mx.reset_peak_memory()

    def peak_memory_bytes(self) -> int:
        return int(self._mx.get_peak_memory())

    def release_block(self, block: Any) -> None:
        pass

    def clear_cache(self) -> None:
        pass

    def append(self, blocks: Sequence[Any], ids: Sequence[int]) -> Any:
        from .latent import Block, assemble, prefill

        start = sum(block.length for block in blocks)
        self.check_length(start + len(ids))
        cache = assemble(self.model, blocks)
        prefill(self.model.model, cache, ids)
        return Block.from_cache(cache, start)

    def latent_think_prefix_ids(self) -> list[int]:
        marker = "__SWARM_PROBLEM_CONTENT__"
        template = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": marker}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        return self.encode(template.split(marker, 1)[1])

    def reason_batch(
        self,
        prefixes: Sequence[Sequence[Any]],
        focus_ids_list: Sequence[Sequence[int]],
        steps: int,
        *,
        latent_framing: str = "user",
        latent_only: bool = False,
        early_stop: bool = False,
        min_steps: int = 4,
        drift_threshold: float = 0.015,
        entropy_threshold: float = 0.15,
        dedup_cosine: float | None = None,
        stop_event: Any = None,
    ) -> list[Any]:
        from .latent import assemble, reason

        open_ids = self.latent_think_prefix_ids() if latent_framing == "think" else []
        traces = []
        for pref, ids in zip(prefixes, focus_ids_list):
            if stop_event is not None and stop_event.is_set():
                raise RunCancelled("Run stopped.")
            self.check_length(sum(b.length for b in pref) + len(ids) + len(open_ids) + steps)
            traces.append(
                reason(
                    self.model.model,
                    self.alignment,
                    assemble(self.model, pref),
                    ids,
                    steps,
                    open_ids=open_ids,
                    latent_only=latent_only,
                    early_stop=early_stop,
                    min_steps=min_steps,
                    drift_threshold=drift_threshold,
                )
            )
        return traces

    def reason_relay_batch(
        self,
        prefixes: Sequence[Sequence[Any]],
        stage_focus_ids_list: Sequence[Sequence[Sequence[int]]],
        stage_steps: Sequence[int],
        *,
        latent_framing: str = "user",
        latent_only: bool = False,
        early_stop: bool = False,
        min_steps: int = 4,
        drift_threshold: float = 0.015,
        entropy_threshold: float = 0.15,
        dedup_cosine: float | None = None,
        stop_event: Any = None,
    ) -> list[Any]:
        from .latent import Block, Trace, assemble, reason

        mx = self._mx
        open_ids = self.latent_think_prefix_ids() if latent_framing == "think" else []
        traces = []
        for pref, row_stages in zip(prefixes, stage_focus_ids_list):
            if stop_event is not None and stop_event.is_set():
                raise RunCancelled("Run stopped.")
            extra = sum(len(f) + len(open_ids) for f in row_stages) + sum(stage_steps)
            self.check_length(sum(b.length for b in pref) + extra)
            cache = assemble(self.model, pref)
            start = cache[0].offset
            means = []
            steps_used = 0
            for f_ids, n_steps in zip(row_stages, stage_steps):
                tr = reason(
                    self.model.model,
                    self.alignment,
                    cache,
                    f_ids,
                    n_steps,
                    open_ids=open_ids,
                    latent_only=True,
                    early_stop=early_stop,
                    min_steps=min_steps,
                    drift_threshold=drift_threshold,
                )
                means.append(tr.mean * max(1, tr.steps_used))
                steps_used += max(1, tr.steps_used)
            mean = sum(means) / max(1, steps_used) if means else mx.zeros((self.model.args.hidden_size,))
            traces.append(Trace(Block.from_cache(cache, start), mean, steps_used=steps_used))
        return traces

    def _logits(self, hidden):
        if self.model.args.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(hidden[:, -1, :])
        return self.model.lm_head(hidden[:, -1, :])

    def decode(
        self,
        blocks: Sequence[Any],
        ids: Sequence[int],
        max_tokens: int,
        temperature: float,
        *,
        source_token_pools: Sequence[Sequence[int]] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[str, bool], None] | None = None,
        stop_event: Any = None,
    ) -> tuple[str, int, int, bool]:
        from time import perf_counter
        from mlx_lm.sample_utils import make_sampler

        from .latent import assemble, prefill

        mx = self._mx
        start = sum(b.length for b in blocks) + len(ids)
        self.check_length(start + max_tokens)
        cache = assemble(self.model, blocks, decoding=True)
        hidden = prefill(self.model.model, cache, ids)
        sampler = make_sampler(temp=temperature, top_p=0.9, top_k=40)
        output = []
        finished = False
        t0 = perf_counter()
        preview = DraftPreview(self.tokenizer, on_preview) if on_preview else None
        for index in range(max_tokens):
            if stop_event is not None and stop_event.is_set():
                raise RunCancelled("Run stopped.")
            logits = self._logits(hidden)
            if self.forbid_ids:
                logits[:, self.forbid_ids] = -float("inf")
            token = int(sampler(logits - mx.logsumexp(logits, axis=-1, keepdims=True)).item())
            if token in self.tokenizer.eos_token_ids:
                finished = True
                break
            output.append(token)
            if preview:
                preview.update(output)
            if on_progress and len(output) % 32 == 0:
                rate = len(output) / max(1e-3, perf_counter() - t0)
                on_progress(f"{len(output)} tok · {rate:.1f} tok/s")
            if index + 1 < max_tokens:
                hidden = self.model.model(mx.array([[token]]), cache=cache)
        if preview:
            preview.update(output, finished=True)
        return self.tokenizer.decode(output, skip_special_tokens=True).strip(), start, len(output), not finished

    def decode_batch(
        self,
        blocks_list: Sequence[Sequence[Any]],
        ids_list: Sequence[Sequence[int]],
        max_tokens: int,
        temperature: float | Sequence[float],
        *,
        source_token_pools_list: Sequence[Sequence[Sequence[int]]] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[int, str, bool], None] | None = None,
        stop_event: Any = None,
    ) -> list[tuple[str, int, int, bool]]:
        results = []
        total = len(blocks_list)
        temps = [float(temperature)] * total if isinstance(temperature, (int, float)) else [float(t) for t in temperature]
        for idx, (blks, ids, temp) in enumerate(zip(blocks_list, ids_list, temps), start=1):
            cb = (lambda msg, i=idx: on_progress(f"draft {i}/{total} · {msg}")) if on_progress else None
            preview = partial(on_preview, idx - 1) if on_preview else None
            results.append(self.decode(blks, ids, max_tokens, temp, on_progress=cb,
                                       on_preview=preview, stop_event=stop_event))
        return results

    def compare_pair(
        self,
        brief: Any,
        suffix: str,
        first_text: str,
        second_text: str,
        steps: int,
        instruction: str,
        *,
        on_reads: ReviewObserver | None = None,
        stop_event: Any = None,
    ) -> float:
        from .latent import assemble, prefill, reason

        mx = self._mx
        scores = ReviewScores(on_reads)
        verdict = self.encode("\nWhich candidate is better? Answer with A or B." + suffix)
        for a_text, b_text in ((first_text, second_text), (second_text, first_text)):
            if stop_event is not None and stop_event.is_set():
                raise RunCancelled("Run stopped.")
            scores.begin(1)
            ids = self.encode(f"\n\nCandidate A:\n{a_text}\n\nCandidate B:\n{b_text}" + instruction)
            self.check_length(brief.length + len(ids) + steps + len(verdict))
            cache = assemble(self.model, [brief])
            if steps > 0:
                reason(self.model.model, self.alignment, cache, ids, steps)
            else:
                prefill(self.model.model, cache, ids)
            hidden = prefill(self.model.model, cache, verdict)
            logits = hidden[0, -1].astype(mx.float32) @ self.label_weights.T
            scores.finish([float((logits[0] - logits[1]).item())])
        return scores.margins[0]

    def compare_pairs_batch(
        self,
        brief: Any,
        pairs: Sequence[tuple[str, str]],
        steps: int,
        instruction: str,
        suffix: str,
        *,
        on_progress: Callable[[str], None] | None = None,
        on_reads: ReviewObserver | None = None,
        stop_event: Any = None,
    ) -> list[float]:
        out = []
        total = len(pairs)
        for idx, (a_text, b_text) in enumerate(pairs, start=1):
            if on_progress:
                on_progress(f"pair {idx} of {total}")
            out.append(self.compare_pair(brief, suffix, a_text, b_text, steps, instruction,
                                         on_reads=pair_observer(on_reads, idx - 1), stop_event=stop_event))
        return out


def detect_default_backend() -> str:
    """Choose 'torch' when CUDA is available or on Linux, otherwise 'mlx' on Apple Silicon."""
    try:
        import torch

        if torch.cuda.is_available():
            return "torch"
    except ImportError:
        pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    return "torch"


def default_model_for_backend(backend: str) -> str:
    chosen = detect_default_backend() if backend == "auto" else backend
    if chosen == "torch":
        from .torch_backend import DEFAULT_SPARK_MODEL

        return DEFAULT_SPARK_MODEL
    return "mlx-community/Qwen3-14B-4bit"


def create_backend(
    model_id: str | None = None,
    cache_dir: str | Path = ".swarm-cache",
    *,
    backend: str = "auto",
    micro_batch_size: int = 4,
) -> ModelBackend:
    chosen = detect_default_backend() if backend == "auto" else backend
    resolved_model = model_id or default_model_for_backend(chosen)
    if chosen == "mlx":
        return MlxBackend(resolved_model, cache_dir=cache_dir)
    if chosen == "torch":
        from .torch_backend import TorchBackend

        return TorchBackend(resolved_model, cache_dir=cache_dir, micro_batch_size=micro_batch_size)
    raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'mlx', or 'torch'.")
