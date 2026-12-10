"""PyTorch / CUDA backend for Conclave with Mistral-4 MLA YaRN RoPE, EAGLE-3, batched decode & batched review."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from .backends import DraftPreview, ReviewObserver, ReviewScores, RunCancelled
from .eagle3 import (
    EAGLE_DRAFT_MAP,
    Mistral4EagleDrafter,
    PromptLookupIndex,
    load_mistral4_eagle_drafter,
)
from .packed_int4 import (
    get_packed_int4_group_size,
    load_packed_int4_model,
    resolve_local_checkpoint,
)

DEFAULT_SPARK_MODEL = "cyankiwi/Mistral-Small-4-119B-2603-AWQ-4bit"


def _check_stop(stop_event: Any) -> None:
    if stop_event is not None and stop_event.is_set():
        raise RunCancelled("Run stopped.")


class PreallocLayerCache:
    """Zero-allocation, O(1)-crop per-layer KV buffer compatible with `transformers.DynamicCache`."""

    def __init__(self, initial_k: torch.Tensor, initial_v: torch.Tensor, capacity: int) -> None:
        b, h, cur_len, dk = initial_k.shape
        dv = initial_v.shape[-1]
        cap = max(int(capacity), cur_len + 64)
        self._k_buf = torch.empty((b, h, cap, dk), dtype=initial_k.dtype, device=initial_k.device)
        self._v_buf = torch.empty((b, h, cap, dv), dtype=initial_v.dtype, device=initial_v.device)
        if cur_len > 0:
            self._k_buf[:, :, :cur_len, :].copy_(initial_k)
            self._v_buf[:, :, :cur_len, :].copy_(initial_v)
        self._seq_len = cur_len
        self.keys = self._k_buf[:, :, :cur_len, :]
        self.values = self._v_buf[:, :, :cur_len, :]
        self.is_initialized = True

    @classmethod
    def empty(
        cls,
        batch_size: int,
        num_heads: int,
        seq_len: int,
        dk: int,
        dv: int,
        capacity: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> "PreallocLayerCache":
        """Allocate final KV buffers directly without an intermediate tensor copy."""
        inst = object.__new__(cls)
        cap = max(int(capacity), int(seq_len) + 64)
        inst._k_buf = torch.empty((batch_size, num_heads, cap, dk), dtype=dtype, device=device)
        inst._v_buf = torch.empty((batch_size, num_heads, cap, dv), dtype=dtype, device=device)
        inst._seq_len = int(seq_len)
        inst.keys = inst._k_buf[:, :, : inst._seq_len, :]
        inst.values = inst._v_buf[:, :, : inst._seq_len, :]
        inst.is_initialized = True
        return inst

    def _grow(self, min_cap: int) -> None:
        b, h, old_cap, dk = self._k_buf.shape
        dv = self._v_buf.shape[-1]
        new_cap = max(min_cap, old_cap * 2)
        nk = torch.empty((b, h, new_cap, dk), dtype=self._k_buf.dtype, device=self._k_buf.device)
        nv = torch.empty((b, h, new_cap, dv), dtype=self._v_buf.dtype, device=self._v_buf.device)
        if self._seq_len > 0:
            nk[:, :, : self._seq_len, :].copy_(self._k_buf[:, :, : self._seq_len, :])
            nv[:, :, : self._seq_len, :].copy_(self._v_buf[:, :, : self._seq_len, :])
        self._k_buf = nk
        self._v_buf = nv

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        add_len = int(key_states.shape[-2])
        new_len = self._seq_len + add_len
        if new_len > self._k_buf.shape[-2]:
            self._grow(new_len + 256)
        self._k_buf[:, :, self._seq_len : new_len, :].copy_(key_states)
        self._v_buf[:, :, self._seq_len : new_len, :].copy_(value_states)
        self._seq_len = new_len
        self.keys = self._k_buf[:, :, :new_len, :]
        self.values = self._v_buf[:, :, :new_len, :]
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return self._seq_len

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self._seq_len + max_length)
        if max_length < self._seq_len:
            self._seq_len = max_length
            self.keys = self._k_buf[:, :, :max_length, :]
            self.values = self._v_buf[:, :, :max_length, :]

    def get_mask_sizes(self, cache_position: Any) -> tuple[int, int]:
        query_length = (
            int(cache_position)
            if isinstance(cache_position, int)
            else int(cache_position.shape[0])
        )
        return self._seq_len + query_length, 0


class PreallocDynamicCache(DynamicCache):
    """Drop-in `DynamicCache` subclass with pre-allocated contiguous buffers."""

    def __init__(
        self,
        keys_per_layer: list[torch.Tensor] | None = None,
        values_per_layer: list[torch.Tensor] | None = None,
        extra_capacity: int = 256,
    ) -> None:
        super().__init__()
        self.layers = []
        self._extra_capacity = max(64, int(extra_capacity))
        if keys_per_layer is not None and values_per_layer is not None:
            for k, v in zip(keys_per_layer, values_per_layer):
                cap = int(k.shape[-2]) + self._extra_capacity
                self.layers.append(PreallocLayerCache(k, v, capacity=cap))

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def is_compileable(self) -> bool:
        return False

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        while len(self.layers) <= layer_idx:
            empty_k = key_states[:, :, :0, :]
            empty_v = value_states[:, :, :0, :]
            self.layers.append(
                PreallocLayerCache(
                    empty_k, empty_v, capacity=int(key_states.shape[-2]) + self._extra_capacity
                )
            )
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(self, cache_position: Any, layer_idx: int) -> tuple[int, int]:
        if layer_idx >= len(self.layers):
            q_len = (
                int(cache_position)
                if isinstance(cache_position, int)
                else int(cache_position.shape[0])
            )
            return q_len, 0
        return self.layers[layer_idx].get_mask_sizes(cache_position)

    def crop(self, max_length: int) -> None:
        for layer in self.layers:
            layer.crop(max_length)


def _get_layer_kv(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


@dataclass
class TorchBlock:
    """Span of per-layer (key, value) tensors and its original rotary position."""

    origin: int
    keys: list[torch.Tensor]
    values: list[torch.Tensor]

    @property
    def length(self) -> int:
        return int(self.keys[0].shape[2]) if self.keys else 0


@dataclass
class TorchTrace:
    block: TorchBlock
    mean: np.ndarray
    steps_used: int = 0


@dataclass
class TorchAligner:
    """Ridge-projected hidden-to-embedding alignment (SwarmEvolve Eq. 2)."""

    matrix: torch.Tensor
    norm: float
    rho: float

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden.dtype
        mapped = torch.matmul(hidden.float(), self.matrix.float())
        denom = torch.linalg.vector_norm(mapped, dim=-1, keepdim=True).clamp(min=1e-12)
        return ((mapped / denom) * self.norm).to(dtype=orig_dtype)


class VocabSimplexAligner:
    """In-manifold continuous latent projection over the top-K vocabulary embedding simplex.

    Projects each latent hidden state via `lm_head` -> top-K softmax -> weighted sum of
    real input embeddings. Keeps continuous latent steps strictly inside the model's trained
    embedding manifold, preventing out-of-distribution MoE routing and KV perturbation on
    untied-embedding MoE checkpoints (e.g. Mistral-Small-4-119B).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        top_k: int = 32,
        temperature: float = 0.7,
        forbid_ids: Sequence[int] = (),
    ) -> None:
        self.embed_mod = model.get_input_embeddings()
        out_mod = model.get_output_embeddings()
        self.out_mod = out_mod if out_mod is not None else self.embed_mod
        self.top_k = max(1, int(top_k))
        self.temperature = max(1e-3, float(temperature))
        self.forbid_ids = tuple(sorted({int(i) for i in forbid_ids if i is not None and int(i) >= 0}))

    def project_with_entropy(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project hidden state into the top-K embedding simplex and return normalized entropy in [0, 1]."""
        orig_dtype = hidden.dtype
        logits = self.out_mod(hidden).float()
        if self.forbid_ids:
            vocab = int(logits.shape[-1])
            for tid in self.forbid_ids:
                if tid < vocab:
                    logits[..., tid] = float("-inf")
        k = min(self.top_k, int(logits.shape[-1]))
        vals, idxs = torch.topk(logits / self.temperature, k=k, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        ent = -(probs * probs.clamp(min=1e-9).log()).sum(dim=-1)
        max_ent = math.log(k) if k > 1 else 1.0
        norm_ent = (ent / max_ent).reshape(hidden.shape[0])
        embs = self.embed_mod(idxs).float()
        blended = torch.sum(probs.unsqueeze(-1) * embs, dim=-2)
        return blended.to(dtype=orig_dtype), norm_ent

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        blended, _ = self.project_with_entropy(hidden)
        return blended


def _align_with_metrics(
    aligner: TorchAligner | VocabSimplexAligner,
    hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(aligner, VocabSimplexAligner):
        return aligner.project_with_entropy(hidden)
    return aligner(hidden), None


def _select_dedup_indices(unit_vecs: Sequence[torch.Tensor], threshold: float | None) -> list[int]:
    """Keep step 0 and every subsequent latent step whose cosine similarity to the last kept step is < threshold."""
    n = len(unit_vecs)
    if n <= 1 or threshold is None or threshold <= 0.0 or threshold >= 1.0:
        return list(range(n))
    kept = [0]
    last = unit_vecs[0]
    for idx in range(1, n):
        sim = float(torch.dot(unit_vecs[idx], last).item())
        if sim < threshold:
            kept.append(idx)
            last = unit_vecs[idx]
    return kept


def _pack_decode_chunks(
    est_lens: Sequence[int],
    max_batch: int,
    kv_bytes_per_token: int,
    max_batch_kv_bytes: int,
    *,
    enforce_kv_budget: bool = True,
) -> list[list[int]]:
    """Group decode row indices by estimated sequence length to maximize batching inside KV budget."""
    total = len(est_lens)
    if total == 0:
        return []
    cap_b = max(1, int(max_batch))
    order = sorted(range(total), key=lambda idx: est_lens[idx])
    chunks: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        if not cur:
            cur = [idx]
            continue
        candidate_len = len(cur) + 1
        fits_batch = candidate_len <= cap_b
        fits_kv = True
        if enforce_kv_budget and kv_bytes_per_token > 0 and max_batch_kv_bytes > 0:
            chunk_max = max(est_lens[j] for j in cur)
            chunk_max = max(chunk_max, est_lens[idx])
            fits_kv = candidate_len * chunk_max * kv_bytes_per_token <= max_batch_kv_bytes
        if fits_batch and fits_kv:
            cur.append(idx)
        else:
            chunks.append(cur)
            cur = [idx]
    if cur:
        chunks.append(cur)
    return chunks


def rotate_cached_keys_torch(
    keys: torch.Tensor,
    delta: int,
    rope_theta: float = 1_000_000.0,
    partial_rotary_factor: float = 1.0,
    inv_freq: torch.Tensor | None = None,
    rope_slice_start: int = 0,
) -> torch.Tensor:
    """Relocate cached NeoX/MLA keys `[B, H, M, D]` by scalar rotary offset `delta`."""
    if delta == 0 or keys.shape[2] == 0:
        return keys
    head_dim = int(keys.shape[-1])
    if inv_freq is not None:
        freqs = inv_freq.to(device=keys.device, dtype=torch.float32)
        half = int(freqs.shape[0])
        rotary_dim = 2 * half
    else:
        rotary_dim = int(head_dim * float(partial_rotary_factor))
        half = rotary_dim // 2
        if half <= 0:
            return keys
        freqs = torch.exp(
            -torch.arange(0, half, device=keys.device, dtype=torch.float32)
            * (math.log(float(rope_theta)) / float(half))
        )

    start = int(rope_slice_start)
    end = start + rotary_dim
    angles = float(delta) * freqs
    cos_d = torch.cos(angles)[None, None, None, :]
    sin_d = torch.sin(angles)[None, None, None, :]

    k_f32 = keys.float()
    k_rot = k_f32[..., start:end]
    k1 = k_rot[..., :half]
    k2 = k_rot[..., half:]
    rotated_part = torch.cat([k1 * cos_d - k2 * sin_d, k2 * cos_d + k1 * sin_d], dim=-1)

    parts: list[torch.Tensor] = []
    if start > 0:
        parts.append(k_f32[..., :start])
    parts.append(rotated_part)
    if end < head_dim:
        parts.append(k_f32[..., end:])
    rotated = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    return rotated.to(dtype=keys.dtype)


def _iter_weight_chunks(module: nn.Module, chunk_size: int, device: torch.device) -> Iterator[torch.Tensor]:
    weight = module.weight
    rows = int(weight.shape[0])
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        yield weight.data[start:end].detach().to(device=device, dtype=torch.float32)


def fit_torch_aligner(
    model: nn.Module,
    device: torch.device,
    cache_dir: str | Path | None = None,
    checkpoint_path: Path | None = None,
    model_id: str = "",
    ridge_scale: float = 1e-3,
    chunk_size: int = 8192,
) -> TorchAligner:
    """Compute (or load cached) ridge alignment matrix `W_a` and mean embedding norm."""
    embed_mod = model.get_input_embeddings()
    out_mod = model.get_output_embeddings()
    tied = bool(
        getattr(model.config, "tie_word_embeddings", False)
        or out_mod is None
        or (out_mod.weight is embed_mod.weight)
    )
    if tied:
        out_mod = embed_mod

    d = int(model.config.hidden_size)
    vocab_size = int(embed_mod.weight.shape[0])

    cache_path: Path | None = None
    if cache_dir is not None and (checkpoint_path is not None or model_id):
        fp = hashlib.sha256(f"torch-ridge-v1|{model_id}|v={vocab_size}|d={d}|tied={tied}|r={ridge_scale:.3e}".encode())
        if checkpoint_path is not None and (checkpoint_path / "config.json").exists():
            fp.update((checkpoint_path / "config.json").read_bytes())
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / f"torch_align_{fp.hexdigest()[:20]}.npz"
        if cache_path.exists():
            with np.load(cache_path) as data:
                return TorchAligner(
                    matrix=torch.from_numpy(data["matrix"]).to(device=device, dtype=torch.float32),
                    norm=float(data["norm"]),
                    rho=float(data["rho"]),
                )

    with torch.no_grad():
        gram = torch.zeros((d, d), dtype=torch.float64, device=device)
        cross = torch.zeros((d, d), dtype=torch.float64, device=device)
        norm_sum = torch.zeros((), dtype=torch.float64, device=device)
        total_rows = 0

        if tied:
            for x in _iter_weight_chunks(embed_mod, chunk_size, device):
                g = torch.matmul(x.T, x).to(torch.float64)
                gram.add_(g)
                cross.add_(g)
                norm_sum.add_(torch.linalg.vector_norm(x, dim=1).to(torch.float64).sum())
                total_rows += int(x.shape[0])
        else:
            for x, y in zip(
                _iter_weight_chunks(embed_mod, chunk_size, device),
                _iter_weight_chunks(out_mod, chunk_size, device),
            ):
                gram.add_(torch.matmul(y.T, y).to(torch.float64))
                cross.add_(torch.matmul(y.T, x).to(torch.float64))
                norm_sum.add_(torch.linalg.vector_norm(x, dim=1).to(torch.float64).sum())
                total_rows += int(x.shape[0])

        gram_np = gram.cpu().numpy()
        cross_np = cross.cpu().numpy()
        norm = float(norm_sum.item()) / max(total_rows, 1)
        del gram, cross, norm_sum
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mean_diag = float(np.trace(gram_np)) / max(d, 1)
    rho = max(float(ridge_scale) * mean_diag, 1e-8)
    gram_np.flat[:: d + 1] += rho
    matrix_np = np.linalg.solve(gram_np, cross_np).astype(np.float32)

    if cache_path is not None:
        tmp = cache_path.parent / f".{cache_path.stem}.{os.getpid()}.tmp.npz"
        try:
            np.savez(tmp, matrix=matrix_np, norm=norm, rho=rho)
            os.replace(tmp, cache_path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    return TorchAligner(
        matrix=torch.from_numpy(matrix_np).to(device=device, dtype=torch.float32),
        norm=norm,
        rho=rho,
    )


def _gpu_warped_topk(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float = 0.9,
    top_k: int = 40,
    forbid_ids: Sequence[int] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature <= 1e-6 and not forbid_ids:
        idx = torch.argmax(logits_1d).unsqueeze(0)
        return idx, torch.ones((1,), dtype=torch.float32, device=logits_1d.device)
    f = logits_1d.float()
    if forbid_ids:
        f = f.clone()
        for tid in forbid_ids:
            if 0 <= tid < f.shape[-1]:
                f[tid] = float("-inf")
    if temperature <= 1e-6:
        idx = torch.argmax(f).unsqueeze(0)
        return idx, torch.ones((1,), dtype=torch.float32, device=f.device)
    scaled = f / float(temperature)
    vocab = int(scaled.shape[-1])
    k = min(vocab, int(top_k)) if top_k and top_k > 0 else min(vocab, 256)
    vals, idxs = torch.topk(scaled, k=k, sorted=True)
    probs = torch.softmax(vals, dim=-1)
    if 0.0 < top_p < 1.0 and k > 1:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) < float(top_p)
        keep[0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        s = probs.sum()
        if float(s.item()) > 0.0:
            probs = probs / s
    return idxs, probs


def _gpu_sample_token(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float = 0.9,
    top_k: int = 40,
    forbid_ids: Sequence[int] = (),
) -> int:
    if temperature <= 1e-6 and not forbid_ids:
        return int(torch.argmax(logits_1d).item())
    idxs, probs = _gpu_warped_topk(logits_1d, temperature=temperature, top_p=top_p, top_k=top_k, forbid_ids=forbid_ids)
    if idxs.numel() == 1:
        return int(idxs[0].item())
    pick = torch.multinomial(probs, num_samples=1)
    return int(idxs[pick[0]].item())


class TorchBackend:
    """Batch-first PyTorch/CUDA backend with Mistral-4 MLA RoPE, EAGLE-3, batched decode & batched review."""

    def __init__(
        self,
        model_id: str = DEFAULT_SPARK_MODEL,
        cache_dir: str | Path = ".swarm-cache",
        *,
        micro_batch_size: int = 4,
        device: str | torch.device | None = None,
        use_eagle: bool = True,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda":
            # Reserve unified memory for OS/kernel/sshd and any co-resident local CoT judge server.
            try:
                has_local_judge = bool(
                    os.environ.get("CONCLAVE_LOCAL_JUDGE_URL", "").strip()
                    or os.environ.get("CONCLAVE_LOCAL_JUDGE_MODEL_PATH", "").strip()
                )
                mem_frac = 0.68 if has_local_judge else 0.82
                torch.cuda.set_per_process_memory_fraction(mem_frac, self.device)
            except Exception:
                pass
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model_id = str(model_id)
        self.cache_dir = Path(cache_dir)
        self.micro_batch_size = max(1, int(micro_batch_size))

        local_dir = resolve_local_checkpoint(model_id, text_only=True)
        self.checkpoint_path = local_dir
        self.tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(local_dir, trust_remote_code=False)

        if get_packed_int4_group_size(cfg) is not None:
            self.model, self.checkpoint_path = load_packed_int4_model(
                local_dir, dtype=self.dtype, device=self.device
            )
        else:
            kwargs: dict[str, Any] = {"dtype": self.dtype, "low_cpu_mem_usage": True}
            if self.device.type == "cuda":
                kwargs["device_map"] = "cuda"
            self.model = AutoModelForCausalLM.from_pretrained(local_dir, **kwargs)
            self.model.eval()
            if self.device.type != "cuda":
                self.model.to(self.device)

        self._init_metadata(enable_eagle=use_eagle and self.device.type == "cuda")

    @classmethod
    def from_loaded(
        cls,
        model: nn.Module,
        tokenizer: Any,
        *,
        model_id: str = "loaded",
        checkpoint_path: str | Path = ".",
        cache_dir: str | Path | None = None,
        micro_batch_size: int = 4,
    ) -> "TorchBackend":
        inst = object.__new__(cls)
        inst.model = model.eval()
        inst.tokenizer = tokenizer
        inst.device = next(model.parameters()).device
        inst.dtype = next(model.parameters()).dtype
        inst.model_id = str(model_id)
        inst.checkpoint_path = Path(checkpoint_path)
        inst.cache_dir = Path(cache_dir) if cache_dir is not None else None
        inst.micro_batch_size = max(1, int(micro_batch_size))
        inst._init_metadata(enable_eagle=False)
        return inst

    def _init_metadata(self, *, enable_eagle: bool = False) -> None:
        cfg = self.model.config
        self.backend_name = "CUDA" if self.device.type == "cuda" else "Torch-CPU"
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.context_length = int(getattr(cfg, "max_position_embeddings", 32768))
        n_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 32)))
        qk_dim = int(getattr(cfg, "qk_nope_head_dim", 0) or 0) + int(getattr(cfg, "qk_rope_head_dim", 0) or 0)
        if qk_dim == 0:
            qk_dim = int(
                getattr(cfg, "head_dim", self.hidden_size // max(1, int(getattr(cfg, "num_attention_heads", 1))))
            )
        v_dim = int(getattr(cfg, "v_head_dim", 0) or qk_dim)
        elem_bytes = 2 if self.dtype in (torch.bfloat16, torch.float16) else 4
        self._kv_bytes_per_token = self.num_layers * n_kv_heads * (qk_dim + v_dim) * elem_bytes
        self.max_batch_kv_bytes = 8 * 1024**3  # Keep peak per-batch KV <= 8 GiB on 128 GB unified memory.

        rope_params = getattr(cfg, "rope_parameters", None) or {}
        raw_theta = getattr(cfg, "rope_theta", None) or rope_params.get("rope_theta", 1_000_000.0)
        self.rope_theta = float(raw_theta)
        raw_partial = getattr(cfg, "partial_rotary_factor", None)
        if raw_partial is None:
            raw_partial = rope_params.get("partial_rotary_factor", 1.0)
        self.partial_rotary_factor = float(raw_partial)
        self.rope_slice_start = int(getattr(cfg, "qk_nope_head_dim", 0) or 0)

        rotary_mod = getattr(getattr(self.model, "model", None), "rotary_emb", None)
        raw_inv = getattr(rotary_mod, "inv_freq", None) if rotary_mod is not None else None
        self.rope_inv_freq: torch.Tensor | None = (
            raw_inv.detach().float().to(self.device) if isinstance(raw_inv, torch.Tensor) else None
        )

        self.eos_token_ids: set[int] = set()
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_token_ids.add(int(self.tokenizer.eos_token_id))
        gen_cfg = getattr(self.model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if isinstance(gen_eos, int):
            self.eos_token_ids.add(int(gen_eos))
        elif isinstance(gen_eos, (list, tuple, set)):
            self.eos_token_ids.update(int(x) for x in gen_eos)

        labels = [self.encode(label) for label in ("A", "B")]
        if any(len(ids) != 1 for ids in labels):
            raise ValueError("The reviewer requires single-token labels A and B")
        out_head = self.model.get_output_embeddings()
        if out_head is None:
            out_head = self.model.get_input_embeddings()
        w = out_head.weight
        self.label_weights = torch.stack(
            [w[ids[0]].detach().to(device=self.device, dtype=torch.float32) for ids in labels],
            dim=0,
        )

        self.forbid_ids = sorted(
            {
                ids[0]
                for t in ("<think>", "</think>", "[THINK]", "[/THINK]")
                if len(ids := self.encode(t)) == 1
            }
        )
        self._aligner: TorchAligner | VocabSimplexAligner | None = None
        self._latent_think_ids: list[int] | None = None
        self._latent_relay_sep_ids: list[int] | None = None
        self._rng = np.random.default_rng(7)
        self.eagle_drafter: Mistral4EagleDrafter | None = None

        eagle_repo = EAGLE_DRAFT_MAP.get(self.model_id)
        if enable_eagle and eagle_repo:
            try:
                drafter = load_mistral4_eagle_drafter(
                    eagle_repo,
                    target_model=self.model,
                    dtype=self.dtype,
                    device=self.device,
                    cache_cls=PreallocDynamicCache,
                )
                if drafter is not None:
                    cal_ids = self.encode(
                        "The strategic case for modernizing core banking systems with a small engineering team is"
                    )
                    if len(cal_ids) >= 8:
                        drafter.calibrate_against_target(self.model, cal_ids)
                    if drafter.enabled:
                        self.eagle_drafter = drafter
            except Exception:
                self.eagle_drafter = None

    @property
    def aligner(self) -> TorchAligner | VocabSimplexAligner:
        if self._aligner is None:
            cfg = self.model.config
            is_moe = int(getattr(cfg, "n_routed_experts", 0) or 0) > 1
            embed_mod = self.model.get_input_embeddings()
            out_mod = self.model.get_output_embeddings()
            untied = bool(
                not getattr(cfg, "tie_word_embeddings", False)
                and out_mod is not None
                and out_mod.weight is not embed_mod.weight
            )
            if is_moe or untied:
                special_forbid = list(self.forbid_ids) + list(self.eos_token_ids)
                for attr in ("bos_token_id", "pad_token_id"):
                    tid = getattr(self.tokenizer, attr, None)
                    if tid is not None:
                        special_forbid.append(int(tid))
                self._aligner = VocabSimplexAligner(
                    self.model,
                    top_k=32,
                    temperature=0.7,
                    forbid_ids=special_forbid,
                )
            else:
                self._aligner = fit_torch_aligner(
                    self.model,
                    device=self.device,
                    cache_dir=self.cache_dir,
                    checkpoint_path=self.checkpoint_path if self.checkpoint_path.is_dir() else None,
                    model_id=self.model_id,
                )
        return self._aligner

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def chat_template_parts(self) -> tuple[str, str]:
        marker = "__SWARM_PROBLEM_CONTENT__"
        messages = [{"role": "user", "content": marker}]
        template = None
        for kwargs in (
            {"enable_thinking": False},
            {"reasoning_effort": "none"},
            {},
        ):
            try:
                template = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kwargs
                )
                break
            except TypeError:
                continue
        if not template or marker not in template:
            return "", "\n"
        prefix, suffix = template.split(marker, 1)
        return prefix, suffix

    def latent_think_prefix_ids(self) -> list[int]:
        """Assistant-turn + thinking-open tokens so continuous latent steps sample the reasoning manifold."""
        if self._latent_think_ids is not None:
            return list(self._latent_think_ids)
        marker = "__SWARM_PROBLEM_CONTENT__"
        messages = [{"role": "user", "content": marker}]
        template = None
        for kwargs in (
            {"reasoning_effort": "high"},
            {"enable_thinking": True},
            {},
        ):
            try:
                template = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kwargs
                )
                break
            except TypeError:
                continue
        if not template or marker not in template:
            self._latent_think_ids = []
            return []
        think_suffix = template.split(marker, 1)[1]
        # If the template didn't emit a thinking opener, append the model's native single-token opener when present.
        if "[THINK]" not in think_suffix and "<think>" not in think_suffix:
            if len(self.encode("[THINK]")) == 1:
                think_suffix = think_suffix + "[THINK]"
            elif len(self.encode("<think>")) == 1:
                think_suffix = think_suffix + "<think>\n"
        self._latent_think_ids = self.encode(think_suffix)
        return list(self._latent_think_ids)

    def latent_relay_transition_ids(self) -> list[int]:
        """Turn boundary separating sequential latent relay stages (closes thinking + opens next role prompt)."""
        if self._latent_relay_sep_ids is not None:
            return list(self._latent_relay_sep_ids)
        prefix, _ = self.chat_template_parts()
        close_tag = ""
        if len(self.encode("[/THINK]")) == 1:
            close_tag = "[/THINK]"
        elif len(self.encode("</think>")) == 1:
            close_tag = "</think>"
        # Strip leading BOS if present in prefix so mid-sequence relay transitions stay clean.
        bos = getattr(self.tokenizer, "bos_token", None) or ""
        user_open = prefix[len(bos):] if (bos and prefix.startswith(bos)) else prefix
        sep_text = f"{close_tag}\n{user_open}" if (close_tag or user_open) else "\n\n"
        self._latent_relay_sep_ids = self.encode(sep_text)
        return list(self._latent_relay_sep_ids)

    def check_length(self, length: int) -> None:
        if length > self.context_length:
            raise ValueError(
                f"Need {length} context positions, checkpoint supports {self.context_length}. "
                "Shorten the problem or reduce --keep / --max-tokens."
            )

    def seed(self, value: int) -> None:
        torch.manual_seed(int(value))
        self._rng = np.random.default_rng(int(value))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(value))

    def reset_peak_memory(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_bytes(self) -> int:
        if self.device.type == "cuda":
            return int(torch.cuda.max_memory_allocated(self.device))
        return 0

    def release_block(self, block: Any) -> None:
        if isinstance(block, TorchBlock):
            block.keys.clear()
            block.values.clear()

    def clear_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _safe_batch_size(self, max_seq_len: int, requested: int) -> int:
        """Bound microbatch size so peak KV allocation never pushes 128 GB unified memory into swap."""
        if self.device.type != "cuda" or requested <= 1 or self._kv_bytes_per_token <= 0:
            return max(1, requested)
        per_row = max(1, int(max_seq_len)) * self._kv_bytes_per_token
        return min(requested, max(1, self.max_batch_kv_bytes // per_row))

    def _assemble(self, blocks: Sequence[TorchBlock], *, extra_capacity: int = 64) -> PreallocDynamicCache:
        """Assemble relocated blocks directly into a single PreallocDynamicCache without intermediate copies."""
        non_empty = [b for b in blocks if b.length > 0]
        if not non_empty:
            return PreallocDynamicCache(extra_capacity=extra_capacity)

        spans: list[tuple[TorchBlock, int, int, int]] = []
        cursor = 0
        for blk in non_empty:
            spans.append((blk, cursor, cursor + blk.length, cursor - blk.origin))
            cursor += blk.length

        cache = PreallocDynamicCache(extra_capacity=extra_capacity)
        cap = cursor + cache._extra_capacity
        for layer_idx in range(self.num_layers):
            k0 = non_empty[0].keys[layer_idx]
            v0 = non_empty[0].values[layer_idx]
            layer = PreallocLayerCache.empty(
                1,
                int(k0.shape[1]),
                cursor,
                int(k0.shape[-1]),
                int(v0.shape[-1]),
                cap,
                dtype=k0.dtype,
                device=k0.device,
            )
            for blk, dst_start, dst_end, delta in spans:
                rot_k = rotate_cached_keys_torch(
                    blk.keys[layer_idx],
                    delta,
                    rope_theta=self.rope_theta,
                    partial_rotary_factor=self.partial_rotary_factor,
                    inv_freq=self.rope_inv_freq,
                    rope_slice_start=self.rope_slice_start,
                )
                layer._k_buf[:, :, dst_start:dst_end, :].copy_(rot_k)
                layer._v_buf[:, :, dst_start:dst_end, :].copy_(blk.values[layer_idx])
                del rot_k
            cache.layers.append(layer)
        return cache

    def _build_left_padded_cache(
        self,
        blocks_list: Sequence[Sequence[TorchBlock]],
        extra_capacity: int,
    ) -> tuple[PreallocDynamicCache, list[int], int]:
        """Build a left-padded batched PreallocDynamicCache in one allocation (eliminating 3x copy peaks)."""
        row_blocks = [[b for b in pb if b.length > 0] for pb in blocks_list]
        pref_lens = [sum(b.length for b in pb) for pb in row_blocks]
        max_pref = max(pref_lens, default=0)
        b_size = len(blocks_list)
        if max_pref == 0:
            return PreallocDynamicCache(extra_capacity=extra_capacity), pref_lens, 0

        sample_blk = next(b for pb in row_blocks for b in pb)
        row_spans: list[tuple[int, list[tuple[TorchBlock, int, int, int]]]] = []
        for pb, pl in zip(row_blocks, pref_lens):
            lp = max_pref - pl
            spans: list[tuple[TorchBlock, int, int, int]] = []
            cursor = 0
            for blk in pb:
                spans.append((blk, lp + cursor, lp + cursor + blk.length, cursor - blk.origin))
                cursor += blk.length
            row_spans.append((lp, spans))

        cache = PreallocDynamicCache(extra_capacity=extra_capacity)
        cap = max_pref + cache._extra_capacity
        for layer_idx in range(self.num_layers):
            k0 = sample_blk.keys[layer_idx]
            v0 = sample_blk.values[layer_idx]
            layer = PreallocLayerCache.empty(
                b_size,
                int(k0.shape[1]),
                max_pref,
                int(k0.shape[-1]),
                int(v0.shape[-1]),
                cap,
                dtype=k0.dtype,
                device=self.device,
            )
            for row_i, (lp, spans) in enumerate(row_spans):
                if lp > 0:
                    layer._k_buf[row_i, :, :lp, :].zero_()
                    layer._v_buf[row_i, :, :lp, :].zero_()
                for blk, dst_start, dst_end, delta in spans:
                    rot_k = rotate_cached_keys_torch(
                        blk.keys[layer_idx],
                        delta,
                        rope_theta=self.rope_theta,
                        partial_rotary_factor=self.partial_rotary_factor,
                        inv_freq=self.rope_inv_freq,
                        rope_slice_start=self.rope_slice_start,
                    )
                    layer._k_buf[row_i : row_i + 1, :, dst_start:dst_end, :].copy_(rot_k)
                    layer._v_buf[row_i : row_i + 1, :, dst_start:dst_end, :].copy_(blk.values[layer_idx])
                    del rot_k
            cache.layers.append(layer)
        return cache, pref_lens, max_pref

    def _prefill_batched(
        self,
        batch_cache: PreallocDynamicCache,
        ids_list: Sequence[Sequence[int]],
        pref_lens: Sequence[int],
        max_pref: int,
        *,
        chunk: int = 512,
        stop_event: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunked left-padded prefill returning `(last_hidden [B, 1, D], attn_mask [B, max_pref + max_seq])`."""
        b_size = len(ids_list)
        seq_lens = [len(ids) for ids in ids_list]
        max_seq = max(seq_lens)
        full_ids = torch.zeros((b_size, max_seq), dtype=torch.long, device=self.device)
        full_mask = torch.zeros((b_size, max_pref + max_seq), dtype=torch.long, device=self.device)
        full_pos = torch.zeros((b_size, max_seq), dtype=torch.long, device=self.device)
        for row_i, seq in enumerate(ids_list):
            pl = pref_lens[row_i]
            sl = len(seq)
            lp = max_pref - pl
            full_ids[row_i, :sl] = torch.tensor(seq, dtype=torch.long, device=self.device)
            if pl > 0:
                full_mask[row_i, lp:max_pref] = 1
            full_mask[row_i, max_pref : max_pref + sl] = 1
            full_pos[row_i, :] = torch.arange(pl, pl + max_seq, dtype=torch.long, device=self.device)

        h_last = torch.empty((b_size, 1, self.hidden_size), dtype=self.dtype, device=self.device)
        with torch.no_grad():
            for off in range(0, max_seq, chunk):
                _check_stop(stop_event)
                end = min(off + chunk, max_seq)
                out = self.model.model(
                    input_ids=full_ids[:, off:end],
                    attention_mask=full_mask[:, : max_pref + end],
                    position_ids=full_pos[:, off:end],
                    past_key_values=batch_cache,
                    use_cache=True,
                )
                hs = out.last_hidden_state
                for row_i, sl in enumerate(seq_lens):
                    target = sl - 1
                    if off <= target < end:
                        h_last[row_i, 0, :] = hs[row_i, target - off, :]
        return h_last, full_mask

    def _extract_block(
        self, cache: DynamicCache, start: int, end: int | None = None, origin: int | None = None
    ) -> TorchBlock:
        seq_end = cache.get_seq_length() if end is None else end
        ks: list[torch.Tensor] = []
        vs: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            k, v = _get_layer_kv(cache, layer_idx)
            ks.append(k[:, :, start:seq_end, :].contiguous().clone())
            vs.append(v[:, :, start:seq_end, :].contiguous().clone())
        return TorchBlock(origin=start if origin is None else origin, keys=ks, values=vs)

    def _prefill(
        self, cache: PreallocDynamicCache, ids: Sequence[int], chunk: int = 512, *, stop_event: Any = None
    ) -> torch.Tensor:
        if not ids:
            raise ValueError("Cannot prefill an empty prompt")
        hidden = None
        with torch.no_grad():
            for off in range(0, len(ids), chunk):
                _check_stop(stop_event)
                part = ids[off : off + chunk]
                cur = cache.get_seq_length()
                inp = torch.tensor([part], dtype=torch.long, device=self.device)
                pos = torch.arange(cur, cur + len(part), dtype=torch.long, device=self.device).unsqueeze(0)
                out = self.model.model(
                    input_ids=inp,
                    position_ids=pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                hidden = out.last_hidden_state[:, -1:, :]
        assert hidden is not None
        return hidden

    def append(self, blocks: Sequence[TorchBlock], ids: Sequence[int]) -> TorchBlock:
        start = sum(b.length for b in blocks)
        self.check_length(start + len(ids))
        cache = self._assemble(blocks, extra_capacity=len(ids) + 16)
        self._prefill(cache, ids)
        blk = self._extract_block(cache, start)
        del cache
        return blk

    def _prefill_batched_stage(
        self,
        batch_cache: PreallocDynamicCache,
        attn_mask: torch.Tensor,
        cur_pos: list[int],
        ids_list: Sequence[Sequence[int]],
        *,
        chunk: int = 512,
        stop_event: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Chunked batched prefill appending a variable-length stage prompt onto an existing cache + mask."""
        b_size = len(ids_list)
        seq_lens = [len(ids) for ids in ids_list]
        max_seq = max(seq_lens)
        cache_start = batch_cache.get_seq_length()
        stage_ids = torch.zeros((b_size, max_seq), dtype=torch.long, device=self.device)
        stage_mask = torch.zeros((b_size, max_seq), dtype=torch.long, device=self.device)
        stage_pos = torch.zeros((b_size, max_seq), dtype=torch.long, device=self.device)
        for row_i, seq in enumerate(ids_list):
            sl = len(seq)
            if sl > 0:
                stage_ids[row_i, :sl] = torch.tensor(seq, dtype=torch.long, device=self.device)
                stage_mask[row_i, :sl] = 1
            stage_pos[row_i, :] = torch.arange(cur_pos[row_i], cur_pos[row_i] + max_seq, dtype=torch.long, device=self.device)

        full_mask = torch.cat([attn_mask, stage_mask], dim=1)
        h_last = torch.empty((b_size, 1, self.hidden_size), dtype=self.dtype, device=self.device)
        with torch.no_grad():
            for off in range(0, max_seq, chunk):
                _check_stop(stop_event)
                end = min(off + chunk, max_seq)
                out = self.model.model(
                    input_ids=stage_ids[:, off:end],
                    attention_mask=full_mask[:, : cache_start + end],
                    position_ids=stage_pos[:, off:end],
                    past_key_values=batch_cache,
                    use_cache=True,
                )
                hs = out.last_hidden_state
                for row_i, sl in enumerate(seq_lens):
                    target = sl - 1
                    if off <= target < end:
                        h_last[row_i, 0, :] = hs[row_i, target - off, :]
        return h_last, full_mask, cache_start

    @staticmethod
    def _coalesce_step_runs(step_records: Sequence[tuple[int, int]], kept_indices: Sequence[int]) -> list[tuple[int, int, int]]:
        """Coalesce kept `(cache_col, rot_pos)` latent steps into contiguous `(col_start, length, rot_start)` runs."""
        if not kept_indices:
            return []
        runs: list[tuple[int, int, int]] = []
        run_col, run_rot = step_records[kept_indices[0]]
        run_len = 1
        for idx in kept_indices[1:]:
            col, rot = step_records[idx]
            if col == run_col + run_len and rot == run_rot + run_len:
                run_len += 1
            else:
                runs.append((run_col, run_len, run_rot))
                run_col, run_rot, run_len = col, rot, 1
        runs.append((run_col, run_len, run_rot))
        return runs

    def _pack_row_kv_segments(
        self,
        cache: DynamicCache,
        row_i: int,
        segments: Sequence[tuple[int, int, int]],
    ) -> TorchBlock:
        """Extract `(cache_col, length, rot_origin)` segments into one RoPE-contiguous `TorchBlock`."""
        non_empty = [(col, length, rot) for col, length, rot in segments if length > 0]
        if not non_empty:
            return TorchBlock(origin=0, keys=[], values=[])
        target_origin = non_empty[0][2]
        ks_row: list[torch.Tensor] = []
        vs_row: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            bk, bv = _get_layer_kv(cache, layer_idx)
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            cursor = 0
            for col, length, rot_orig in non_empty:
                k_seg = bk[row_i : row_i + 1, :, col : col + length, :]
                v_seg = bv[row_i : row_i + 1, :, col : col + length, :]
                delta = (target_origin + cursor) - rot_orig
                if delta != 0:
                    k_seg = rotate_cached_keys_torch(
                        k_seg,
                        delta,
                        rope_theta=self.rope_theta,
                        partial_rotary_factor=self.partial_rotary_factor,
                        inv_freq=self.rope_inv_freq,
                        rope_slice_start=self.rope_slice_start,
                    )
                k_parts.append(k_seg)
                v_parts.append(v_seg)
                cursor += length
            k_cat = k_parts[0].contiguous().clone() if len(k_parts) == 1 else torch.cat(k_parts, dim=2).contiguous().clone()
            v_cat = v_parts[0].contiguous().clone() if len(v_parts) == 1 else torch.cat(v_parts, dim=2).contiguous().clone()
            ks_row.append(k_cat)
            vs_row.append(v_cat)
        return TorchBlock(origin=target_origin, keys=ks_row, values=vs_row)

    def reason_relay_batch(
        self,
        prefixes: Sequence[Sequence[TorchBlock]],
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
    ) -> list[TorchTrace]:
        """Run batched single- or multi-stage sequential latent relays in GPU microbatches.

        Each row executes `len(stage_steps)` sequential stages on the same growing KV cache (zero
        inter-stage RoPE rotation). Supports assistant/`[THINK]` framing, free simplex-entropy +
        cosine-drift early halting, latent-only KV slicing, and RoPE-consistent step deduplication.
        """
        if not stage_steps or any(s < 1 for s in stage_steps):
            raise ValueError("Latent reasoning requires at least one step per stage")
        if len(prefixes) != len(stage_focus_ids_list):
            raise ValueError("prefixes and stage_focus_ids_list must have equal length")
        if latent_framing not in ("user", "think"):
            raise ValueError("latent_framing must be 'user' or 'think'")
        num_stages = len(stage_steps)
        for row_stages in stage_focus_ids_list:
            if len(row_stages) != num_stages:
                raise ValueError("Every row must provide focus prompts for every relay stage")
            if any(not f for f in row_stages):
                raise ValueError("Focus prompt must encode to at least one token")

        open_ids = self.latent_think_prefix_ids() if latent_framing == "think" else []
        sep_ids = self.latent_relay_transition_ids() if (latent_framing == "think" and num_stages > 1) else []
        open_len = len(open_ids)
        sep_len = len(sep_ids)
        total_step_cap = sum(stage_steps)

        traces: list[TorchTrace] = []
        total = len(prefixes)
        max_est = max(
            (
                sum(b.length for b in p)
                + sum(len(f) for f in row_stages)
                + num_stages * open_len
                + max(0, num_stages - 1) * sep_len
                + total_step_cap
                + 16
                for p, row_stages in zip(prefixes, stage_focus_ids_list)
            ),
            default=total_step_cap + 16,
        )
        mb = self._safe_batch_size(max_est, self.micro_batch_size)
        aligner = self.aligner

        for start in range(0, total, mb):
            _check_stop(stop_event)
            chunk_pref = prefixes[start : min(start + mb, total)]
            chunk_stages = [[list(f) for f in row_st] for row_st in stage_focus_ids_list[start : min(start + mb, total)]]
            b_size = len(chunk_pref)

            if b_size == 1:
                pref_blocks = chunk_pref[0]
                row_stages = chunk_stages[0]
                pref_len = sum(b.length for b in pref_blocks)
                extra_tokens = (
                    sum(len(f) for f in row_stages)
                    + num_stages * open_len
                    + max(0, num_stages - 1) * sep_len
                    + total_step_cap
                )
                self.check_length(pref_len + extra_tokens)
                cache = self._assemble(pref_blocks, extra_capacity=extra_tokens + 16)
                h_sum = torch.zeros((self.hidden_size,), dtype=torch.float32, device=self.device)
                total_steps_used = 0
                cur_pos = pref_len
                segments: list[tuple[int, int, int]] = []

                with torch.no_grad():
                    for st_idx, n_steps in enumerate(stage_steps):
                        _check_stop(stop_event)
                        f_ids = row_stages[st_idx]
                        prefix_sep = sep_ids if (st_idx > 0 and sep_len > 0) else []
                        stage_prompt = prefix_sep + f_ids + open_ids
                        foc_col = cache.get_seq_length() + len(prefix_sep)
                        foc_rot = cur_pos + len(prefix_sep)
                        hidden = self._prefill(cache, stage_prompt, stop_event=stop_event)
                        cur_pos += len(stage_prompt)
                        if not latent_only:
                            segments.append((foc_col, len(f_ids), foc_rot))

                        prev_unit: torch.Tensor | None = None
                        stable_streak = 0
                        stage_min = min(max(1, int(min_steps)), n_steps)
                        step_records: list[tuple[int, int]] = []
                        step_units: list[torch.Tensor] = []

                        for s in range(n_steps):
                            _check_stop(stop_event)
                            emb, norm_ent = _align_with_metrics(aligner, hidden)
                            col = cache.get_seq_length()
                            pos = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
                            hidden = self.model.model(
                                inputs_embeds=emb,
                                position_ids=pos,
                                past_key_values=cache,
                                use_cache=True,
                            ).last_hidden_state
                            vec = hidden[0, 0, :].float()
                            h_sum.add_(vec)
                            unit = vec / torch.linalg.vector_norm(vec).clamp(min=1e-12)
                            step_records.append((col, cur_pos))
                            step_units.append(unit)
                            cur_pos += 1
                            total_steps_used += 1

                            if early_stop and (s + 1) >= stage_min:
                                low_drift = prev_unit is not None and float((1.0 - torch.dot(unit, prev_unit)).item()) < drift_threshold
                                low_ent = norm_ent is not None and float(norm_ent[0].item()) < entropy_threshold
                                if low_drift or low_ent:
                                    stable_streak += 1
                                else:
                                    stable_streak = 0
                                if stable_streak >= 2:
                                    break
                            prev_unit = unit

                        kept_idx = _select_dedup_indices(step_units, dedup_cosine)
                        segments.extend(self._coalesce_step_runs(step_records, kept_idx))

                block = self._pack_row_kv_segments(cache, 0, segments)
                mean_np = (h_sum / float(max(1, total_steps_used))).cpu().numpy().astype(np.float32)
                traces.append(TorchTrace(block=block, mean=mean_np, steps_used=total_steps_used))
                del cache, h_sum
                continue

            stage_max_lens = [
                max(len(chunk_stages[i][st]) for i in range(b_size))
                + open_len
                + (sep_len if st > 0 else 0)
                for st in range(num_stages)
            ]
            extra_cap = sum(stage_max_lens) + total_step_cap + 16
            batch_cache, pref_lens, max_pref = self._build_left_padded_cache(chunk_pref, extra_capacity=extra_cap)
            for row_i, pl in enumerate(pref_lens):
                row_extra = (
                    sum(len(f) for f in chunk_stages[row_i])
                    + num_stages * open_len
                    + max(0, num_stages - 1) * sep_len
                    + total_step_cap
                )
                self.check_length(pl + row_extra)

            attn_mask = torch.zeros((b_size, max_pref), dtype=torch.long, device=self.device)
            for row_i, pl in enumerate(pref_lens):
                if pl > 0:
                    attn_mask[row_i, max_pref - pl : max_pref] = 1

            cur_pos_list = list(pref_lens)
            h_sum = torch.zeros((b_size, self.hidden_size), dtype=torch.float32, device=self.device)
            total_steps_used = [0] * b_size
            row_segments: list[list[tuple[int, int, int]]] = [[] for _ in range(b_size)]

            with torch.no_grad():
                for st_idx, n_steps in enumerate(stage_steps):
                    _check_stop(stop_event)
                    prefix_sep = sep_ids if (st_idx > 0 and sep_len > 0) else []
                    stage_prompts = [prefix_sep + chunk_stages[row_i][st_idx] + open_ids for row_i in range(b_size)]
                    h_cur, attn_mask, stage_col_start = self._prefill_batched_stage(
                        batch_cache, attn_mask, cur_pos_list, stage_prompts, stop_event=stop_event
                    )
                    for row_i in range(b_size):
                        fl = len(chunk_stages[row_i][st_idx])
                        if not latent_only:
                            row_segments[row_i].append(
                                (stage_col_start + len(prefix_sep), fl, cur_pos_list[row_i] + len(prefix_sep))
                            )
                        cur_pos_list[row_i] += len(stage_prompts[row_i])

                    stopped = [False] * b_size
                    stable_streak = [0] * b_size
                    prev_units: list[torch.Tensor | None] = [None] * b_size
                    stage_records: list[list[tuple[int, int]]] = [[] for _ in range(b_size)]
                    stage_units: list[list[torch.Tensor]] = [[] for _ in range(b_size)]
                    stage_min = min(max(1, int(min_steps)), n_steps)

                    for s in range(n_steps):
                        _check_stop(stop_event)
                        emb, norm_ent = _align_with_metrics(aligner, h_cur)
                        col = batch_cache.get_seq_length()
                        step_mask = torch.tensor(
                            [[0 if stopped[i] else 1] for i in range(b_size)],
                            dtype=torch.long,
                            device=self.device,
                        )
                        attn_mask = torch.cat([attn_mask, step_mask], dim=1)
                        pos_t = torch.tensor(cur_pos_list, dtype=torch.long, device=self.device).unsqueeze(1)
                        out_step = self.model.model(
                            inputs_embeds=emb,
                            attention_mask=attn_mask,
                            position_ids=pos_t,
                            past_key_values=batch_cache,
                            use_cache=True,
                        )
                        h_next = out_step.last_hidden_state
                        for row_i in range(b_size):
                            if stopped[row_i]:
                                continue
                            h_cur[row_i] = h_next[row_i]
                            vec = h_next[row_i, 0, :].float()
                            h_sum[row_i].add_(vec)
                            unit = vec / torch.linalg.vector_norm(vec).clamp(min=1e-12)
                            stage_records[row_i].append((col, cur_pos_list[row_i]))
                            stage_units[row_i].append(unit)
                            cur_pos_list[row_i] += 1
                            total_steps_used[row_i] += 1

                            if early_stop and (s + 1) >= stage_min:
                                prev_u = prev_units[row_i]
                                low_drift = prev_u is not None and float((1.0 - torch.dot(unit, prev_u)).item()) < drift_threshold
                                low_ent = norm_ent is not None and float(norm_ent[row_i].item()) < entropy_threshold
                                if low_drift or low_ent:
                                    stable_streak[row_i] += 1
                                else:
                                    stable_streak[row_i] = 0
                                if stable_streak[row_i] >= 2:
                                    stopped[row_i] = True
                            prev_units[row_i] = unit

                        if early_stop and all(stopped):
                            break

                    for row_i in range(b_size):
                        kept_idx = _select_dedup_indices(stage_units[row_i], dedup_cosine)
                        row_segments[row_i].extend(self._coalesce_step_runs(stage_records[row_i], kept_idx))

            for row_i in range(b_size):
                block = self._pack_row_kv_segments(batch_cache, row_i, row_segments[row_i])
                mean_np = (h_sum[row_i] / float(max(1, total_steps_used[row_i]))).cpu().numpy().astype(np.float32)
                traces.append(TorchTrace(block=block, mean=mean_np, steps_used=total_steps_used[row_i]))
            del batch_cache, h_cur, h_sum, attn_mask

        return traces

    def reason_batch(
        self,
        prefixes: Sequence[Sequence[TorchBlock]],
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
    ) -> list[TorchTrace]:
        """Run single-stage latent reasoning trajectories in left-padded GPU microbatches."""
        return self.reason_relay_batch(
            prefixes,
            [[f] for f in focus_ids_list],
            [steps],
            latent_framing=latent_framing,
            latent_only=latent_only,
            early_stop=early_stop,
            min_steps=min_steps,
            drift_threshold=drift_threshold,
            entropy_threshold=entropy_threshold,
            dedup_cosine=dedup_cosine,
            stop_event=stop_event,
        )

    def decode(
        self,
        blocks: Sequence[TorchBlock],
        ids: Sequence[int],
        max_tokens: int,
        temperature: float,
        *,
        source_token_pools: Sequence[Sequence[int]] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[str, bool], None] | None = None,
        stop_event: Any = None,
    ) -> tuple[str, int, int, bool]:
        """Single-stream decode with lossless EAGLE-3 + prompt-lookup speculative acceleration when available."""
        start = sum(b.length for b in blocks) + len(ids)
        self.check_length(start + max_tokens)
        cache = self._assemble(blocks, extra_capacity=len(ids) + max_tokens + 24)
        out_head = self.model.get_output_embeddings()
        if out_head is None:
            out_head = self.model.get_input_embeddings()

        eagle = self.eagle_drafter if (self.eagle_drafter is not None and self.eagle_drafter.enabled) else None
        t0 = perf_counter()

        # Prefill instruction ids (capture full hidden trajectory if seeding EAGLE).
        with torch.no_grad():
            if eagle is not None and len(ids) <= 512:
                _check_stop(stop_event)
                cur = cache.get_seq_length()
                inp0 = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
                pos0 = torch.arange(cur, cur + len(ids), dtype=torch.long, device=self.device).unsqueeze(0)
                h_all = self.model.model(
                    input_ids=inp0, position_ids=pos0, past_key_values=cache, use_cache=True
                ).last_hidden_state
                last_hidden = h_all[:, -1:, :]
                eagle.reset_state(max_tokens=len(ids) + max_tokens + 64)
                if len(ids) >= 2:
                    eagle.advance(inp0[:, 1:], h_all[:, :-1, :])
            else:
                last_hidden = self._prefill(cache, ids, stop_event=stop_event)
                if eagle is not None:
                    eagle.reset_state(max_tokens=max_tokens + 64)

            first_tok = _gpu_sample_token(
                out_head(last_hidden[:, -1, :])[0],
                temperature=temperature,
                top_p=0.9,
                top_k=40,
                forbid_ids=self.forbid_ids,
            )

        preview = DraftPreview(self.tokenizer, on_preview) if on_preview else None
        if first_tok in self.eos_token_ids:
            if preview:
                preview.update([], finished=True)
            del cache
            return "", start, 0, False

        output: list[int] = [first_tok]
        finished = False
        cur_token = first_tok
        last_reported = 0

        # Speculative prompt-lookup (seeded with parent drafts in revision rounds) + EAGLE-3.
        has_pools = bool(source_token_pools and any(len(p) >= 5 for p in source_token_pools))
        use_spec = eagle is not None or has_pools or (self.device.type == "cuda" and max_tokens >= 32)
        lookup = PromptLookupIndex(ngram=4) if use_spec else None
        if lookup is not None:
            if source_token_pools:
                for pool in source_token_pools:
                    lookup.add_sequence(pool)
            lookup.add_sequence(ids)
        history = list(ids[-8:]) + [first_tok]

        with torch.no_grad():
            while len(output) < max_tokens:
                _check_stop(stop_event)
                if preview:
                    preview.update(output)
                if on_progress and len(output) - last_reported >= 24:
                    last_reported = len(output)
                    rate = len(output) / max(1e-3, perf_counter() - t0)
                    on_progress(f"{len(output)} tok · {rate:.1f} tok/s")

                remaining = max_tokens - len(output)
                draft: list[int] = []
                if use_spec and remaining > 2:
                    k_max = min(5, remaining - 1)
                    if lookup is not None:
                        draft = lookup.propose(history, max_draft=k_max)
                    if not draft and eagle is not None:
                        draft = eagle.propose(cur_token, last_hidden, k_draft=k_max)

                cur_cache_len = cache.get_seq_length()
                if not draft:
                    step_in = torch.tensor([[cur_token]], dtype=torch.long, device=self.device)
                    step_pos = torch.tensor([[cur_cache_len]], dtype=torch.long, device=self.device)
                    h_step = self.model.model(
                        input_ids=step_in,
                        position_ids=step_pos,
                        past_key_values=cache,
                        use_cache=True,
                    ).last_hidden_state
                    nxt = _gpu_sample_token(
                        out_head(h_step[0, 0, :]),
                        temperature=temperature,
                        top_p=0.9,
                        top_k=40,
                        forbid_ids=self.forbid_ids,
                    )
                    if eagle is not None:
                        eagle.advance(step_in, last_hidden)
                    last_hidden = h_step
                    if nxt in self.eos_token_ids:
                        finished = True
                        break
                    output.append(nxt)
                    history.append(nxt)
                    cur_token = nxt
                    if lookup is not None and len(history) >= 20 and len(output) % 8 == 0:
                        lookup.add_sequence(history[-28:])
                    continue

                # Verify k draft tokens in a single target forward pass.
                k_len = len(draft)
                spec_in = torch.tensor([[cur_token, *draft]], dtype=torch.long, device=self.device)
                spec_pos = torch.arange(
                    cur_cache_len, cur_cache_len + k_len + 1, dtype=torch.long, device=self.device
                ).unsqueeze(0)
                h_spec = self.model.model(
                    input_ids=spec_in,
                    position_ids=spec_pos,
                    past_key_values=cache,
                    use_cache=True,
                ).last_hidden_state
                logits_spec = out_head(h_spec[0])

                accepted = 0
                replacement: int | None = None
                for j in range(k_len):
                    cand = draft[j]
                    idxs_j, probs_j = _gpu_warped_topk(
                        logits_spec[j], temperature=temperature, top_p=0.9, top_k=40, forbid_ids=self.forbid_ids
                    )
                    match = idxs_j == cand
                    p_cand = float(probs_j[match][0].item()) if bool(match.any().item()) else 0.0
                    if float(self._rng.random()) < p_cand:
                        accepted += 1
                        if cand in self.eos_token_ids:
                            finished = True
                            break
                        output.append(cand)
                        history.append(cand)
                        if len(output) >= max_tokens:
                            break
                    else:
                        residual = torch.where(match, torch.zeros_like(probs_j), probs_j)
                        res_sum = float(residual.sum().item())
                        if res_sum > 0.0:
                            pick = torch.multinomial(residual / res_sum, num_samples=1)
                            replacement = int(idxs_j[pick[0]].item())
                        else:
                            replacement = int(idxs_j[0].item())
                        break

                if finished or len(output) >= max_tokens:
                    unused = k_len - accepted
                    if unused > 0:
                        cache.crop(cache.get_seq_length() - unused)
                    break

                if eagle is not None:
                    n_ver = accepted + 1
                    ver_h = last_hidden if n_ver == 1 else torch.cat([last_hidden, h_spec[:, :accepted, :]], dim=1)
                    eagle.advance(spec_in[:, :n_ver], ver_h)

                if accepted < k_len:
                    cache.crop(cache.get_seq_length() - (k_len - accepted))
                    last_hidden = h_spec[:, accepted : accepted + 1, :]
                    assert replacement is not None
                    if replacement in self.eos_token_ids:
                        finished = True
                        break
                    output.append(replacement)
                    history.append(replacement)
                    cur_token = replacement
                else:
                    last_hidden = h_spec[:, k_len : k_len + 1, :]
                    bonus = _gpu_sample_token(
                        logits_spec[k_len],
                        temperature=temperature,
                        top_p=0.9,
                        top_k=40,
                        forbid_ids=self.forbid_ids,
                    )
                    if bonus in self.eos_token_ids:
                        finished = True
                        break
                    output.append(bonus)
                    history.append(bonus)
                    cur_token = bonus

                if lookup is not None and len(history) >= 20:
                    lookup.add_sequence(history[-28:])

        del cache
        if preview:
            preview.update(output, finished=True)
        text = self.tokenizer.decode(output, skip_special_tokens=True).strip()
        return text, start, len(output), not finished

    def decode_batch(
        self,
        blocks_list: Sequence[Sequence[TorchBlock]],
        ids_list: Sequence[Sequence[int]],
        max_tokens: int,
        temperature: float | Sequence[float],
        *,
        source_token_pools_list: Sequence[Sequence[Sequence[int]]] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[int, str, bool], None] | None = None,
        stop_event: Any = None,
    ) -> list[tuple[str, int, int, bool]]:
        """Length-grouped parallel left-padded decode; falls back to speculative B=1 only when B=2 exceeds KV budget."""
        if len(blocks_list) != len(ids_list):
            raise ValueError("blocks_list and ids_list must have equal length")
        total = len(blocks_list)
        if total == 0:
            return []
        temps = [float(temperature)] * total if isinstance(temperature, (int, float)) else [float(t) for t in temperature]
        if len(temps) != total:
            raise ValueError("temperature sequence must match blocks_list length")
        pools_list: list[Sequence[Sequence[int]] | None] = (
            list(source_token_pools_list) if source_token_pools_list is not None else [None] * total
        )
        est_lens = [
            sum(b.length for b in blks) + len(ids) + max_tokens + 16
            for blks, ids in zip(blocks_list, ids_list)
        ]
        chunks = _pack_decode_chunks(
            est_lens,
            max_batch=self.micro_batch_size,
            kv_bytes_per_token=self._kv_bytes_per_token,
            max_batch_kv_bytes=self.max_batch_kv_bytes,
            enforce_kv_budget=self.device.type == "cuda",
        )
        self.clear_cache()

        results: list[tuple[str, int, int, bool] | None] = [None] * total
        out_head = self.model.get_output_embeddings()
        if out_head is None:
            out_head = self.model.get_input_embeddings()
        eos_dummy = next(iter(self.eos_token_ids), 0)

        num_chunks = len(chunks)
        for chunk_idx, row_indices in enumerate(chunks, start=1):
            _check_stop(stop_event)
            chunk_blks = [blocks_list[i] for i in row_indices]
            chunk_ids = [list(ids_list[i]) for i in row_indices]
            chunk_temps = [temps[i] for i in row_indices]
            b_size = len(row_indices)

            if b_size == 1:
                orig_idx = row_indices[0]
                cb = (
                    (lambda msg, i=orig_idx + 1: on_progress(f"draft {i}/{total} (speculative) · {msg}"))
                    if on_progress
                    else None
                )
                results[orig_idx] = self.decode(
                    chunk_blks[0],
                    chunk_ids[0],
                    max_tokens,
                    chunk_temps[0],
                    source_token_pools=pools_list[orig_idx],
                    on_progress=cb,
                    on_preview=partial(on_preview, orig_idx) if on_preview else None,
                    stop_event=stop_event,
                )
                continue

            max_ins = max(len(x) for x in chunk_ids)
            batch_cache, pref_lens, max_pref = self._build_left_padded_cache(
                chunk_blks, extra_capacity=max_ins + max_tokens + 16
            )
            starts = [pl + len(ids) for pl, ids in zip(pref_lens, chunk_ids)]
            for s in starts:
                self.check_length(s + max_tokens)

            t0 = perf_counter()
            h_last, attn_mask = self._prefill_batched(
                batch_cache, chunk_ids, pref_lens, max_pref, stop_event=stop_event
            )
            outputs: list[list[int]] = [[] for _ in range(b_size)]
            finished = [False] * b_size
            cur_tokens = [eos_dummy] * b_size
            previews = [
                DraftPreview(self.tokenizer, partial(on_preview, orig_i)) for orig_i in row_indices
            ] if on_preview else []

            with torch.no_grad():
                logits_0 = out_head(h_last[:, 0, :])
                for row_i in range(b_size):
                    tok = _gpu_sample_token(
                        logits_0[row_i],
                        temperature=chunk_temps[row_i],
                        top_p=0.9,
                        top_k=40,
                        forbid_ids=self.forbid_ids,
                    )
                    if tok in self.eos_token_ids:
                        finished[row_i] = True
                    else:
                        outputs[row_i].append(tok)
                        cur_tokens[row_i] = tok
                    if previews:
                        previews[row_i].update(outputs[row_i], finished=finished[row_i])

                cur_pos = torch.tensor(starts, dtype=torch.long, device=self.device).unsqueeze(1)
                for step in range(max_tokens - 1):
                    if all(finished):
                        break
                    _check_stop(stop_event)
                    inp = torch.tensor([[t] for t in cur_tokens], dtype=torch.long, device=self.device)
                    attn_mask = torch.cat(
                        [attn_mask, torch.ones((b_size, 1), dtype=torch.long, device=self.device)],
                        dim=1,
                    )
                    out = self.model.model(
                        input_ids=inp,
                        attention_mask=attn_mask,
                        position_ids=cur_pos + step,
                        past_key_values=batch_cache,
                        use_cache=True,
                    )
                    logits_b = out_head(out.last_hidden_state[:, 0, :])
                    for row_i in range(b_size):
                        if finished[row_i]:
                            continue
                        tok = _gpu_sample_token(
                            logits_b[row_i],
                            temperature=chunk_temps[row_i],
                            top_p=0.9,
                            top_k=40,
                            forbid_ids=self.forbid_ids,
                        )
                        if tok in self.eos_token_ids:
                            finished[row_i] = True
                            cur_tokens[row_i] = eos_dummy
                        else:
                            outputs[row_i].append(tok)
                            cur_tokens[row_i] = tok
                        if previews:
                            previews[row_i].update(outputs[row_i], finished=finished[row_i])

                    if on_progress and (step + 1) % 24 == 0:
                        gen_total = sum(len(o) for o in outputs)
                        rate = gen_total / max(1e-3, perf_counter() - t0)
                        active_n = sum(1 for f in finished if not f)
                        batch_tag = f"batch {chunk_idx}/{num_chunks} · " if num_chunks > 1 else ""
                        on_progress(
                            f"{batch_tag}{b_size} drafts in parallel ({active_n} active) · {gen_total} tok · {rate:.1f} tok/s"
                        )

            del batch_cache, h_last, attn_mask
            self.clear_cache()
            for row_i, orig_idx in enumerate(row_indices):
                if previews:
                    previews[row_i].update(outputs[row_i], finished=True)
                text = self.tokenizer.decode(outputs[row_i], skip_special_tokens=True).strip()
                results[orig_idx] = (text, starts[row_i], len(outputs[row_i]), not finished[row_i])

        return [r for r in results if r is not None]

    def compare_pair(
        self,
        brief: TorchBlock,
        suffix: str,
        first_text: str,
        second_text: str,
        steps: int,
        instruction: str,
        *,
        on_reads: ReviewObserver | None = None,
        stop_event: Any = None,
    ) -> float:
        return self.compare_pairs_batch(
            brief,
            [(first_text, second_text)],
            steps,
            instruction,
            suffix,
            on_reads=on_reads,
            stop_event=stop_event,
        )[0]

    def compare_pairs_batch(
        self,
        brief: TorchBlock,
        pairs: Sequence[tuple[str, str]],
        steps: int,
        instruction: str,
        suffix: str,
        *,
        on_progress: Callable[[str], None] | None = None,
        on_reads: ReviewObserver | None = None,
        stop_event: Any = None,
    ) -> list[float]:
        """Evaluate pairwise comparisons in both orders, caching `brief + Candidate A` KV across matchups."""
        if not pairs:
            return []
        verdict_ids = self.encode("\nWhich candidate is better? Answer with A or B." + suffix)
        v_len = len(verdict_ids)

        # Group directed reads by Candidate A so `brief + Candidate A` is prefilled only ONCE per draft.
        a_prefix_cache: dict[str, list[int]] = {}
        b_suffix_cache: dict[str, list[int]] = {}
        grouped: dict[str, list[tuple[int, list[int]]]] = {}
        total_tasks = len(pairs) * 2
        for pair_idx, (first_text, second_text) in enumerate(pairs):
            for order_idx, (a_text, b_text) in enumerate(((first_text, second_text), (second_text, first_text))):
                a_ids = a_prefix_cache.get(a_text)
                if a_ids is None:
                    a_ids = self.encode(f"\n\nCandidate A:\n{a_text}")
                    a_prefix_cache[a_text] = a_ids
                b_ids = b_suffix_cache.get(b_text)
                if b_ids is None:
                    b_ids = self.encode(f"\n\nCandidate B:\n{b_text}" + instruction)
                    b_suffix_cache[b_text] = b_ids
                self.check_length(brief.length + len(a_ids) + len(b_ids) + steps + v_len)
                task_idx = 2 * pair_idx + order_idx
                grouped.setdefault(a_text, []).append((task_idx, b_ids))

        aligner = self.aligner if steps > 0 else None
        scores = ReviewScores(on_reads)
        raw_map: dict[int, float] = {}
        next_emit = 0

        def _flush_contiguous() -> None:
            nonlocal next_emit
            ready_vals: list[float] = []
            while next_emit in raw_map:
                ready_vals.append(raw_map.pop(next_emit))
                next_emit += 1
            if ready_vals:
                scores.begin(len(ready_vals))
                scores.finish(ready_vals)

        self.clear_cache()
        verdict_t = torch.tensor(verdict_ids, dtype=torch.long, device=self.device)
        v_offsets = torch.arange(v_len, dtype=torch.long, device=self.device).unsqueeze(0)
        done_reads = 0
        total_groups = len(grouped)

        def _score_suffix_batch(
            base_cache: PreallocDynamicCache,
            base_len: int,
            suffix_chunks: list[list[int]],
            *,
            reuse_in_place: bool,
        ) -> list[float]:
            b_size = len(suffix_chunks)
            pref_lens = [base_len] * b_size
            with torch.no_grad():
                if steps == 0:
                    combined = [seq + verdict_ids for seq in suffix_chunks]
                    h_verdict, attn_mask = self._prefill_batched(
                        base_cache, combined, pref_lens, base_len, stop_event=stop_event
                    )
                    logits = h_verdict[:, 0, :].float() @ self.label_weights.T
                else:
                    h_cur, attn_mask = self._prefill_batched(
                        base_cache, suffix_chunks, pref_lens, base_len, stop_event=stop_event
                    )
                    cur_pos = torch.tensor(
                        [base_len + len(x) for x in suffix_chunks], dtype=torch.long, device=self.device
                    ).unsqueeze(1)
                    for step in range(steps):
                        _check_stop(stop_event)
                        emb = aligner(h_cur)
                        attn_mask = torch.cat(
                            [attn_mask, torch.ones((b_size, 1), dtype=torch.long, device=self.device)],
                            dim=1,
                        )
                        h_cur = self.model.model(
                            inputs_embeds=emb,
                            attention_mask=attn_mask,
                            position_ids=cur_pos + step,
                            past_key_values=base_cache,
                            use_cache=True,
                        ).last_hidden_state

                    v_in = verdict_t.unsqueeze(0).expand(b_size, v_len)
                    v_pos = (cur_pos + steps) + v_offsets
                    attn_mask = torch.cat(
                        [attn_mask, torch.ones((b_size, v_len), dtype=torch.long, device=self.device)],
                        dim=1,
                    )
                    h_verdict = self.model.model(
                        input_ids=v_in,
                        attention_mask=attn_mask,
                        position_ids=v_pos,
                        past_key_values=base_cache,
                        use_cache=True,
                    ).last_hidden_state
                    logits = h_verdict[:, -1, :].float() @ self.label_weights.T
                diff = (logits[:, 0] - logits[:, 1]).cpu().tolist()
            if reuse_in_place:
                base_cache.crop(base_len)
            return [float(x) for x in diff]

        for g_idx, (a_text, partners) in enumerate(grouped.items(), start=1):
            _check_stop(stop_event)
            a_ids = a_prefix_cache[a_text]
            max_b_len = max(len(b_ids) for _, b_ids in partners)
            base_len = brief.length + len(a_ids)
            max_total = base_len + max_b_len + steps + v_len + 16
            mb = self._safe_batch_size(max_total, self.micro_batch_size)
            if mb > 2 and max_total > 2000:
                mb = 2

            # Prefill `brief + Candidate A` ONCE for all matchups sharing this Candidate A.
            a_extra = len(a_ids) + (max_b_len + steps + v_len + 16 if (mb == 1 or len(partners) == 1) else 16)
            a_cache = self._assemble([brief], extra_capacity=a_extra)
            self._prefill(a_cache, a_ids, stop_event=stop_event)

            if mb == 1 or len(partners) == 1:
                # Zero-copy path: evaluate each partner directly on `a_cache` and crop back to `base_len`.
                for task_idx, b_ids in partners:
                    _check_stop(stop_event)
                    if on_progress:
                        on_progress(f"read {done_reads + 1} of {total_tasks} (draft {g_idx}/{total_groups} cached)")
                    diff = _score_suffix_batch(a_cache, base_len, [b_ids], reuse_in_place=True)[0]
                    raw_map[task_idx] = diff
                    done_reads += 1
                    _flush_contiguous()
            else:
                a_keys = [_get_layer_kv(a_cache, i)[0] for i in range(self.num_layers)]
                a_vals = [_get_layer_kv(a_cache, i)[1] for i in range(self.num_layers)]
                for off in range(0, len(partners), mb):
                    _check_stop(stop_event)
                    chunk = partners[off : min(off + mb, len(partners))]
                    b_size = len(chunk)
                    if on_progress:
                        on_progress(
                            f"reads {done_reads + 1}-{done_reads + b_size} of {total_tasks} (draft {g_idx}/{total_groups} cached)"
                        )
                    if b_size == 1:
                        task_idx, b_ids = chunk[0]
                        diff_list = _score_suffix_batch(a_cache, base_len, [b_ids], reuse_in_place=True)
                    else:
                        chunk_max_b = max(len(b_ids) for _, b_ids in chunk)
                        ks = [k.repeat(b_size, 1, 1, 1).contiguous() for k in a_keys]
                        vs = [v.repeat(b_size, 1, 1, 1).contiguous() for v in a_vals]
                        batch_cache = PreallocDynamicCache(ks, vs, extra_capacity=chunk_max_b + steps + v_len + 16)
                        del ks, vs
                        diff_list = _score_suffix_batch(
                            batch_cache, base_len, [b_ids for _, b_ids in chunk], reuse_in_place=False
                        )
                        del batch_cache
                    for (task_idx, _), val in zip(chunk, diff_list):
                        raw_map[task_idx] = val
                    done_reads += b_size
                    _flush_contiguous()
                del a_keys, a_vals
            del a_cache

        _flush_contiguous()
        return scores.margins

    def check_latent_health(
        self,
        sample_ids: Sequence[int],
        steps: int = 8,
        *,
        latent_framing: str = "user",
    ) -> dict[str, Any]:
        """Verify continuous latent stepping stability, simplex entropy, and MoE router health."""
        n_experts = int(getattr(self.model.config, "n_routed_experts", 0) or 0)
        top_k = int(getattr(self.model.config, "num_experts_per_tok", 2) or 2)
        router_entropies: list[float] = []
        simplex_entropies: list[float] = []
        active_experts: set[int] = set()
        hooks = []

        if n_experts > 1:
            def _router_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                logits = out[0] if isinstance(out, tuple) else out
                if not isinstance(logits, torch.Tensor) or logits.ndim < 2 or logits.shape[-1] != n_experts:
                    return
                probs = torch.softmax(logits.float(), dim=-1).clamp(min=1e-9)
                ent = -(probs * probs.log()).sum(dim=-1).mean().item()
                router_entropies.append(float(ent))
                topk_idx = torch.topk(probs, k=min(top_k, n_experts), dim=-1).indices
                active_experts.update(int(x) for x in topk_idx.reshape(-1).tolist())

            for name, mod in self.model.named_modules():
                if name.endswith(".mlp.gate"):
                    hooks.append(mod.register_forward_hook(_router_hook))

        open_ids = self.latent_think_prefix_ids() if latent_framing == "think" else []
        prompt_ids = list(sample_ids) + open_ids
        norms: list[float] = []
        drifts: list[float] = []
        all_finite = True
        try:
            cache = PreallocDynamicCache(extra_capacity=len(prompt_ids) + steps + 16)
            hidden = self._prefill(cache, prompt_ids)
            aligner = self.aligner
            prev_vec: torch.Tensor | None = None
            cur_pos = len(prompt_ids)
            with torch.no_grad():
                for step in range(steps):
                    emb, norm_ent = _align_with_metrics(aligner, hidden)
                    if norm_ent is not None:
                        simplex_entropies.append(float(norm_ent[0].item()))
                    pos = torch.tensor([[cur_pos + step]], dtype=torch.long, device=self.device)
                    hidden = self.model.model(
                        inputs_embeds=emb,
                        position_ids=pos,
                        past_key_values=cache,
                        use_cache=True,
                    ).last_hidden_state
                    vec = hidden[0, 0, :].float()
                    if not bool(torch.isfinite(vec).all().item()):
                        all_finite = False
                    norms.append(float(torch.linalg.vector_norm(vec).item()))
                    unit = vec / torch.linalg.vector_norm(vec).clamp(min=1e-12)
                    if prev_vec is not None:
                        drifts.append(float((1.0 - torch.dot(unit, prev_vec)).item()))
                    prev_vec = unit
            del cache
        finally:
            for h in hooks:
                h.remove()
            self.clear_cache()

        max_ent = math.log(n_experts) if n_experts > 1 else 0.0
        return {
            "all_finite": all_finite,
            "steps": steps,
            "latent_framing": latent_framing,
            "hidden_norm_min": min(norms) if norms else 0.0,
            "hidden_norm_max": max(norms) if norms else 0.0,
            "mean_cosine_drift": float(np.mean(drifts)) if drifts else 0.0,
            "mean_simplex_entropy": float(np.mean(simplex_entropies)) if simplex_entropies else None,
            "min_simplex_entropy": min(simplex_entropies) if simplex_entropies else None,
            "is_moe": n_experts > 1,
            "n_routed_experts": n_experts,
            "unique_active_experts": len(active_experts),
            "mean_router_entropy": float(np.mean(router_entropies)) if router_entropies else None,
            "normalized_router_entropy": (
                float(np.mean(router_entropies)) / max_ent if router_entropies and max_ent > 0 else None
            ),
            "eagle_enabled": bool(self.eagle_drafter is not None and self.eagle_drafter.enabled),
            "eagle_top5_acc": float(self.eagle_drafter.calibrated_top5_acc) if self.eagle_drafter else None,
        }
