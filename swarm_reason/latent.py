"""Continuous inference and rotary cache relocation for standard dense Qwen3."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import ConcatenateKVCache, KVCache


def weight_rows(layer, start, stop):
    if not hasattr(layer, "scales"):
        return layer.weight[start:stop].astype(mx.float32)
    biases = getattr(layer, "biases", None)
    return mx.dequantize(
        layer.weight[start:stop], layer.scales[start:stop],
        None if biases is None else biases[start:stop],
        group_size=layer.group_size, bits=layer.bits,
        mode=getattr(layer, "mode", "affine"),
    ).astype(mx.float32)


@dataclass
class Alignment:
    # Row-vector form of Eq. 2: h @ solve(out.T @ out + rho*I, out.T @ inp).
    matrix: mx.array
    norm: mx.array

    @classmethod
    def fit(cls, model, ridge=1e-3, chunk=1024):
        inp = model.model.embed_tokens
        out = inp if model.args.tie_word_embeddings else model.lm_head
        dim = model.args.hidden_size
        gram = mx.zeros((dim, dim), mx.float32)
        cross = mx.zeros_like(gram)
        norm_sum = mx.array(0.0)
        for start in range(0, model.args.vocab_size, chunk):
            stop = start + chunk
            x = weight_rows(inp, start, stop)
            y = x if inp is out else weight_rows(out, start, stop)
            gram = gram + y.T @ y
            cross = gram if inp is out else cross + y.T @ x
            norm_sum = norm_sum + mx.sum(mx.linalg.norm(x, axis=-1))
            mx.eval(gram, cross, norm_sum)
        lhs = np.array(gram)
        lhs.flat[::dim + 1] += ridge
        matrix = mx.array(np.linalg.solve(lhs, np.array(cross)))
        return cls(matrix, norm_sum / model.args.vocab_size)

    @classmethod
    def for_checkpoint(cls, model, path, directory):
        # Hub snapshots are immutable. Also invalidate for locally replaced weights.
        fingerprint = hashlib.sha256(b"ridge-v1-0.001")
        fingerprint.update((path / "config.json").read_bytes())
        for weight in sorted(path.glob("*.safetensors")):
            stat = weight.stat()
            fingerprint.update(f"{weight.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (fingerprint.hexdigest() + ".safetensors")
        if target.exists():
            return cls(**mx.load(str(target)))
        result = cls.fit(model)
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".safetensors") as tmp:
            mx.save_safetensors(tmp.name, {"matrix": result.matrix, "norm": result.norm})
            # Publish a complete file even if two processes build it concurrently.
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                pass
        return result

    def __call__(self, hidden):
        mapped = hidden.astype(mx.float32) @ self.matrix
        unit = mapped / mx.maximum(mx.linalg.norm(mapped, axis=-1, keepdims=True), 1e-12)
        return (unit * self.norm).astype(hidden.dtype)


@dataclass
class Block:
    """Span of per-layer (key, value) tensors and its original rotary position."""

    origin: int
    layers: tuple

    @classmethod
    def from_cache(cls, cache, start=0):
        layers = []
        for layer in cache:
            keys, values = layer.keys_and_values()
            layers.append((keys[:, :, start:, :], values[:, :, start:, :]))
        return cls(start, tuple(layers))

    @property
    def length(self):
        return self.layers[0][0].shape[2]


def rotate_keys(keys, delta, rope):
    if delta == 0:
        return keys
    # Every cached key moves by the SAME delta. Give RoPE a singleton time axis.
    batch, heads, length, dim = keys.shape
    flat = keys.reshape(batch, heads * length, 1, dim)
    return rope(flat, offset=delta).reshape(keys.shape)


def assemble(model, blocks, *, decoding=False):
    cache_type = KVCache if decoding else ConcatenateKVCache
    caches = []
    for index, layer in enumerate(model.layers):
        keys, values = [], []
        dest = 0
        for block in blocks:
            k, v = block.layers[index]
            keys.append(rotate_keys(k, dest - block.origin, layer.self_attn.rope))
            values.append(v)
            dest += block.length
        cache = cache_type()
        if keys:
            k = keys[0] if len(keys) == 1 else mx.concatenate(keys, axis=2)
            v = values[0] if len(values) == 1 else mx.concatenate(values, axis=2)
            cache.update_and_fetch(k, v)
        caches.append(cache)
    return caches


@dataclass
class Trace:
    block: Block
    mean: mx.array
    steps_used: int = 0


def prefill(backbone, cache, ids, chunk=512):
    """Bound temporary attention/activation memory while building a long prefix."""
    if not ids:
        raise ValueError("Cannot prefill an empty prompt")
    for start in range(0, len(ids), chunk):
        batch = mx.array([ids[start:start + chunk]])
        hidden = backbone(batch, cache=cache)[:, -1:, :]
        mx.eval(hidden)
    return hidden


def reason(
    backbone,
    alignment,
    cache,
    focus_ids,
    steps,
    *,
    open_ids=(),
    latent_only=False,
    early_stop=False,
    min_steps=4,
    drift_threshold=0.015,
):
    """Uses only the transformer backbone. No tokenizer, LM head or sampler here."""
    if steps < 1:
        raise ValueError("Latent reasoning requires at least one step")
    start = cache[0].offset
    prompt_ids = list(focus_ids) + list(open_ids)
    hidden = prefill(backbone, cache, prompt_ids)
    lat_start = cache[0].offset
    total = mx.zeros(hidden.shape, mx.float32)
    prev_unit = None
    stable_streak = 0
    steps_used = 0
    stage_min = min(max(1, int(min_steps)), steps)
    for s in range(steps):
        hidden = backbone(None, cache=cache, input_embeddings=alignment(hidden))
        h_f32 = hidden.astype(mx.float32)
        total = total + h_f32
        mx.eval(hidden, total)
        steps_used += 1
        if early_stop and (s + 1) >= stage_min:
            vec = np.asarray(h_f32).reshape(-1)
            unit = vec / max(float(np.linalg.norm(vec)), 1e-12)
            if prev_unit is not None and (1.0 - float(np.dot(unit, prev_unit))) < drift_threshold:
                stable_streak += 1
            else:
                stable_streak = 0
            prev_unit = unit
            if stable_streak >= 2:
                break
        elif early_stop:
            vec = np.asarray(h_f32).reshape(-1)
            prev_unit = vec / max(float(np.linalg.norm(vec)), 1e-12)
    block_start = lat_start if latent_only else start
    return Trace(Block.from_cache(cache, block_start), (total / max(1, steps_used)).reshape(-1), steps_used=steps_used)


def diverse(traces, keep):
    if not 1 <= keep <= len(traces):
        raise ValueError("keep must be between one and the number of agents")
    means = np.stack([np.asarray(trace.mean) for trace in traces])
    centered = means - means.mean(axis=0)
    norms = np.linalg.norm(centered, axis=1)
    unit = centered / np.maximum(norms[:, None], 1e-12)
    distances = 1 - unit @ unit.T
    chosen = [int(np.argmin(norms))]
    nearest = distances[chosen[0]].copy()
    while len(chosen) < keep:
        nearest[chosen] = -np.inf
        index = int(np.argmax(nearest))
        chosen.append(index)
        nearest = np.minimum(nearest, distances[index])
    return chosen
