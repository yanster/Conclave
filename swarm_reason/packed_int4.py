"""Streaming PyTorch GPU loader for `compressed-tensors` pack-quantized INT4 checkpoints.

Handles dense `nn.Linear`, 3D Mixture-of-Experts (`Mistral4`, `Glm4Moe`), and multimodal
wrapper configs (e.g. `Mistral3Config` wrapping `Mistral4Config` in
`cyankiwi/Mistral-Small-4-119B-2603-AWQ-4bit`), skipping vision tower weights.
"""

from __future__ import annotations

import gc
import inspect
import json
from pathlib import Path
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
from transformers.activations import ACT2FN

from .triton_w4a16 import (
    can_use_triton_w4a16,
    triton_int4_linear,
    triton_moe_w4a16_prefill_silu,
    triton_moe_w4a16_silu,
)


def get_packed_int4_group_size(config: Any) -> int | None:
    """Return group_size if `config` describes a symmetric 4-bit `pack-quantized` model."""
    qc = getattr(config, "quantization_config", None)
    if not isinstance(qc, dict):
        return None
    if qc.get("quant_method") != "compressed-tensors":
        return None
    if qc.get("format") != "pack-quantized":
        return None
    groups = qc.get("config_groups") or {}
    for grp in groups.values():
        weights = (grp or {}).get("weights") or {}
        if int(weights.get("num_bits") or 0) == 4 and weights.get("type", "int") == "int":
            return int(weights.get("group_size") or 128)
    return None


def unpack_int4_symmetric(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    out_features: int,
    in_features: int,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack symmetric 4-bit weights packed 8-per-int32 along dim=-1."""
    shifts = torch.arange(0, 32, 4, device=weight_packed.device, dtype=torch.int32)
    unpacked = ((weight_packed.unsqueeze(-1) >> shifts) & 0xF).reshape(out_features, -1)
    if unpacked.shape[1] != in_features:
        unpacked = unpacked[:, :in_features]
    scales = weight_scale.to(dtype)
    if scales.shape[-1] != in_features:
        scales = scales.repeat_interleave(group_size, dim=-1)
        if scales.shape[-1] != in_features:
            scales = scales[:, :in_features]
    return (unpacked.to(dtype) - 8.0) * scales


class PackedInt4Linear(nn.Module):
    """Drop-in `nn.Linear` replacement storing symmetric 4-bit weights packed in int32."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int,
        has_bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        packed_in = (self.in_features + 7) // 8
        n_groups = (self.in_features + self.group_size - 1) // self.group_size
        self.register_buffer(
            "weight_packed",
            torch.empty((self.out_features, packed_in), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "weight_scale",
            torch.empty((self.out_features, n_groups), dtype=dtype, device=device),
        )
        if has_bias:
            self.register_buffer(
                "bias",
                torch.empty((self.out_features,), dtype=dtype, device=device),
            )
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_rows = x.numel() // max(1, self.in_features)
        if n_rows <= 32 and can_use_triton_w4a16(x, self.group_size):
            return triton_int4_linear(
                x,
                self.weight_packed,
                self.weight_scale,
                self.out_features,
                self.in_features,
                self.group_size,
                bias=self.bias,
            )
        w = unpack_int4_symmetric(
            self.weight_packed,
            self.weight_scale,
            self.out_features,
            self.in_features,
            self.group_size,
            dtype=x.dtype,
        )
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class PackedInt4MoeExperts(nn.Module):
    """Compact 3D packed-INT4 replacement for MoE expert banks."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        group_size: int,
        hidden_act: str = "silu",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.group_size = int(group_size)
        self.hidden_act = str(hidden_act)
        self.act_fn = ACT2FN[hidden_act]

        packed_h = (self.hidden_dim + 7) // 8
        groups_h = (self.hidden_dim + self.group_size - 1) // self.group_size
        packed_i = (self.intermediate_dim + 7) // 8
        groups_i = (self.intermediate_dim + self.group_size - 1) // self.group_size

        self.register_buffer(
            "gate_packed",
            torch.empty((self.num_experts, self.intermediate_dim, packed_h), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "gate_scale",
            torch.empty((self.num_experts, self.intermediate_dim, groups_h), dtype=dtype, device=device),
        )
        self.register_buffer(
            "up_packed",
            torch.empty((self.num_experts, self.intermediate_dim, packed_h), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "up_scale",
            torch.empty((self.num_experts, self.intermediate_dim, groups_h), dtype=dtype, device=device),
        )
        self.register_buffer(
            "down_packed",
            torch.empty((self.num_experts, self.hidden_dim, packed_i), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "down_scale",
            torch.empty((self.num_experts, self.hidden_dim, groups_i), dtype=dtype, device=device),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.hidden_act == "silu" and can_use_triton_w4a16(hidden_states, self.group_size):
            if hidden_states.shape[0] <= 16:
                return triton_moe_w4a16_silu(
                    hidden_states=hidden_states,
                    top_k_index=top_k_index,
                    top_k_weights=top_k_weights,
                    gate_packed=self.gate_packed,
                    gate_scale=self.gate_scale,
                    up_packed=self.up_packed,
                    up_scale=self.up_scale,
                    down_packed=self.down_packed,
                    down_scale=self.down_scale,
                    hidden_dim=self.hidden_dim,
                    intermediate_dim=self.intermediate_dim,
                    group_size=self.group_size,
                )
            return triton_moe_w4a16_prefill_silu(
                hidden_states=hidden_states,
                top_k_index=top_k_index,
                top_k_weights=top_k_weights,
                gate_packed=self.gate_packed,
                gate_scale=self.gate_scale,
                up_packed=self.up_packed,
                up_scale=self.up_scale,
                down_packed=self.down_packed,
                down_scale=self.down_scale,
                hidden_dim=self.hidden_dim,
                intermediate_dim=self.intermediate_dim,
                group_size=self.group_size,
                num_experts=self.num_experts,
            )

        # Single-sync token-by-expert grouping (avoids 128 per-expert CPU-GPU syncs & one_hot).
        T, top_k = top_k_index.shape
        flat_experts = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1)
        flat_tokens = torch.arange(T, device=hidden_states.device, dtype=torch.long).repeat_interleave(top_k)

        order = torch.argsort(flat_experts, stable=False)
        sorted_experts = flat_experts[order]
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]

        counts = torch.bincount(sorted_experts, minlength=self.num_experts).tolist()
        final_hidden_states = torch.zeros_like(hidden_states)

        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            token_idx = sorted_tokens[offset:end]
            w_tok = sorted_weights[offset:end]
            offset = end

            cur = hidden_states.index_select(0, token_idx)
            w_gate = unpack_int4_symmetric(
                self.gate_packed[e],
                self.gate_scale[e],
                self.intermediate_dim,
                self.hidden_dim,
                self.group_size,
                dtype=cur.dtype,
            )
            w_up = unpack_int4_symmetric(
                self.up_packed[e],
                self.up_scale[e],
                self.intermediate_dim,
                self.hidden_dim,
                self.group_size,
                dtype=cur.dtype,
            )
            w_down = unpack_int4_symmetric(
                self.down_packed[e],
                self.down_scale[e],
                self.hidden_dim,
                self.intermediate_dim,
                self.group_size,
                dtype=cur.dtype,
            )
            gate = F.linear(cur, w_gate)
            up = F.linear(cur, w_up)
            out = F.linear(self.act_fn(gate) * up, w_down)
            out = out * w_tok.unsqueeze(-1).to(out.dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


_EXPERT_KEY_RE = re.compile(
    r"^(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight_packed|weight_scale|weight_shape)$"
)


def _normalize_text_key(key: str, strip_language_model_prefix: bool) -> str | None:
    if not strip_language_model_prefix:
        return key
    if key.startswith("model.vision_tower.") or key.startswith("model.multi_modal_projector."):
        return None
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    return key


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _materialize_meta_tensors(module: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    for sub in module.modules():
        for pname, param in list(sub._parameters.items()):
            if param is not None and param.device.type == "meta":
                target_dtype = dtype if param.is_floating_point() else param.dtype
                sub._parameters[pname] = nn.Parameter(
                    torch.empty(param.shape, dtype=target_dtype, device=device),
                    requires_grad=False,
                )
        for bname, buf in list(sub._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                target_dtype = dtype if buf.is_floating_point() else buf.dtype
                sub._buffers[bname] = torch.empty(buf.shape, dtype=target_dtype, device=device)


def _reinit_rotary_embeddings(model: nn.Module, device: torch.device) -> None:
    """Recompute non-persistent RoPE `inv_freq` buffers across Transformers versions."""
    base_model = getattr(model, "model", None)
    rotary = getattr(base_model, "rotary_emb", None)
    if rotary is None:
        return
    cfg = model.config
    cls = type(rotary)
    sig = inspect.signature(cls.__init__)
    if "device" in sig.parameters:
        fresh = cls(cfg, device=device)
    else:
        fresh = cls(cfg)
    if hasattr(fresh, "inv_freq"):
        rotary.register_buffer("inv_freq", fresh.inv_freq.to(device=device), persistent=False)
    if hasattr(fresh, "original_inv_freq"):
        rotary.register_buffer(
            "original_inv_freq", fresh.original_inv_freq.to(device=device), persistent=False
        )
    if hasattr(fresh, "attention_scaling"):
        rotary.attention_scaling = fresh.attention_scaling


def _instantiate_causal_lm_from_config(causal_cfg: Any, dtype: torch.dtype) -> nn.Module:
    if getattr(causal_cfg, "model_type", None) == "mistral4":
        from transformers import Mistral4ForCausalLM

        if getattr(causal_cfg, "_attn_implementation", None) is None:
            causal_cfg._attn_implementation = "sdpa"
        return Mistral4ForCausalLM._from_config(causal_cfg, dtype=dtype)
    return AutoModelForCausalLM.from_config(causal_cfg, dtype=dtype)


def resolve_local_checkpoint(hf_id_or_dir: str | Path, text_only: bool = True) -> Path:
    """Resolve a local directory or cached HuggingFace snapshot, downloading only text shards if needed."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    local_path = Path(hf_id_or_dir).expanduser()
    if local_path.is_dir():
        return local_path.resolve()

    try:
        return Path(snapshot_download(str(hf_id_or_dir), local_files_only=True))
    except LocalEntryNotFoundError:
        pass

    allow_patterns = ["*.json", "tokenizer*", "*.jinja", "*.model", "model.safetensors"]
    if text_only:
        try:
            idx_path = hf_hub_download(str(hf_id_or_dir), "model.safetensors.index.json")
            raw_map: dict[str, str] = json.loads(Path(idx_path).read_text(encoding="utf-8"))["weight_map"]
            needed_shards = sorted(
                {
                    shard
                    for k, shard in raw_map.items()
                    if not k.startswith("model.vision_tower.")
                    and not k.startswith("model.multi_modal_projector.")
                }
            )
            allow_patterns.extend(needed_shards)
        except Exception:
            allow_patterns.append("model-*.safetensors")
    else:
        allow_patterns.append("*.safetensors")

    return Path(snapshot_download(str(hf_id_or_dir), allow_patterns=allow_patterns))


def load_packed_int4_model(
    hf_id_or_dir: str | Path,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[nn.Module, Path]:
    """Load a `compressed-tensors` pack-quantized INT4 checkpoint directly onto `device`."""
    from safetensors.torch import safe_open

    local_dir = resolve_local_checkpoint(hf_id_or_dir, text_only=True)

    cfg = AutoConfig.from_pretrained(local_dir, trust_remote_code=False)
    group_size = get_packed_int4_group_size(cfg)
    if group_size is None:
        raise ValueError(f"{hf_id_or_dir} is not a 4-bit compressed-tensors pack-quantized model.")

    cfg_clean = AutoConfig.from_pretrained(local_dir, trust_remote_code=False)
    text_cfg = getattr(cfg_clean, "text_config", None)
    strip_lm_prefix = text_cfg is not None
    causal_cfg = text_cfg if text_cfg is not None else cfg_clean
    if hasattr(causal_cfg, "quantization_config"):
        delattr(causal_cfg, "quantization_config")

    index_file = local_dir / "model.safetensors.index.json"
    if index_file.exists():
        weight_map: dict[str, str] = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(
            {
                shard
                for k, shard in weight_map.items()
                if _normalize_text_key(k, strip_lm_prefix) is not None
            }
        )
    else:
        single = local_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No safetensors weights found in {local_dir}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
        shard_files = ["model.safetensors"]

    packed_linear_prefixes: set[str] = set()
    packed_expert_prefixes: set[str] = set()
    for raw_key in weight_map:
        key = _normalize_text_key(raw_key, strip_lm_prefix)
        if key is None:
            continue
        m = _EXPERT_KEY_RE.match(key)
        if m:
            packed_expert_prefixes.add(m.group(1))
        elif key.endswith(".weight_packed"):
            packed_linear_prefixes.add(key[: -len(".weight_packed")])

    with torch.device("meta"):
        model = _instantiate_causal_lm_from_config(causal_cfg, dtype=dtype)

    named_mods = dict(model.named_modules())
    for prefix in sorted(packed_linear_prefixes):
        mod = named_mods.get(prefix)
        if isinstance(mod, nn.Linear):
            rep = PackedInt4Linear(
                in_features=mod.in_features,
                out_features=mod.out_features,
                group_size=group_size,
                has_bias=mod.bias is not None,
                dtype=dtype,
                device=device,
            )
            _set_submodule(model, prefix, rep)

    for prefix in sorted(packed_expert_prefixes):
        mod = named_mods.get(prefix)
        if mod is not None and hasattr(mod, "num_experts") and hasattr(mod, "hidden_dim"):
            rep_e = PackedInt4MoeExperts(
                num_experts=int(mod.num_experts),
                hidden_dim=int(mod.hidden_dim),
                intermediate_dim=int(mod.intermediate_dim),
                group_size=group_size,
                hidden_act=str(getattr(causal_cfg, "hidden_act", "silu")),
                dtype=dtype,
                device=device,
            )
            _set_submodule(model, prefix, rep_e)

    _materialize_meta_tensors(model, device=device, dtype=dtype)

    state_tensors: dict[str, torch.Tensor] = {}
    for k, p in model.named_parameters():
        state_tensors[k] = p.data
    for k, b in model.named_buffers():
        state_tensors[k] = b
    all_mods = dict(model.named_modules())
    expert_modules: dict[str, PackedInt4MoeExperts] = {
        prefix: all_mods[prefix]
        for prefix in packed_expert_prefixes
        if isinstance(all_mods.get(prefix), PackedInt4MoeExperts)
    }

    open_dev = str(device) if device.type == "cuda" else "cpu"
    for shard_name in shard_files:
        shard_path = local_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device=open_dev) as f:
            for raw_key in f.keys():
                key = _normalize_text_key(raw_key, strip_lm_prefix)
                if key is None or key.endswith(".weight_shape"):
                    continue
                m = _EXPERT_KEY_RE.match(key)
                if m:
                    exp_prefix, exp_idx_s, proj_name, suffix = m.groups()
                    exp_mod = expert_modules.get(exp_prefix)
                    if exp_mod is None:
                        continue
                    e_idx = int(exp_idx_s)
                    slot_name = f"{proj_name.split('_')[0]}_{'packed' if suffix == 'weight_packed' else 'scale'}"
                    target = getattr(exp_mod, slot_name)
                    tensor = f.get_tensor(raw_key)
                    if tensor.dtype != target.dtype:
                        tensor = tensor.to(dtype=target.dtype)
                    target[e_idx].copy_(tensor, non_blocking=True)
                    del tensor
                    continue

                target = state_tensors.get(key)
                if target is not None:
                    tensor = f.get_tensor(raw_key)
                    if tensor.dtype != target.dtype:
                        tensor = tensor.to(dtype=target.dtype)
                    target.copy_(tensor, non_blocking=True)
                    del tensor
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    if getattr(causal_cfg, "tie_word_embeddings", False):
        model.tie_weights()
    _reinit_rotary_embeddings(model, device=device)

    try:
        model.generation_config = GenerationConfig.from_pretrained(local_dir)
    except Exception:
        pass

    model.eval()
    return model, local_dir
