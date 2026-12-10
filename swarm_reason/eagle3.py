"""Official 2-layer EAGLE-3 speculative draft head and prompt-lookup index for Mistral-Small-4-119B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn


EAGLE_DRAFT_MAP: dict[str, str] = {
    "cyankiwi/Mistral-Small-4-119B-2603-AWQ-4bit": "mistralai/Mistral-Small-4-119B-2603-eagle",
    "mistralai/Mistral-Small-4-119B-2603": "mistralai/Mistral-Small-4-119B-2603-eagle",
    "mistralai/Mistral-Small-4-119B-2603-NVFP4": "mistralai/Mistral-Small-4-119B-2603-eagle",
}


class PromptLookupIndex:
    """Fast n-gram suffix table for zero-cost prompt-lookup speculative drafting."""

    def __init__(self, ngram: int = 4) -> None:
        self.ngram = max(2, int(ngram))
        self._table: dict[tuple[int, ...], list[int]] = {}

    def add_sequence(self, tokens: Sequence[int], max_lookahead: int = 8) -> None:
        n = self.ngram
        total = len(tokens)
        if total <= n:
            return
        for i in range(total - n):
            key = tuple(int(t) for t in tokens[i : i + n])
            self._table[key] = [int(t) for t in tokens[i + n : min(total, i + n + max_lookahead)]]

    def propose(self, history: Sequence[int], max_draft: int = 5) -> list[int]:
        if max_draft <= 0 or len(history) < self.ngram:
            return []
        key = tuple(int(t) for t in history[-self.ngram :])
        hit = self._table.get(key)
        return hit[:max_draft] if hit else []


class Mistral4EagleDrafter(nn.Module):
    """2-layer EAGLE speculative draft head sharing target embed_tokens and lm_head."""

    def __init__(
        self,
        draft_backbone: nn.Module,
        eagle_linear: nn.Linear,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        cache_cls: type,
        embed_first: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = draft_backbone
        self.eagle_linear = eagle_linear
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self._cache_cls = cache_cls
        self.embed_first = embed_first
        self.calibrated_top5_acc: float = 0.0
        self.enabled: bool = True
        self._cache: Any = None
        self._pos: int = 0

    def reset_state(self, max_tokens: int = 2048) -> None:
        self._cache = self._cache_cls(extra_capacity=max_tokens + 64)
        self._pos = 0

    def _fuse(self, token_ids: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        emb = self.embed_tokens(token_ids)
        h = hidden_states.to(dtype=emb.dtype)
        pair = (emb, h) if self.embed_first else (h, emb)
        return self.eagle_linear(torch.cat(pair, dim=-1))

    @torch.no_grad()
    def advance(self, token_ids: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._cache is None:
            self.reset_state()
        seq_len = int(token_ids.shape[1])
        fused = self._fuse(token_ids, hidden_states)
        pos_ids = torch.arange(
            self._pos, self._pos + seq_len, dtype=torch.long, device=token_ids.device
        ).unsqueeze(0)
        out = self.backbone(
            inputs_embeds=fused,
            position_ids=pos_ids,
            past_key_values=self._cache,
            use_cache=True,
        )
        self._pos += seq_len
        return out.last_hidden_state

    @torch.no_grad()
    def propose(self, cur_token: int, last_target_hidden: torch.Tensor, k_draft: int) -> list[int]:
        if not self.enabled or k_draft <= 0:
            return []
        if self._cache is None:
            self.reset_state()
        saved_pos = self._pos
        dev = last_target_hidden.device
        draft: list[int] = []
        tok_in = torch.tensor([[int(cur_token)]], dtype=torch.long, device=dev)
        h_in = last_target_hidden
        for _ in range(k_draft):
            h_out = self.advance(tok_in, h_in)
            logits = self.lm_head(h_out[0, -1, :])
            nxt = int(torch.argmax(logits).item())
            draft.append(nxt)
            tok_in = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            h_in = h_out
        self._cache.crop(saved_pos)
        self._pos = saved_pos
        return draft

    @torch.no_grad()
    def calibrate_against_target(self, target_model: nn.Module, sample_ids: list[int]) -> float:
        dev = next(self.parameters()).device
        inp = torch.tensor([sample_ids], dtype=torch.long, device=dev)
        t_h = target_model.model(input_ids=inp, use_cache=False).last_hidden_state
        t_logits = self.lm_head(t_h)
        t_top1 = torch.argmax(t_logits[:, :-1, :], dim=-1)

        best_order = True
        best_acc = -1.0
        for embed_first in (True, False):
            self.embed_first = embed_first
            self.reset_state(max_tokens=len(sample_ids) + 16)
            d_h = self.advance(inp[:, 1:], t_h[:, :-1, :])
            d_logits = self.lm_head(d_h[:, :-1, :])
            d_top5 = torch.topk(d_logits, k=5, dim=-1).indices
            ref_toks = t_top1[:, 1:].unsqueeze(-1)
            acc = float((d_top5 == ref_toks).any(dim=-1).float().mean().item())
            if acc > best_acc:
                best_acc = acc
                best_order = embed_first

        self.embed_first = best_order
        self.calibrated_top5_acc = best_acc
        self.reset_state()
        self.enabled = best_acc >= 0.25
        return best_acc


def load_mistral4_eagle_drafter(
    eagle_repo_or_dir: str | Path,
    target_model: nn.Module,
    dtype: torch.dtype,
    device: torch.device,
    cache_cls: type,
) -> Mistral4EagleDrafter | None:
    """Load `mistralai/Mistral-Small-4-119B-2603-eagle` (local cache preferred) sharing target embeddings."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from safetensors import safe_open
    from transformers import Mistral4Config, Mistral4Model

    local = Path(eagle_repo_or_dir)
    if local.exists():
        params_path = local / "params.json"
        weights_path = local / "consolidated.safetensors"
    else:
        try:
            params_path = Path(hf_hub_download(str(eagle_repo_or_dir), "params.json", local_files_only=True))
            weights_path = Path(
                hf_hub_download(str(eagle_repo_or_dir), "consolidated.safetensors", local_files_only=True)
            )
        except LocalEntryNotFoundError:
            params_path = Path(hf_hub_download(str(eagle_repo_or_dir), "params.json"))
            weights_path = Path(hf_hub_download(str(eagle_repo_or_dir), "consolidated.safetensors"))

    params = json.loads(params_path.read_text(encoding="utf-8"))
    yarn = params.get("yarn") or {}
    l4s = params.get("llama_4_scaling") or {}

    draft_cfg = Mistral4Config(
        vocab_size=int(params.get("vocab_size", 131072)),
        hidden_size=int(params.get("dim", 4096)),
        intermediate_size=int(params.get("hidden_dim", 12288)),
        num_hidden_layers=int(params.get("n_layers", 2)),
        num_attention_heads=int(params.get("n_heads", 32)),
        num_key_value_heads=int(params.get("n_kv_heads", 32)),
        qk_nope_head_dim=int(params.get("qk_nope_head_dim", 64)),
        qk_rope_head_dim=int(params.get("qk_rope_head_dim", 64)),
        v_head_dim=int(params.get("v_head_dim", 128)),
        q_lora_rank=int(params.get("q_lora_rank", 1024)),
        kv_lora_rank=int(params.get("kv_lora_rank", 256)),
        first_k_dense_replace=int(params.get("n_layers", 2)),
        n_routed_experts=1,
        num_experts_per_tok=1,
        rms_norm_eps=float(params.get("norm_eps", 1e-6)),
        max_position_embeddings=int(params.get("max_position_embeddings", 1048576)),
        rope_interleave=True,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": float(params.get("rope_theta", 10000.0)),
            "factor": float(yarn.get("factor", 128.0)),
            "original_max_position_embeddings": int(yarn.get("original_max_position_embeddings", 8192)),
            "beta_fast": float(yarn.get("beta", 32.0)),
            "beta_slow": float(yarn.get("alpha", 1.0)),
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": float(l4s.get("beta", 0.1)),
            "partial_rotary_factor": 0.5,
        },
        tie_word_embeddings=False,
    )
    draft_cfg._attn_implementation = "sdpa"
    backbone = Mistral4Model._from_config(draft_cfg, dtype=dtype)
    backbone.embed_tokens = nn.Identity()  # type: ignore[assignment]
    backbone = backbone.to(device=device)
    eagle_linear = nn.Linear(
        draft_cfg.hidden_size * 2, draft_cfg.hidden_size, bias=False, dtype=dtype, device=device
    )

    key_map: dict[str, str] = {"norm.weight": "norm.weight"}
    for i in range(draft_cfg.num_hidden_layers):
        key_map.update(
            {
                f"layers.{i}.attention.wq_a.weight": f"layers.{i}.self_attn.q_a_proj.weight",
                f"layers.{i}.attention.q_a_norm.weight": f"layers.{i}.self_attn.q_a_layernorm.weight",
                f"layers.{i}.attention.wq_b.weight": f"layers.{i}.self_attn.q_b_proj.weight",
                f"layers.{i}.attention.wkv_a_with_mqa.weight": f"layers.{i}.self_attn.kv_a_proj_with_mqa.weight",
                f"layers.{i}.attention.kv_a_norm.weight": f"layers.{i}.self_attn.kv_a_layernorm.weight",
                f"layers.{i}.attention.wkv_b.weight": f"layers.{i}.self_attn.kv_b_proj.weight",
                f"layers.{i}.attention.wo.weight": f"layers.{i}.self_attn.o_proj.weight",
                f"layers.{i}.attention_norm.weight": f"layers.{i}.input_layernorm.weight",
                f"layers.{i}.feed_forward.w1.weight": f"layers.{i}.mlp.gate_proj.weight",
                f"layers.{i}.feed_forward.w3.weight": f"layers.{i}.mlp.up_proj.weight",
                f"layers.{i}.feed_forward.w2.weight": f"layers.{i}.mlp.down_proj.weight",
                f"layers.{i}.ffn_norm.weight": f"layers.{i}.post_attention_layernorm.weight",
            }
        )

    backbone_params = dict(backbone.named_parameters())
    with safe_open(str(weights_path), framework="pt", device=str(device)) as f:
        avail = set(f.keys())

        def _load_dequant(w_key: str) -> torch.Tensor:
            w = f.get_tensor(w_key).to(dtype=dtype)
            scale_key = w_key.replace(".weight", ".qscale_weight")
            if scale_key in avail:
                w = w * f.get_tensor(scale_key).to(dtype=dtype)
            return w

        eagle_linear.weight.data.copy_(_load_dequant("eagle_linear.weight"))
        for src_k, dst_k in key_map.items():
            if src_k in avail and dst_k in backbone_params:
                backbone_params[dst_k].data.copy_(_load_dequant(src_k))

    backbone.eval()
    eagle_linear.eval()
    return Mistral4EagleDrafter(
        draft_backbone=backbone,
        eagle_linear=eagle_linear,
        embed_tokens=target_model.get_input_embeddings(),
        lm_head=target_model.get_output_embeddings(),
        cache_cls=cache_cls,
        embed_first=True,
    )
