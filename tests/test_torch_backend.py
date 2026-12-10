"""Qualification tests for TorchBackend, PreallocDynamicCache, packed INT4 Mistral-4 MLA, and Triton W4A16."""

import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    import transformers
    from safetensors import torch as safetensors_torch

    HAS_TORCH_STACK = True
except ImportError:
    HAS_TORCH_STACK = False


def _pack_symmetric_int4(w, group_size=32):
    out_f, in_f = w.shape
    n_groups = in_f // group_size
    w_grp = w.float().view(out_f, n_groups, group_size)
    scale = (w_grp.abs().amax(dim=-1) / 7.0).clamp(min=1e-6)
    q = torch.clamp(torch.round(w_grp / scale.unsqueeze(-1)), -8, 7).to(torch.int32) + 8
    q_flat = q.view(out_f, in_f // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    packed = torch.zeros((out_f, in_f // 8), dtype=torch.int32)
    for i in range(8):
        packed |= (q_flat[:, :, i] & 0xF) << shifts[i]
    return packed, scale.to(torch.float32)


class _ToyTokenizer:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        if text == "A":
            return [10]
        if text == "B":
            return [11]
        if text in ("<think>", "</think>"):
            return []
        return [max(3, (ord(ch) % 100) + 3) for ch in text[:24]] or [3]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return f"<s>[INST]{messages[0]['content']}[/INST]"


@unittest.skipUnless(HAS_TORCH_STACK, "torch + transformers + safetensors required")
class TorchMistral4QualificationTests(unittest.TestCase):
    def _build_tiny_mistral4_checkpoint(self, root: Path):
        if not hasattr(transformers, "Mistral4Config"):
            self.skipTest("transformers build lacks Mistral4Config")
        from swarm_reason.packed_int4 import unpack_int4_symmetric

        torch.manual_seed(11)
        text_cfg = transformers.Mistral4Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=32,
            kv_lora_rank=32,
            q_lora_rank=32,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            first_k_dense_replace=0,
            rope_interleave=True,
            rope_parameters={
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 128.0,
                "original_max_position_embeddings": 8192,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "llama_4_scaling_beta": 0.1,
                "partial_rotary_factor": 0.5,
            },
            tie_word_embeddings=False,
        )
        text_cfg._attn_implementation = "sdpa"
        ref_model = transformers.Mistral4ForCausalLM._from_config(text_cfg).eval()
        ref_sd = ref_model.state_dict()

        ckpt_dir = root / "mistral4_toy"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        wrapper_cfg = transformers.Mistral3Config(text_config=text_cfg.to_dict()).to_dict()
        wrapper_cfg["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "format": "pack-quantized",
                    "weights": {"num_bits": 4, "type": "int", "group_size": 32, "symmetric": True},
                }
            },
        }
        (ckpt_dir / "config.json").write_text(json.dumps(wrapper_cfg), encoding="utf-8")

        out_tensors = {"model.vision_tower.ln_pre.weight": torch.ones(16, dtype=torch.float32)}
        for k, v in ref_sd.items():
            save_k = ("model.language_model." + k[len("model.") :]) if k.startswith("model.") else k
            if k.endswith(("q_b_proj.weight", "kv_b_proj.weight", "o_proj.weight")):
                p, s = _pack_symmetric_int4(v, group_size=32)
                base_k = save_k[: -len(".weight")]
                out_tensors[f"{base_k}.weight_packed"] = p
                out_tensors[f"{base_k}.weight_scale"] = s
                ref_sd[k].copy_(unpack_int4_symmetric(p, s, v.shape[0], v.shape[1], 32, dtype=v.dtype))
            elif k.endswith("mlp.experts.gate_up_proj"):
                base_exp = save_k[: -len(".gate_up_proj")]
                for e in range(4):
                    g_w, u_w = v[e].chunk(2, dim=0)
                    gp, gs = _pack_symmetric_int4(g_w, group_size=32)
                    up, us = _pack_symmetric_int4(u_w, group_size=32)
                    out_tensors[f"{base_exp}.{e}.gate_proj.weight_packed"] = gp
                    out_tensors[f"{base_exp}.{e}.gate_proj.weight_scale"] = gs
                    out_tensors[f"{base_exp}.{e}.up_proj.weight_packed"] = up
                    out_tensors[f"{base_exp}.{e}.up_proj.weight_scale"] = us
                    g_dec = unpack_int4_symmetric(gp, gs, g_w.shape[0], g_w.shape[1], 32, dtype=v.dtype)
                    u_dec = unpack_int4_symmetric(up, us, u_w.shape[0], u_w.shape[1], 32, dtype=v.dtype)
                    ref_sd[k][e].copy_(torch.cat([g_dec, u_dec], dim=0))
            elif k.endswith("mlp.experts.down_proj"):
                base_exp = save_k[: -len(".down_proj")]
                for e in range(4):
                    dp, ds = _pack_symmetric_int4(v[e], group_size=32)
                    out_tensors[f"{base_exp}.{e}.down_proj.weight_packed"] = dp
                    out_tensors[f"{base_exp}.{e}.down_proj.weight_scale"] = ds
                    ref_sd[k][e].copy_(
                        unpack_int4_symmetric(dp, ds, v[e].shape[0], v[e].shape[1], 32, dtype=v.dtype)
                    )
            else:
                out_tensors[save_k] = v.clone()
        safetensors_torch.save_file(out_tensors, str(ckpt_dir / "model.safetensors"))
        return ckpt_dir, ref_model

    def test_checkpoints_1_to_4_mistral4_packed_cache_rope_microbatch_and_moe_health(self):
        from transformers.cache_utils import DynamicCache
        from swarm_reason.packed_int4 import PackedInt4Linear, PackedInt4MoeExperts, load_packed_int4_model
        from swarm_reason.torch_backend import PreallocDynamicCache, TorchBackend

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir, ref_model = self._build_tiny_mistral4_checkpoint(Path(tmp))
            loaded, _ = load_packed_int4_model(ckpt_dir, dtype=torch.float32, device=torch.device("cpu"))
            self.assertIsInstance(loaded.model.layers[0].self_attn.kv_b_proj, PackedInt4Linear)
            self.assertIsInstance(loaded.model.layers[0].mlp.experts, PackedInt4MoeExperts)

            # Checkpoint 1: Loaded packed Mistral-4 matches dequantized reference logits.
            inp = torch.tensor([[1, 5, 12, 7, 3]], dtype=torch.long)
            with torch.no_grad():
                logits_ref = ref_model(input_ids=inp).logits
                logits_got = loaded(input_ids=inp).logits
            self.assertLess(torch.max(torch.abs(logits_ref - logits_got)).item(), 1e-4)

            # Checkpoint 2: PreallocDynamicCache multi-token prefill + single-token decode + crop rollback.
            c_native = DynamicCache()
            c_pre = PreallocDynamicCache(extra_capacity=32)
            with torch.no_grad():
                out_n1 = loaded(input_ids=inp[:, :4], past_key_values=c_native, use_cache=True).logits
                out_p1 = loaded(input_ids=inp[:, :4], past_key_values=c_pre, use_cache=True).logits
                self.assertLess(torch.max(torch.abs(out_n1 - out_p1)).item(), 1e-5)
                out_n2 = loaded(input_ids=inp[:, 4:], past_key_values=c_native, use_cache=True).logits
                out_p2 = loaded(input_ids=inp[:, 4:], past_key_values=c_pre, use_cache=True).logits
                self.assertLess(torch.max(torch.abs(out_n2 - out_p2)).item(), 1e-5)
                # Rollback to length 4 and replay token 4.
                c_pre.crop(4)
                self.assertEqual(c_pre.get_seq_length(), 4)
                out_p2_replay = loaded(
                    input_ids=inp[:, 4:],
                    position_ids=torch.tensor([[4]]),
                    past_key_values=c_pre,
                    use_cache=True,
                ).logits
                self.assertLess(torch.max(torch.abs(out_n2 - out_p2_replay)).item(), 1e-5)

            # Checkpoint 3: Forward AND backward MLA YaRN RoPE relocation matches native reference.
            backend = TorchBackend.from_loaded(loaded, _ToyTokenizer(), micro_batch_size=2)
            brief = backend.append([], [1, 2, 3, 4, 5])
            tail = backend.append([brief], [20, 21, 22])
            # Move tail backward from origin=5 to position=0, and brief forward from origin=0 to position=3.
            relocated = backend._assemble([tail, brief])
            c_tail_at_0 = DynamicCache()
            with torch.no_grad():
                loaded.model(input_ids=torch.tensor([[20, 21, 22]]), past_key_values=c_tail_at_0, use_cache=True)
            # Check content (k_nope) preserved and rotary tail (k_rope) rotated cleanly on layer 0.
            self.assertLess(
                torch.max(torch.abs(relocated.layers[0].keys[:, :, :3, :] - c_tail_at_0.layers[0].keys)).item(),
                1e-4,
            )

            # Microbatched reason_batch (batch_size=3 with micro_batch_size=2) matches sequential.
            prefixes = [[brief], [brief, tail], [brief]]
            focuses = [[30, 31], [32, 33, 34], [35, 36]]
            batched = backend.reason_batch(prefixes, focuses, steps=3)
            backend.micro_batch_size = 1
            sequential = backend.reason_batch(prefixes, focuses, steps=3)
            for b_tr, s_tr in zip(batched, sequential):
                self.assertEqual(b_tr.block.length, s_tr.block.length)
                self.assertLess(float(max(abs(b_tr.mean - s_tr.mean))), 1e-4)

            # Order-antisymmetric pairwise reviewer & batched review parity.
            ab = backend.compare_pair(brief, "[/INST]", "alpha", "beta", steps=2, instruction="Pick")
            ba = backend.compare_pair(brief, "[/INST]", "beta", "alpha", steps=2, instruction="Pick")
            self.assertAlmostEqual(ab, -ba, places=4)

            backend.micro_batch_size = 4
            batched_margins = backend.compare_pairs_batch(
                brief,
                [("alpha", "beta"), ("beta", "alpha")],
                steps=2,
                instruction="Pick",
                suffix="[/INST]",
            )
            self.assertAlmostEqual(batched_margins[0], ab, places=4)
            self.assertAlmostEqual(batched_margins[1], ba, places=4)

            # Direct zero-step pairwise review with Candidate-A KV prefix reuse across 3 drafts (3 pairs = 6 reads).
            tri_pairs = [("alpha", "beta"), ("alpha", "gamma"), ("beta", "gamma")]
            z_multi = backend.compare_pairs_batch(
                brief,
                tri_pairs,
                steps=0,
                instruction="Pick",
                suffix="[/INST]",
            )
            for (p_a, p_b), got_m in zip(tri_pairs, z_multi):
                exp_m = backend.compare_pair(brief, "[/INST]", p_a, p_b, steps=0, instruction="Pick")
                self.assertAlmostEqual(got_m, exp_m, places=4)
            z_rev = backend.compare_pair(brief, "[/INST]", "beta", "alpha", steps=0, instruction="Pick")
            self.assertAlmostEqual(z_multi[0], -z_rev, places=4)

            # Batched greedy decode with per-row temperatures and heterogeneous lengths matches sequential in original order.
            backend.micro_batch_size = 2
            dec_blks = [[brief], [brief, tail], [brief, tail, tail], [brief]]
            dec_ids = [[40, 41, 42], [43, 44], [45, 46, 47, 48], [49, 50]]
            batched_dec = backend.decode_batch(dec_blks, dec_ids, max_tokens=6, temperature=[0.0, 0.0, 0.0, 0.0])
            seq_dec = [backend.decode(b, i, max_tokens=6, temperature=0.0) for b, i in zip(dec_blks, dec_ids)]
            for got_d, exp_d in zip(batched_dec, seq_dec):
                self.assertEqual(got_d[0], exp_d[0])
                self.assertEqual(got_d[2], exp_d[2])

            # Verify untied MoE Mistral-4 uses VocabSimplexAligner (in-manifold, excludes EOS) and _pack_decode_chunks.
            from swarm_reason.torch_backend import VocabSimplexAligner, _pack_decode_chunks

            self.assertIsInstance(backend.aligner, VocabSimplexAligner)
            self.assertIn(2, backend.aligner.forbid_ids)  # EOS forbidden in latent steps
            # Round 2 Mistral-4 context profile: [derive=7685, challenge=5585, synthesize=9763, explore=5465] at 0.5625 MiB/tok
            kv_bpt = 36 * 32 * 256 * 2
            packed_8g = _pack_decode_chunks([7685, 5585, 9763, 5465], max_batch=4, kv_bytes_per_token=kv_bpt, max_batch_kv_bytes=8 * 1024**3)
            self.assertEqual(packed_8g, [[3, 1], [0], [2]])  # Safe 8 GiB cap: B=2 for explore+challenge, B=1 for long parent revisions
            # Short/medium Round 1 contexts pack all 4 into a single B=4 batch within 8 GiB
            packed_r1_short = _pack_decode_chunks([3500, 3500, 3490, 3490], max_batch=4, kv_bytes_per_token=kv_bpt, max_batch_kv_bytes=8 * 1024**3)
            self.assertEqual(packed_r1_short, [[2, 3, 0, 1]])
            # Long 1200-word Round 1 contexts split cleanly into two B=2 batches within 8 GiB
            packed_r1_long = _pack_decode_chunks([5470, 5470, 5460, 5460], max_batch=4, kv_bytes_per_token=kv_bpt, max_batch_kv_bytes=8 * 1024**3)
            self.assertEqual(packed_r1_long, [[2, 3], [0, 1]])

            # Parent-seeded speculative PromptLookupIndex decode produces exact greedy parity.
            spec_dec = backend.decode(
                [brief, tail],
                [43, 44],
                max_tokens=6,
                temperature=0.0,
                source_token_pools=[[1, 2, 3, 4, 5, 20, 21, 22, 43, 44, 10, 11, 12]],
            )
            self.assertEqual(spec_dec[0], seq_dec[1][0])
            self.assertEqual(spec_dec[2], seq_dec[1][2])

            # Cooperative stop_event aborts cleanly via RunCancelled.
            import threading
            from swarm_reason.backends import RunCancelled

            stop_ev = threading.Event()
            stop_ev.set()
            with self.assertRaises(RunCancelled):
                backend.decode_batch(dec_blks, dec_ids, max_tokens=6, temperature=0.0, stop_event=stop_ev)

            # End-to-end parallel round Solver (batched agents + batched decode + batched top-K review).
            from swarm_reason.solver import Options, Solver
            from swarm_reason.writing import WritingBrief

            solver = Solver(backend_instance=backend)
            brief_obj = WritingBrief("Test topic", 12, "Readers", "Direct", "essay")
            res = solver.solve(
                brief_obj,
                Options(rounds=2, swarms=2, agents=2, keep=2, steps=2, review_steps=1, review_top_k=1, max_tokens=10),
            )
            self.assertGreaterEqual(len(res.candidates), 1)
            self.assertIn("decode_s", res.stage_timings)

            # Checkpoint 4: MoE router & latent-stepping health diagnostic + >64-token prefill parity.
            health = backend.check_latent_health([1, 2, 3, 4], steps=4)
            self.assertTrue(health["all_finite"])
            self.assertTrue(health["is_moe"])
            self.assertGreater(health["unique_active_experts"], 0)
            self.assertIsNotNone(health["mean_router_entropy"])

            long_inp = torch.randint(1, 100, (1, 80), dtype=torch.long)
            with torch.no_grad():
                l_ref = ref_model(input_ids=long_inp).logits
                l_got = loaded(input_ids=long_inp).logits
            self.assertLess(torch.max(torch.abs(l_ref - l_got)).item(), 1e-4)

            # Checkpoint 5: Spark latent engine — assistant/[THINK] framing, simplex entropy,
            # latent-only KV slicing, RoPE-consistent dedup, sequential relay batching, early halting,
            # and mismatched-latent causal control.
            think_ids = backend.latent_think_prefix_ids()
            self.assertTrue(len(think_ids) >= 1)
            h_sample = torch.randn(2, 1, 64, dtype=torch.float32)
            emb_s, ent_s = backend.aligner.project_with_entropy(h_sample)
            self.assertEqual(emb_s.shape, (2, 1, 64))
            self.assertEqual(ent_s.shape, (2,))
            self.assertTrue(bool(((ent_s >= 0.0) & (ent_s <= 1.0001)).all().item()))

            # Latent-only + think framing: batched matches sequential and returns only latent steps (no focus/open tokens).
            backend.micro_batch_size = 2
            lo_batched = backend.reason_batch(prefixes, focuses, steps=3, latent_framing="think", latent_only=True)
            backend.micro_batch_size = 1
            lo_seq = backend.reason_batch(prefixes, focuses, steps=3, latent_framing="think", latent_only=True)
            for b_tr, s_tr in zip(lo_batched, lo_seq):
                self.assertEqual(b_tr.block.length, 3)
                self.assertEqual(s_tr.block.length, 3)
                self.assertEqual(b_tr.steps_used, 3)
                self.assertLess(float(max(abs(b_tr.mean - s_tr.mean))), 1e-4)

            # Full block + think framing excludes open_ids cleanly and maintains batched/sequential parity.
            backend.micro_batch_size = 2
            full_think_b = backend.reason_batch(prefixes, focuses, steps=3, latent_framing="think", latent_only=False)
            backend.micro_batch_size = 1
            full_think_s = backend.reason_batch(prefixes, focuses, steps=3, latent_framing="think", latent_only=False)
            for f_ids, b_tr, s_tr in zip(focuses, full_think_b, full_think_s):
                self.assertEqual(b_tr.block.length, len(f_ids) + 3)
                self.assertEqual(s_tr.block.length, len(f_ids) + 3)
                self.assertLess(float(max(abs(b_tr.mean - s_tr.mean))), 1e-4)

            # Sequential 3-stage relay: batched (B=2) matches sequential (B=1) and decodes cleanly.
            relay_prefs = [[brief], [brief, tail]]
            relay_stages = [
                [[30, 31], [32, 33, 34], [35, 36]],
                [[37, 38, 39], [40, 41], [42, 43, 44]],
            ]
            backend.micro_batch_size = 2
            rel_b = backend.reason_relay_batch(
                relay_prefs, relay_stages, [2, 2, 2], latent_framing="think", latent_only=True
            )
            backend.micro_batch_size = 1
            rel_s = backend.reason_relay_batch(
                relay_prefs, relay_stages, [2, 2, 2], latent_framing="think", latent_only=True
            )
            for b_tr, s_tr in zip(rel_b, rel_s):
                self.assertEqual(b_tr.block.length, 6)
                self.assertEqual(b_tr.steps_used, 6)
                self.assertLess(float(max(abs(b_tr.mean - s_tr.mean))), 1e-4)
            rel_dec = backend.decode([brief, rel_b[0].block], [40, 41], max_tokens=4, temperature=0.0)
            self.assertGreaterEqual(rel_dec[2], 0)

            # Early halting stops before full step cap when drift/entropy threshold triggers.
            backend.micro_batch_size = 2
            halted = backend.reason_batch(
                prefixes[:2],
                focuses[:2],
                steps=8,
                latent_framing="think",
                latent_only=True,
                early_stop=True,
                min_steps=2,
                drift_threshold=2.0,
            )
            for tr in halted:
                self.assertLess(tr.steps_used, 8)
                self.assertEqual(tr.block.length, tr.steps_used)

            # Health check under think framing reports simplex entropy metrics.
            health_think = backend.check_latent_health([1, 2, 3, 4], steps=4, latent_framing="think")
            self.assertTrue(health_think["all_finite"])
            self.assertEqual(health_think["latent_framing"], "think")
            self.assertIsNotNone(health_think["mean_simplex_entropy"])
            self.assertIsNotNone(health_think["min_simplex_entropy"])

            # End-to-end Solver on TorchBackend with hybrid-relay AND mismatched-latent causal control.
            res_relay = solver.solve(
                brief_obj,
                Options(
                    rounds=2,
                    swarms=2,
                    agents=2,
                    keep=1,
                    steps=6,
                    review_steps=0,
                    max_tokens=8,
                    latent_topology="hybrid-relay",
                ),
            )
            self.assertGreaterEqual(len(res_relay.candidates), 1)
            self.assertEqual(res_relay.configuration["latent_config"]["topology"], "hybrid-relay")
            self.assertEqual(res_relay.configuration["latent_config"]["framing"], "think")

            res_mm = solver.solve(
                brief_obj,
                Options(
                    mode="mismatched-latent",
                    rounds=1,
                    swarms=2,
                    agents=2,
                    keep=1,
                    steps=4,
                    review_steps=0,
                    max_tokens=8,
                    latent_topology="hybrid-relay",
                ),
            )
            self.assertGreaterEqual(len(res_mm.candidates), 1)

    def test_triton_w4a16_kernels_when_cuda_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Triton W4A16 kernel test")
        from swarm_reason.triton_w4a16 import HAS_TRITON, triton_int4_linear
        from swarm_reason.packed_int4 import PackedInt4MoeExperts, unpack_int4_symmetric
        import torch.nn.functional as F

        if not HAS_TRITON:
            self.skipTest("triton not installed")
        torch.manual_seed(0)
        dev = torch.device("cuda")
        N, K, gs = 256, 256, 32
        wp = torch.randint(-(2**31), 2**31 - 1, (N, K // 8), dtype=torch.int32, device=dev)
        ws = (torch.randn(N, K // gs, dtype=torch.float32, device=dev) * 0.02).contiguous()
        bias = torch.randn(N, dtype=torch.float32, device=dev)
        x = torch.randn(4, K, dtype=torch.float32, device=dev)
        ref = F.linear(x, unpack_int4_symmetric(wp, ws, N, K, gs, dtype=torch.float32), bias)
        got = triton_int4_linear(x, wp, ws, N, K, gs, bias=bias)
        self.assertLess(torch.max(torch.abs(ref - got)).item(), 1e-4)

        moe = PackedInt4MoeExperts(8, 256, 128, gs, "silu", dtype=torch.float32, device=dev)
        moe.gate_packed.random_(-(2**31), 2**31 - 1)
        moe.up_packed.random_(-(2**31), 2**31 - 1)
        moe.down_packed.random_(-(2**31), 2**31 - 1)
        moe.gate_scale.normal_(0, 0.02)
        moe.up_scale.normal_(0, 0.02)
        moe.down_scale.normal_(0, 0.02)
        # Small-batch decode path (T=4 <= 16)
        xm = torch.randn(4, 256, dtype=torch.float32, device=dev)
        idx = torch.randint(0, 8, (4, 4), device=dev)
        w = torch.softmax(torch.randn(4, 4, device=dev), dim=-1)
        got_m = moe(xm, idx, w)
        moe.hidden_act = "silu_fallback"
        ref_m = moe(xm, idx, w)
        self.assertLess(torch.max(torch.abs(ref_m - got_m)).item(), 1e-4)

        # Grouped Tensor-Core prefill path (T=128 > 16) in both FP32 and BF16!
        moe.hidden_act = "silu"
        xp = torch.randn(128, 256, dtype=torch.float32, device=dev)
        idx_p = torch.randint(0, 8, (128, 4), device=dev)
        w_p = torch.softmax(torch.randn(128, 4, device=dev), dim=-1)
        got_p = moe(xp, idx_p, w_p)
        moe.hidden_act = "silu_fallback"
        ref_p = moe(xp, idx_p, w_p)
        self.assertLess(torch.max(torch.abs(ref_p - got_p)).item(), 1e-4)

        moe_bf = PackedInt4MoeExperts(8, 256, 128, gs, "silu", dtype=torch.bfloat16, device=dev)
        moe_bf.gate_packed.copy_(moe.gate_packed)
        moe_bf.up_packed.copy_(moe.up_packed)
        moe_bf.down_packed.copy_(moe.down_packed)
        moe_bf.gate_scale.copy_(moe.gate_scale.bfloat16())
        moe_bf.up_scale.copy_(moe.up_scale.bfloat16())
        moe_bf.down_scale.copy_(moe.down_scale.bfloat16())
        xp_bf = xp.bfloat16()
        got_bf = moe_bf(xp_bf, idx_p, w_p)
        moe_bf.hidden_act = "silu_fallback"
        ref_bf = moe_bf(xp_bf, idx_p, w_p)
        # BF16 has 7 mantissa bits (~0.8% ULP) and fused FP32 SiLU avoids intermediate BF16 rounding.
        torch.testing.assert_close(got_bf.float(), ref_bf.float(), rtol=3e-2, atol=7e-2)


if __name__ == "__main__":
    unittest.main()
