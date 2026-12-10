import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

try:
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from swarm_reason.latent import Alignment, Block, Trace, assemble, diverse, prefill, reason, rotate_keys

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from swarm_reason.solver import Options, Solver


def tiny_model(tied=False):
    return Model(ModelArgs(
        model_type="qwen3", hidden_size=32, num_hidden_layers=2, intermediate_size=48,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=80, num_key_value_heads=2,
        max_position_embeddings=512, head_dim=8, tie_word_embeddings=tied, rope_theta=10000,
    ))


@unittest.skipUnless(HAS_MLX, "mlx and mlx-lm required")
class LatentTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(5)
        self.model = tiny_model()

    def test_eight_steps_cannot_use_a_vocabulary_head_or_sampler(self):
        alignment = Alignment.fit(self.model, chunk=19)
        cache = assemble(self.model, [])
        calls = []
        def backbone(ids, cache, input_embeddings=None):
            calls.append((ids, input_embeddings))
            return self.model.model(ids, cache=cache, input_embeddings=input_embeddings)
        with patch.object(self.model, "lm_head", Mock(side_effect=AssertionError("vocabulary head"))), \
             patch("mlx.core.random.categorical", side_effect=AssertionError("sampled token")):
            trace = reason(backbone, alignment, cache, [1, 4, 6], 8)
        self.assertEqual(len(calls), 9)
        self.assertIsNone(calls[0][1])
        for ids, embedding in calls[1:]:
            self.assertIsNone(ids)
            self.assertEqual(embedding.shape, (1, 1, 32))
            np.testing.assert_allclose(mx.linalg.norm(embedding).item(), alignment.norm.item(), rtol=1e-5)
        self.assertEqual(trace.block.length, 3 + 8)
        self.assertTrue(all(layer.offset == 11 for layer in cache))

    def test_alignment_matches_direct_ridge_solution(self):
        for model in [self.model, tiny_model(tied=True)]:
            align = Alignment.fit(model, chunk=17)
            x = np.asarray(model.model.embed_tokens.weight)
            y = x if model.args.tie_word_embeddings else np.asarray(model.lm_head.weight)
            expected = np.linalg.solve(y.T @ y + 1e-3 * np.eye(32), y.T @ x)
            np.testing.assert_allclose(align.matrix, expected, atol=1e-5)

    def test_relocated_keys_match_native_rope_in_both_directions(self):
        k = mx.random.normal((1, 2, 6, 8))
        rope = self.model.layers[0].self_attn.rope
        for src, dest in [(3, 21), (25, 5)]:
            moved = rotate_keys(rope(k, offset=src), dest - src, rope)
            np.testing.assert_allclose(moved, rope(k, offset=dest), atol=1e-5)

    def test_cache_split_merge_and_shared_prefix(self):
        prefix = assemble(self.model, [])
        self.model.model(mx.array([[1, 2, 3]]), cache=prefix)
        brief = Block.from_cache(prefix)
        branch = assemble(self.model, [brief])
        self.model.model(mx.array([[4, 5]]), cache=branch)
        tail = Block.from_cache(branch, 3)
        merged = assemble(self.model, [brief, tail], decoding=True)
        actual = self.model(mx.array([[6]]), cache=merged)
        expected = self.model(mx.array([[1, 2, 3, 4, 5, 6]]))[:, -1:, :]
        np.testing.assert_allclose(actual, expected, atol=1e-4)
        self.assertEqual(brief.length, 3)
        relocated = assemble(self.model, [tail, brief])
        for i, layer in enumerate(relocated):
            values = layer.keys_and_values()[1]
            np.testing.assert_array_equal(values[:, :, :2], tail.layers[i][1])
            np.testing.assert_array_equal(values[:, :, 2:], brief.layers[i][1])

    def test_chunked_prefill_matches_full_context(self):
        ids = list(range(15))
        cached = prefill(self.model.model, assemble(self.model, []), ids, chunk=4)
        full = self.model.model(mx.array([ids]))[:, -1:, :]
        np.testing.assert_allclose(cached, full, atol=1e-4)

    def test_novelty_selection_handles_identical_agents(self):
        traces = [Trace(None, mx.array([1., 2.])) for _ in range(4)]
        self.assertEqual(diverse(traces, 3), [0, 1, 2])

    def test_writer_conditions_on_the_selected_latent_block(self):
        model = self.model
        cache = assemble(model, [])
        model.model(mx.array([[2, 3]]), cache=cache)
        brief = Block.from_cache(cache)
        alignment = Alignment.fit(model)
        def writer_logits(focus):
            branch = assemble(model, [brief])
            trace = reason(model.model, alignment, branch, focus, 3)
            merged = assemble(model, [brief, trace.block], decoding=True)
            return np.asarray(model(mx.array([[13]]), cache=merged))
        self.assertFalse(np.allclose(writer_logits([5, 9]), writer_logits([7, 11])))

    def test_reviewer_is_order_antisymmetric_and_does_not_sample(self):
        solver = object.__new__(Solver)
        solver.model = self.model
        solver.context = 512
        solver._alignment = Alignment.fit(self.model)
        solver.label_weights = self.model.lm_head.weight[:2].astype(mx.float32)
        solver.encode = lambda s: [ord(c) % self.model.args.vocab_size for c in s]
        brief = solver.append([], [1, 2, 3])
        a, b = SimpleNamespace(text="alpha"), SimpleNamespace(text="beta")
        with patch("mlx.core.random.categorical", side_effect=AssertionError("sampled verdict")):
            ab = solver.compare(brief, "", a, b, 2)
            ba = solver.compare(brief, "", b, a, 2)
        self.assertAlmostEqual(ab, -ba)

    def test_challenger_checks_brief_before_seeing_parent(self):
        solver = object.__new__(Solver)
        solver.model = self.model
        solver.context = 512
        solver._alignment = Alignment.fit(self.model)
        solver.encode = lambda text: [7, 8]
        brief = solver.append([], [1, 2, 3])
        parent = solver.append([brief], [4, 5])
        starts = []
        def record_start(backbone, alignment, cache, ids, steps):
            starts.append(cache[0].offset)
            return reason(backbone, alignment, cache, ids, steps)
        with patch("swarm_reason.solver.reason", side_effect=record_start):
            solver.swarm(brief, [parent], "Check", Options(agents=2, keep=2, steps=2),
                         role_offset=0, independent_check=True)
        self.assertEqual(starts, [brief.length, brief.length + parent.length])

    def test_latent_only_slicing_and_drift_early_stopping(self):
        alignment = Alignment.fit(self.model, chunk=19)
        cache = assemble(self.model, [])
        tr = reason(self.model.model, alignment, cache, [1, 4, 6], 6, open_ids=[7, 8], latent_only=True)
        self.assertEqual(tr.block.length, 6)
        self.assertEqual(tr.block.origin, 5)
        self.assertEqual(tr.steps_used, 6)

        cache2 = assemble(self.model, [])
        tr_early = reason(
            self.model.model,
            alignment,
            cache2,
            [1, 4, 6],
            8,
            latent_only=True,
            early_stop=True,
            min_steps=2,
            drift_threshold=2.0,  # Guaranteed halt after 2 consecutive checks past min_steps
        )
        self.assertLess(tr_early.steps_used, 8)
        self.assertEqual(tr_early.block.length, tr_early.steps_used)


if __name__ == "__main__":
    unittest.main()
