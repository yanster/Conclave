"""Fused Triton W4A16 CUDA kernels (Split-K GEMV + tiled MoE) for `compressed-tensors` INT4 weights.

Eliminates intermediate BF16 dequantization buffers and per-expert CPU/GPU syncs
for `PackedInt4Linear` and `PackedInt4MoeExperts` (e.g. `Mistral-Small-4-119B-2603`)
during decode (M=1) and micro-batched latent stepping (M<=16).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _w4a16_linear_splitk_kernel(
        x_ptr,
        wp_ptr,
        sc_ptr,
        part_ptr,
        N,
        K,
        K_PACK,
        K_GROUPS,
        stride_wpn,
        stride_wpk,
        stride_scn,
        stride_sck,
        stride_ps,
        stride_pn,
        SPLIT_K: tl.constexpr,
        WORDS_PER_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KW: tl.constexpr,
    ):
        """High-occupancy Split-K W4A16 GEMV kernel for M=1 decode."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        kw_per_split = tl.cdiv(K_PACK, SPLIT_K)
        kw_begin = pid_k * kw_per_split
        kw_end = tl.minimum(kw_begin + kw_per_split, K_PACK)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for kw_start in range(kw_begin, kw_end, BLOCK_KW):
            offs_kw = kw_start + tl.arange(0, BLOCK_KW)
            mask_kw = offs_kw < kw_end
            mask_2d = mask_n[:, None] & mask_kw[None, :]

            wp = tl.load(
                wp_ptr + offs_n[:, None] * stride_wpn + offs_kw[None, :] * stride_wpk,
                mask=mask_2d,
                other=0,
            )
            offs_g = offs_kw // WORDS_PER_GROUP
            mask_g = mask_n[:, None] & (offs_g[None, :] < K_GROUPS) & mask_kw[None, :]
            sc = tl.load(
                sc_ptr + offs_n[:, None] * stride_scn + offs_g[None, :] * stride_sck,
                mask=mask_g,
                other=0.0,
            ).to(tl.float32)

            base_k = offs_kw * 8
            dot_kw = tl.zeros((BLOCK_N, BLOCK_KW), dtype=tl.float32)
            x_sum = tl.zeros((BLOCK_KW,), dtype=tl.float32)
            for b in tl.static_range(8):
                k_col = base_k + b
                mask_k = (k_col < K) & mask_kw
                xb = tl.load(x_ptr + k_col, mask=mask_k, other=0.0).to(tl.float32)
                nib = ((wp >> (b * 4)) & 0xF).to(tl.float32)
                dot_kw += nib * xb[None, :]
                x_sum += xb

            acc += tl.sum((dot_kw - 8.0 * x_sum[None, :]) * sc, axis=1)

        tl.store(part_ptr + pid_k * stride_ps + offs_n * stride_pn, acc, mask=mask_n)

    @triton.jit
    def _w4a16_linear_kernel(
        x_ptr,
        wp_ptr,
        sc_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        K_PACK,
        K_GROUPS,
        stride_xm,
        stride_xk,
        stride_wpn,
        stride_wpk,
        stride_scn,
        stride_sck,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
        WORDS_PER_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row_ptr = x_ptr + pid_m * stride_xm

        for kw_start in range(0, K_PACK, BLOCK_KW):
            offs_kw = kw_start + tl.arange(0, BLOCK_KW)
            mask_kw = offs_kw < K_PACK
            mask_2d = mask_n[:, None] & mask_kw[None, :]

            wp = tl.load(
                wp_ptr + offs_n[:, None] * stride_wpn + offs_kw[None, :] * stride_wpk,
                mask=mask_2d,
                other=0,
            )
            offs_g = offs_kw // WORDS_PER_GROUP
            mask_g = mask_n[:, None] & (offs_g[None, :] < K_GROUPS) & mask_kw[None, :]
            sc = tl.load(
                sc_ptr + offs_n[:, None] * stride_scn + offs_g[None, :] * stride_sck,
                mask=mask_g,
                other=0.0,
            ).to(tl.float32)

            base_k = offs_kw * 8
            dot_kw = tl.zeros((BLOCK_N, BLOCK_KW), dtype=tl.float32)
            x_sum = tl.zeros((BLOCK_KW,), dtype=tl.float32)
            for b in tl.static_range(8):
                k_col = base_k + b
                mask_k = k_col < K
                xb = tl.load(x_row_ptr + k_col * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
                nib = ((wp >> (b * 4)) & 0xF).to(tl.float32)
                dot_kw += nib * xb[None, :]
                x_sum += xb

            acc += tl.sum((dot_kw - 8.0 * x_sum[None, :]) * sc, axis=1)

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias

        tl.store(out_ptr + pid_m * stride_om + offs_n * stride_on, acc, mask=mask_n)

    @triton.jit
    def _moe_w4a16_gate_up_silu_kernel(
        x_ptr,
        topk_idx_ptr,
        gp_ptr,
        gs_ptr,
        up_ptr,
        us_ptr,
        mid_ptr,
        TOP_K,
        INTER,
        HIDDEN,
        K_PACK,
        K_GROUPS,
        stride_xt,
        stride_xk,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_mp,
        stride_mn,
        WORDS_PER_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_pair = tl.program_id(1)

        tok_idx = pid_pair // TOP_K
        exp_idx = tl.load(topk_idx_ptr + pid_pair).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

        x_row_ptr = x_ptr + tok_idx * stride_xt
        gp_base = gp_ptr + exp_idx * stride_pe
        gs_base = gs_ptr + exp_idx * stride_se
        up_base = up_ptr + exp_idx * stride_pe
        us_base = us_ptr + exp_idx * stride_se

        for kw_start in range(0, K_PACK, BLOCK_KW):
            offs_kw = kw_start + tl.arange(0, BLOCK_KW)
            mask_kw = offs_kw < K_PACK
            mask_2d = mask_n[:, None] & mask_kw[None, :]

            offs_g = offs_kw // WORDS_PER_GROUP
            mask_g = mask_n[:, None] & (offs_g[None, :] < K_GROUPS) & mask_kw[None, :]

            gp = tl.load(gp_base + offs_n[:, None] * stride_pn + offs_kw[None, :] * stride_pk, mask=mask_2d, other=0)
            gs = tl.load(gs_base + offs_n[:, None] * stride_sn + offs_g[None, :] * stride_sk, mask=mask_g, other=0.0).to(tl.float32)
            up = tl.load(up_base + offs_n[:, None] * stride_pn + offs_kw[None, :] * stride_pk, mask=mask_2d, other=0)
            us = tl.load(us_base + offs_n[:, None] * stride_sn + offs_g[None, :] * stride_sk, mask=mask_g, other=0.0).to(tl.float32)

            base_k = offs_kw * 8
            dot_g = tl.zeros((BLOCK_N, BLOCK_KW), dtype=tl.float32)
            dot_u = tl.zeros((BLOCK_N, BLOCK_KW), dtype=tl.float32)
            x_sum = tl.zeros((BLOCK_KW,), dtype=tl.float32)
            for b in tl.static_range(8):
                k_col = base_k + b
                mask_k = k_col < HIDDEN
                xb = tl.load(x_row_ptr + k_col * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
                shift = b * 4
                nib_g = ((gp >> shift) & 0xF).to(tl.float32)
                nib_u = ((up >> shift) & 0xF).to(tl.float32)
                dot_g += nib_g * xb[None, :]
                dot_u += nib_u * xb[None, :]
                x_sum += xb

            acc_g += tl.sum((dot_g - 8.0 * x_sum[None, :]) * gs, axis=1)
            acc_u += tl.sum((dot_u - 8.0 * x_sum[None, :]) * us, axis=1)

        silu_g = acc_g * tl.sigmoid(acc_g)
        mid_val = silu_g * acc_u
        tl.store(mid_ptr + pid_pair * stride_mp + offs_n * stride_mn, mid_val, mask=mask_n)

    @triton.jit
    def _moe_w4a16_down_kernel(
        mid_ptr,
        topk_idx_ptr,
        topk_w_ptr,
        dp_ptr,
        ds_ptr,
        out_ptr,
        HIDDEN,
        INTER,
        K_PACK,
        K_GROUPS,
        stride_mp,
        stride_mk,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_op,
        stride_on,
        WORDS_PER_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_pair = tl.program_id(1)

        exp_idx = tl.load(topk_idx_ptr + pid_pair).to(tl.int64)
        tok_w = tl.load(topk_w_ptr + pid_pair).to(tl.float32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < HIDDEN

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        m_row_ptr = mid_ptr + pid_pair * stride_mp
        dp_base = dp_ptr + exp_idx * stride_pe
        ds_base = ds_ptr + exp_idx * stride_se

        for kw_start in range(0, K_PACK, BLOCK_KW):
            offs_kw = kw_start + tl.arange(0, BLOCK_KW)
            mask_kw = offs_kw < K_PACK
            mask_2d = mask_n[:, None] & mask_kw[None, :]

            offs_g = offs_kw // WORDS_PER_GROUP
            mask_g = mask_n[:, None] & (offs_g[None, :] < K_GROUPS) & mask_kw[None, :]

            dp = tl.load(dp_base + offs_n[:, None] * stride_pn + offs_kw[None, :] * stride_pk, mask=mask_2d, other=0)
            ds = tl.load(ds_base + offs_n[:, None] * stride_sn + offs_g[None, :] * stride_sk, mask=mask_g, other=0.0).to(tl.float32)

            base_k = offs_kw * 8
            dot_kw = tl.zeros((BLOCK_N, BLOCK_KW), dtype=tl.float32)
            m_sum = tl.zeros((BLOCK_KW,), dtype=tl.float32)
            for b in tl.static_range(8):
                k_col = base_k + b
                mask_k = k_col < INTER
                mb = tl.load(m_row_ptr + k_col * stride_mk, mask=mask_k, other=0.0).to(tl.float32)
                nib = ((dp >> (b * 4)) & 0xF).to(tl.float32)
                dot_kw += nib * mb[None, :]
                m_sum += mb

            acc += tl.sum((dot_kw - 8.0 * m_sum[None, :]) * ds, axis=1)

        tl.store(out_ptr + pid_pair * stride_op + offs_n * stride_on, acc * tok_w, mask=mask_n)

    @triton.jit
    def _moe_w4a16_grouped_gate_up_silu_kernel(
        x_ptr,
        sorted_tok_ptr,
        tile_exp_ptr,
        tile_start_ptr,
        tile_len_ptr,
        gp_ptr,
        gs_ptr,
        up_ptr,
        us_ptr,
        mid_ptr,
        INTER,
        HIDDEN,
        stride_xt,
        stride_xk,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_mp,
        stride_mn,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        """Fused grouped Tensor-Core W4A16 gate+up+SiLU kernel for MoE prefill (zero BF16 weight DRAM writes)."""
        pid_n = tl.program_id(0)
        pid_t = tl.program_id(1)

        exp_idx = tl.load(tile_exp_ptr + pid_t).to(tl.int64)
        t_start = tl.load(tile_start_ptr + pid_t)
        t_len = tl.load(tile_len_ptr + pid_t)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < t_len
        pair_pos = t_start + offs_m
        tok_ids = tl.load(sorted_tok_ptr + pair_pos, mask=mask_m, other=0).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER

        gp_base = gp_ptr + exp_idx * stride_pe
        gs_base = gs_ptr + exp_idx * stride_se
        up_base = up_ptr + exp_idx * stride_pe
        us_base = us_ptr + exp_idx * stride_se

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_start in range(0, HIDDEN, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < HIDDEN

            x_tile = tl.load(
                x_ptr + tok_ids[:, None] * stride_xt + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )

            offs_kw = offs_k // 8
            shifts = (offs_k % 8) * 4
            offs_g = offs_k // GROUP_SIZE
            mask_nk = mask_n[:, None] & mask_k[None, :]

            gp = tl.load(gp_base + offs_n[:, None] * stride_pn + offs_kw[None, :] * stride_pk, mask=mask_nk, other=0)
            gs = tl.load(gs_base + offs_n[:, None] * stride_sn + offs_g[None, :] * stride_sk, mask=mask_nk, other=0.0).to(tl.float32)
            up = tl.load(up_base + offs_n[:, None] * stride_pn + offs_kw[None, :] * stride_pk, mask=mask_nk, other=0)
            us = tl.load(us_base + offs_n[:, None] * stride_sn + offs_g[None, :] * stride_sk, mask=mask_nk, other=0.0).to(tl.float32)

            wg = (((gp >> shifts[None, :]) & 0xF).to(tl.float32) - 8.0) * gs
            wu = (((up >> shifts[None, :]) & 0xF).to(tl.float32) - 8.0) * us

            if IS_FP32:
                acc_g = tl.dot(x_tile.to(tl.float32), tl.trans(wg), acc_g, input_precision="ieee")
                acc_u = tl.dot(x_tile.to(tl.float32), tl.trans(wu), acc_u, input_precision="ieee")
            else:
                acc_g = tl.dot(x_tile, tl.trans(wg.to(x_tile.dtype)), acc_g)
                acc_u = tl.dot(x_tile, tl.trans(wu.to(x_tile.dtype)), acc_u)

        mid_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            mid_ptr + pair_pos[:, None] * stride_mp + offs_n[None, :] * stride_mn,
            mid_val,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _moe_w4a16_grouped_down_kernel(
        mid_ptr,
        sorted_w_ptr,
        tile_exp_ptr,
        tile_start_ptr,
        tile_len_ptr,
        dp_ptr,
        ds_ptr,
        out_ptr,
        HIDDEN,
        INTER,
        stride_mp,
        stride_mk,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_op,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        """Fused grouped Tensor-Core W4A16 down-projection kernel for MoE prefill."""
        pid_n = tl.program_id(0)
        pid_t = tl.program_id(1)

        exp_idx = tl.load(tile_exp_ptr + pid_t).to(tl.int64)
        t_start = tl.load(tile_start_ptr + pid_t)
        t_len = tl.load(tile_len_ptr + pid_t)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < t_len
        pair_pos = t_start + offs_m
        tok_w = tl.load(sorted_w_ptr + pair_pos, mask=mask_m, other=0.0).to(tl.float32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < HIDDEN

        dp_base = dp_ptr + exp_idx * stride_pe
        ds_base = ds_ptr + exp_idx * stride_se

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_start in range(0, INTER, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < INTER

            m_tile = tl.load(
                mid_ptr + pair_pos[:, None] * stride_mp + offs_k[None, :] * stride_mk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )

            offs_kw = offs_k // 8
            shifts = (offs_k % 8) * 4
            offs_g = offs_k // GROUP_SIZE
            mask_nk = mask_n[:, None] & mask_k[None, :]

            dp = tl.load(dp_base + offs_n[:, None] * stride_pn + offs_kw[None, :] * stride_pk, mask=mask_nk, other=0)
            ds = tl.load(ds_base + offs_n[:, None] * stride_sn + offs_g[None, :] * stride_sk, mask=mask_nk, other=0.0).to(tl.float32)
            wd = (((dp >> shifts[None, :]) & 0xF).to(tl.float32) - 8.0) * ds

            if IS_FP32:
                acc = tl.dot(m_tile.to(tl.float32), tl.trans(wd), acc, input_precision="ieee")
            else:
                acc = tl.dot(m_tile, tl.trans(wd.to(m_tile.dtype)), acc)

        tl.store(
            out_ptr + pair_pos[:, None] * stride_op + offs_n[None, :] * stride_on,
            acc * tok_w[:, None],
            mask=mask_m[:, None] & mask_n[None, :],
        )


def can_use_triton_w4a16(tensor: torch.Tensor, group_size: int) -> bool:
    return bool(HAS_TRITON and tensor.is_cuda and group_size > 0 and group_size % 8 == 0)


def triton_int4_linear(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    out_features: int,
    in_features: int,
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused W4A16 linear projection in registers (Split-K for M=1, tiled for M<=16)."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, in_features).contiguous()
    M = x_2d.shape[0]

    k_pack = weight_packed.shape[1]
    k_groups = weight_scale.shape[1]
    words_per_group = group_size // 8

    if M == 1 and k_pack >= 128:
        split_k = 4
        block_n = 32
        block_kw = 32
        partials = torch.empty((split_k, out_features), dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(out_features, block_n), split_k)
        _w4a16_linear_splitk_kernel[grid](
            x_2d[0],
            weight_packed,
            weight_scale,
            partials,
            out_features,
            in_features,
            k_pack,
            k_groups,
            weight_packed.stride(0),
            weight_packed.stride(1),
            weight_scale.stride(0),
            weight_scale.stride(1),
            partials.stride(0),
            partials.stride(1),
            SPLIT_K=split_k,
            WORDS_PER_GROUP=words_per_group,
            BLOCK_N=block_n,
            BLOCK_KW=block_kw,
            num_warps=4,
        )
        out_f32 = partials.sum(dim=0, keepdim=True)
        if bias is not None:
            out_f32 = out_f32 + bias.float()
        return out_f32.to(dtype=x.dtype).reshape(*orig_shape[:-1], out_features)

    out = torch.empty((M, out_features), dtype=x.dtype, device=x.device)
    block_n = 16
    block_kw = 32
    grid = (triton.cdiv(out_features, block_n), M)
    _w4a16_linear_kernel[grid](
        x_2d,
        weight_packed,
        weight_scale,
        bias if bias is not None else x_2d,
        out,
        M,
        out_features,
        in_features,
        k_pack,
        k_groups,
        x_2d.stride(0),
        x_2d.stride(1),
        weight_packed.stride(0),
        weight_packed.stride(1),
        weight_scale.stride(0),
        weight_scale.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        WORDS_PER_GROUP=words_per_group,
        BLOCK_N=block_n,
        BLOCK_KW=block_kw,
        num_warps=4,
    )
    return out.reshape(*orig_shape[:-1], out_features)


def triton_moe_w4a16_silu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_packed: torch.Tensor,
    gate_scale: torch.Tensor,
    up_packed: torch.Tensor,
    up_scale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    hidden_dim: int,
    intermediate_dim: int,
    group_size: int,
) -> torch.Tensor:
    """Zero-sync fused W4A16 MoE forward pass for small token batches (T <= 16)."""
    x = hidden_states.contiguous()
    T = x.shape[0]
    top_k = top_k_index.shape[1]
    num_pairs = T * top_k
    idx_flat = top_k_index.reshape(num_pairs).contiguous()
    w_flat = top_k_weights.reshape(num_pairs).contiguous()

    words_per_group = group_size // 8
    block_n = 16
    block_kw = 32

    mid = torch.empty((num_pairs, intermediate_dim), dtype=x.dtype, device=x.device)
    grid_gu = (triton.cdiv(intermediate_dim, block_n), num_pairs)
    _moe_w4a16_gate_up_silu_kernel[grid_gu](
        x,
        idx_flat,
        gate_packed,
        gate_scale,
        up_packed,
        up_scale,
        mid,
        top_k,
        intermediate_dim,
        hidden_dim,
        gate_packed.shape[2],
        gate_scale.shape[2],
        x.stride(0),
        x.stride(1),
        gate_packed.stride(0),
        gate_packed.stride(1),
        gate_packed.stride(2),
        gate_scale.stride(0),
        gate_scale.stride(1),
        gate_scale.stride(2),
        mid.stride(0),
        mid.stride(1),
        WORDS_PER_GROUP=words_per_group,
        BLOCK_N=block_n,
        BLOCK_KW=block_kw,
        num_warps=4,
    )

    out_pairs = torch.empty((num_pairs, hidden_dim), dtype=x.dtype, device=x.device)
    grid_d = (triton.cdiv(hidden_dim, block_n), num_pairs)
    _moe_w4a16_down_kernel[grid_d](
        mid,
        idx_flat,
        w_flat,
        down_packed,
        down_scale,
        out_pairs,
        hidden_dim,
        intermediate_dim,
        down_packed.shape[2],
        down_scale.shape[2],
        mid.stride(0),
        mid.stride(1),
        down_packed.stride(0),
        down_packed.stride(1),
        down_packed.stride(2),
        down_scale.stride(0),
        down_scale.stride(1),
        down_scale.stride(2),
        out_pairs.stride(0),
        out_pairs.stride(1),
        WORDS_PER_GROUP=words_per_group,
        BLOCK_N=block_n,
        BLOCK_KW=block_kw,
        num_warps=4,
    )

    return out_pairs.view(T, top_k, hidden_dim).sum(dim=1)


def triton_moe_w4a16_prefill_silu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_packed: torch.Tensor,
    gate_scale: torch.Tensor,
    up_packed: torch.Tensor,
    up_scale: torch.Tensor,
    down_packed: torch.Tensor,
    down_scale: torch.Tensor,
    hidden_dim: int,
    intermediate_dim: int,
    group_size: int,
    num_experts: int,
) -> torch.Tensor:
    """Grouped Tensor-Core W4A16 MoE prefill kernel: zero BF16 weight materialization in DRAM."""
    x = hidden_states.contiguous()
    T = x.shape[0]
    top_k = top_k_index.shape[1]
    num_pairs = T * top_k
    dev = x.device

    flat_experts = top_k_index.reshape(num_pairs)
    flat_weights = top_k_weights.reshape(num_pairs).float()
    flat_tokens = torch.arange(T, device=dev, dtype=torch.int32).repeat_interleave(top_k)

    order = torch.argsort(flat_experts, stable=False)
    sorted_experts = flat_experts[order]
    sorted_tokens = flat_tokens[order].contiguous()
    sorted_weights = flat_weights[order].contiguous()

    counts = torch.bincount(sorted_experts, minlength=num_experts)
    offsets = torch.cumsum(counts, dim=0) - counts

    is_fp32 = x.dtype == torch.float32
    block_m = 32 if (not is_fp32 and T >= 256) else 16
    block_n = 32 if is_fp32 else 64
    block_k = 32
    tiles_per_e = (counts + block_m - 1) // block_m
    total_tiles = int(tiles_per_e.sum().item())
    if total_tiles == 0:
        return torch.zeros_like(x)

    expert_ids = torch.arange(num_experts, device=dev, dtype=torch.int32)
    tile_exp = torch.repeat_interleave(expert_ids, tiles_per_e)
    tile_cum = torch.cumsum(tiles_per_e, dim=0) - tiles_per_e
    tile_local = torch.arange(total_tiles, device=dev, dtype=torch.int32) - torch.repeat_interleave(
        tile_cum.to(torch.int32), tiles_per_e
    )
    exp_starts = offsets.to(torch.int32)[tile_exp]
    exp_counts = counts.to(torch.int32)[tile_exp]
    tile_start = (exp_starts + tile_local * block_m).contiguous()
    tile_len = torch.clamp(exp_counts - tile_local * block_m, max=block_m).contiguous()
    tile_exp = tile_exp.contiguous()

    mid = torch.empty((num_pairs, intermediate_dim), dtype=x.dtype, device=dev)
    grid_gu = (triton.cdiv(intermediate_dim, block_n), total_tiles)
    _moe_w4a16_grouped_gate_up_silu_kernel[grid_gu](
        x,
        sorted_tokens,
        tile_exp,
        tile_start,
        tile_len,
        gate_packed,
        gate_scale,
        up_packed,
        up_scale,
        mid,
        intermediate_dim,
        hidden_dim,
        x.stride(0),
        x.stride(1),
        gate_packed.stride(0),
        gate_packed.stride(1),
        gate_packed.stride(2),
        gate_scale.stride(0),
        gate_scale.stride(1),
        gate_scale.stride(2),
        mid.stride(0),
        mid.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=2,
    )

    out_sorted = torch.empty((num_pairs, hidden_dim), dtype=x.dtype, device=dev)
    grid_d = (triton.cdiv(hidden_dim, block_n), total_tiles)
    _moe_w4a16_grouped_down_kernel[grid_d](
        mid,
        sorted_weights,
        tile_exp,
        tile_start,
        tile_len,
        down_packed,
        down_scale,
        out_sorted,
        hidden_dim,
        intermediate_dim,
        mid.stride(0),
        mid.stride(1),
        down_packed.stride(0),
        down_packed.stride(1),
        down_packed.stride(2),
        down_scale.stride(0),
        down_scale.stride(1),
        down_scale.stride(2),
        out_sorted.stride(0),
        out_sorted.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=2,
    )

    out = torch.zeros_like(x)
    out.index_add_(0, sorted_tokens.to(torch.long), out_sorted)
    return out
