"""Pure-MLX differentiable chunkwise Gated DeltaNet (WY representation, Yang et al. 2024).

Drop-in replacement for the sequential Python loop in ``mlx_lm/layers/recurrent.py``
(``gated_delta_ops``) during training and prefill.

Supports:
- Scalar gating ``g`` of shape ``[B, T, Hv]``
- Vectorized gating ``g`` of shape ``[B, T, Hv, Dk]``
- GQA-style key/value head repeat (``Hv >= Hk``, ``Hv % Hk == 0``)
- ``allow_neg_eigval`` (``beta`` in ``[0, 2]``)
- Optional ``mask`` of shape ``[B, T]`` (bool)
- Optional initial ``state`` of shape ``[B, Hv, Dv, Dk]``
- Non-multiple sequence lengths ``T`` (padded cleanly with ``g=1, beta=0``)
- Full MLX autograd (``mx.value_and_grad``) w.r.t. ``q, k, v, g, beta, state``
"""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import mlx.core as mx


def _invert_unit_lower_tri(M: mx.array) -> mx.array:
    """Invert ``I + M`` where ``M`` is strictly lower triangular of shape ``[..., C, C]``.

    Uses exact recursive block triangular inversion in ``log2(C)`` batched matmul stages
    (requires ``C`` to be a power of 2). Every intermediate block is an exact sub-inverse
    of ``I + M``, avoiding the power-series blowup of Neumann products when ``beta > 1``
    (``allow_neg_eigval=True``). Fully differentiable on Metal GPU via standard ``mx.matmul``.
    """
    orig_shape = M.shape
    C = orig_shape[-1]
    if C == 1:
        return mx.ones_like(M)
    if (C & (C - 1)) != 0:
        raise ValueError(f"chunk_size must be a power of 2, got {C}")

    P = 1
    for d in orig_shape[:-2]:
        P *= d
    Mf = M.reshape(P, C, C)

    # Level 1: 2x2 diagonal blocks: [[1, 0], [m, 1]]^-1 = [[1, 0], [-m, 1]]
    n2 = C // 2
    m21 = mx.diagonal(Mf.reshape(P, n2, 2, n2, 2)[:, :, 1, :, 0], axis1=1, axis2=2)  # [P, n2]
    z = mx.zeros_like(m21)
    o = mx.ones_like(m21)
    inv_blocks = mx.stack(
        [mx.stack([o, z], axis=-1), mx.stack([-m21, o], axis=-1)],
        axis=-2,
    )  # [P, n2, 2, 2]

    b = 2
    while b < C:
        nb = C // (2 * b)
        inv_11 = inv_blocks[:, 0::2, :, :]  # [P, nb, b, b]
        inv_22 = inv_blocks[:, 1::2, :, :]  # [P, nb, b, b]

        # Extract the nb off-diagonal (2, 1) blocks L_21 of size b x b from Mf:
        # M_blocks[:, :, 1, :, :, 0, :] has shape [P, nb, b, nb, b].
        # mx.diagonal over (axis1=1, axis2=3) yields [P, b, b, nb].
        M_sub = Mf.reshape(P, nb, 2, b, nb, 2, b)[:, :, 1, :, :, 0, :]
        L_21 = mx.diagonal(M_sub, axis1=1, axis2=3).transpose(0, 3, 1, 2)  # [P, nb, b, b]

        # Off-diagonal block of inverse: -inv_22 @ L_21 @ inv_11
        inv_21 = -(inv_22 @ (L_21 @ inv_11))  # [P, nb, b, b]
        zeros_12 = mx.zeros_like(inv_21)

        top = mx.concatenate([inv_11, zeros_12], axis=-1)  # [P, nb, b, 2b]
        bot = mx.concatenate([inv_21, inv_22], axis=-1)  # [P, nb, b, 2b]
        inv_blocks = mx.concatenate([top, bot], axis=-2)  # [P, nb, 2b, 2b]
        b *= 2

    return inv_blocks[:, 0, :, :].reshape(orig_shape)


@mx.compile
def _gated_delta_step_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Reference single recurrent step matching ``mlx_lm/layers/recurrent.py``."""
    old_state = state
    if g.ndim == 2:
        decay = g[..., None, None]
    elif g.ndim == 3:
        decay = g[..., None, :]
    else:
        raise ValueError(f"Unsupported gating shape {g.shape}")
    state = state * decay
    kv_mem = (state * k[..., None, :]).sum(axis=-1)
    delta = (v - kv_mem) * beta[..., None]
    state = state + k[..., None, :] * delta[..., None]
    y = (state * q[..., None, :]).sum(axis=-1)
    if mask is not None:
        mask = mx.expand_dims(mask, axis=(1, 2, 3))
        state = mx.where(mask, state, old_state)
    return y.astype(q.dtype), state


def gated_delta_ops_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Exact copy of ``gated_delta_ops`` from ``mlx_lm/layers/recurrent.py``."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    if (repeat_factor := Hv // Hk) > 1:
        q = mx.repeat(q, repeat_factor, -2)
        k = mx.repeat(k, repeat_factor, -2)

    ys = []
    for t in range(T):
        y, state = _gated_delta_step_ref(
            q[:, t],
            k[:, t],
            v[:, t],
            g[:, t],
            beta[:, t],
            state,
            None if mask is None else mask[:, t],
        )
        ys.append(y)
    y = mx.stack(ys, axis=1)
    return y, state


def gated_delta_chunked(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
    chunk_size: int = 64,
) -> Tuple[mx.array, mx.array]:
    """Differentiable chunkwise Gated DeltaNet using exact WY representation.

    Matches ``gated_delta_ops`` for both scalar (``g: [B, T, Hv]``) and vectorized
    (``g: [B, T, Hv, Dk]``) gating, arbitrary ``beta`` (including ``[0, 2]`` when
    ``allow_neg_eigval=True``), optional ``mask`` (``[B, T]``), and optional ``state``
    (``[B, Hv, Dv, Dk]``).

    Shapes:
      - q, k: [B, T, Hk, Dk]
      - v: [B, T, Hv, Dv]
      - g: [B, T, Hv] (scalar) or [B, T, Hv, Dk] (vectorized), values in (0, 1]
      - beta: [B, T, Hv]
      - state: [B, Hv, Dv, Dk]
      - mask: [B, T] (bool), True = valid token, False = skip state update
    Returns:
      - y: [B, T, Hv, Dv] (dtype == q.dtype)
      - state: [B, Hv, Dv, Dk] (float32)
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    out_dtype = q.dtype

    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    if T == 0:
        return mx.zeros((B, 0, Hv, Dv), dtype=out_dtype), state

    if (repeat_factor := Hv // Hk) > 1:
        q = mx.repeat(q, repeat_factor, -2)
        k = mx.repeat(k, repeat_factor, -2)

    # Single-step fast path (decode): avoid padding overhead
    if T == 1:
        y, state = _gated_delta_step_ref(
            q[:, 0],
            k[:, 0],
            v[:, 0],
            g[:, 0],
            beta[:, 0],
            state,
            None if mask is None else mask[:, 0],
        )
        return y[:, None], state

    if g.ndim == 3:
        vectorized = False
    elif g.ndim == 4:
        vectorized = True
    else:
        raise ValueError(f"Unsupported gating shape {g.shape}")

    # Compute in float32 for numerical parity with _gated_delta_step_ops
    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    beta_f = beta.astype(mx.float32)

    # Apply mask: masked steps keep state unchanged (g=1, beta=0).
    if mask is not None:
        m = mask.astype(mx.bool_)
        beta_f = mx.where(m[:, :, None], beta_f, 0.0)
        if vectorized:
            g_f = mx.where(m[:, :, None, None], g_f, 1.0)
        else:
            g_f = mx.where(m[:, :, None], g_f, 1.0)

    C = chunk_size
    pad = (C - (T % C)) % C
    if pad > 0:
        q_f = mx.pad(q_f, [(0, 0), (0, pad), (0, 0), (0, 0)], constant_values=0.0)
        k_f = mx.pad(k_f, [(0, 0), (0, pad), (0, 0), (0, 0)], constant_values=0.0)
        v_f = mx.pad(v_f, [(0, 0), (0, pad), (0, 0), (0, 0)], constant_values=0.0)
        beta_f = mx.pad(beta_f, [(0, 0), (0, pad), (0, 0)], constant_values=0.0)
        if vectorized:
            g_f = mx.pad(g_f, [(0, 0), (0, pad), (0, 0), (0, 0)], constant_values=1.0)
        else:
            g_f = mx.pad(g_f, [(0, 0), (0, pad), (0, 0)], constant_values=1.0)

    T_pad = T + pad
    N = T_pad // C

    # Transpose to [B, Hv, N, C, ...]
    Q = q_f.transpose(0, 2, 1, 3).reshape(B, Hv, N, C, Dk)
    K = k_f.transpose(0, 2, 1, 3).reshape(B, Hv, N, C, Dk)
    V = v_f.transpose(0, 2, 1, 3).reshape(B, Hv, N, C, Dv)
    beta_c = beta_f.transpose(0, 2, 1).reshape(B, Hv, N, C)

    # Log cumulative decay within each chunk: L_t = sum_{r=0}^t log(g_r) <= 0
    log_g = mx.log(mx.maximum(g_f, 1e-30))
    if vectorized:
        L = mx.cumsum(
            log_g.transpose(0, 2, 1, 3).reshape(B, Hv, N, C, Dk), axis=-2
        )  # [B, Hv, N, C, Dk]
    else:
        L = mx.cumsum(
            log_g.transpose(0, 2, 1).reshape(B, Hv, N, C), axis=-1
        )  # [B, Hv, N, C]

    idx = mx.arange(C)
    strict_lower = idx[:, None] > idx[None, :]  # [C, C], j < t
    lower = idx[:, None] >= idx[None, :]  # [C, C], j <= t

    if not vectorized:
        # Scalar gating: L has shape [B, Hv, N, C]
        # L_diff[t, j] = L_t - L_j <= 0 for j <= t
        L_diff = L[..., :, None] - L[..., None, :]  # [B, Hv, N, C, C]
        decay_strict = mx.where(
            strict_lower,
            mx.exp(mx.where(strict_lower, L_diff, 0.0)),
            0.0,
        )
        decay_lower = mx.where(
            lower,
            mx.exp(mx.where(lower, L_diff, 0.0)),
            0.0,
        )
        KK = K @ K.swapaxes(-1, -2)  # [B, Hv, N, C, C]
        QK = Q @ K.swapaxes(-1, -2)  # [B, Hv, N, C, C]
        M = (beta_c[..., :, None] * KK) * decay_strict
        P = QK * decay_lower

        G = mx.exp(L)[..., None]  # [B, Hv, N, C, 1]
        # End-of-chunk decay for each position j -> C-1: exp(L_{C-1} - L_j) <= 1
        G_end_all = mx.exp(L[..., -1:] - L)[..., None]  # [B, Hv, N, C, 1]
        G_chunk = mx.exp(L[..., -1])[..., None, None]  # [B, Hv, N, 1, 1]
    else:
        # Vectorized gating: L has shape [B, Hv, N, C, Dk]
        # Shift by chunk midpoint (stop_gradient) to keep exp(L - L_mid) and exp(-(L - L_mid))
        # well inside float32 range.
        L_mid = mx.stop_gradient(0.5 * L[..., -1:, :])  # [B, Hv, N, 1, Dk]
        L_shifted = L - L_mid
        exp_pos = mx.exp(L_shifted)
        exp_neg = mx.exp(-L_shifted)
        K_hi = K * exp_pos
        K_lo = K * exp_neg
        Q_hi = Q * exp_pos

        M = mx.where(
            strict_lower,
            beta_c[..., :, None] * (K_hi @ K_lo.swapaxes(-1, -2)),
            0.0,
        )
        P = mx.where(lower, Q_hi @ K_lo.swapaxes(-1, -2), 0.0)

        G = mx.exp(L)  # [B, Hv, N, C, Dk]
        G_end_all = mx.exp(L[..., -1:, :] - L)  # [B, Hv, N, C, Dk]
        G_chunk = mx.exp(L[..., -1, :])[..., None]  # [B, Hv, N, Dk, 1]

    # Exact unit lower triangular inverse: A = (I + M)^-1  [B, Hv, N, C, C]
    A = _invert_unit_lower_tri(M)

    # WY factors (computed in parallel across all N chunks):
    # U = A @ (beta * V)          [B, Hv, N, C, Dv]
    # W = A @ (beta * (G * K))    [B, Hv, N, C, Dk]
    U = A @ (beta_c[..., None] * V)
    W = A @ (beta_c[..., None] * (G * K))

    # Precompute K_end^T = (G_{j -> C-1} * K)^T: [B, Hv, N, Dk, C]
    K_end_T = (G_end_all * K).swapaxes(-1, -2)

    # Inter-chunk recurrence (only N = ceil(T / C) steps instead of T!)
    # State convention: H = state^T has shape [B, Hv, Dk, Dv]
    H = state.astype(mx.float32).swapaxes(-1, -2)
    H_list = []
    delta_list = []
    for c in range(N):
        H_list.append(H)
        delta_c = U[:, :, c] - (W[:, :, c] @ H)  # [B, Hv, C, Dv]
        delta_list.append(delta_c)
        H = G_chunk[:, :, c] * H + (K_end_T[:, :, c] @ delta_c)

    H_all = mx.stack(H_list, axis=2)  # [B, Hv, N, Dk, Dv]
    delta_all = mx.stack(delta_list, axis=2)  # [B, Hv, N, C, Dv]

    # Intra-chunk + inter-chunk outputs in parallel across all N chunks:
    # Y = (G * Q) @ H_all + P @ delta_all   [B, Hv, N, C, Dv]
    Y = ((G * Q) @ H_all) + (P @ delta_all)
    Y = Y.reshape(B, Hv, T_pad, Dv).transpose(0, 2, 1, 3)[:, :T]

    if mask is not None:
        Y = mx.where(mask.astype(mx.bool_)[:, :, None, None], Y, 0.0)

    state_out = H.swapaxes(-1, -2)  # [B, Hv, Dv, Dk]
    return Y.astype(out_dtype), state_out


def _run_correctness_case(
    name: str,
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    Dk: int,
    Dv: int,
    *,
    vectorized: bool = False,
    allow_neg_eigval: bool = False,
    use_init_state: bool = False,
    use_mask: bool = False,
    chunk_size: int = 64,
    seed: int = 0,
) -> dict:
    mx.random.seed(seed)
    q = mx.random.normal((B, T, Hk, Dk))
    k = mx.random.normal((B, T, Hk, Dk))
    # L2-normalize q and k as in gated_delta_update's contract
    q = (Dk**-0.5) * q / mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k / mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    v = mx.random.normal((B, T, Hv, Dv))

    if vectorized:
        g_raw = mx.random.normal((B, T, Hv, Dk)) * 0.5 - 2.0
    else:
        g_raw = mx.random.normal((B, T, Hv)) * 0.5 - 2.0
    g = mx.exp(-mx.logaddexp(0.0, g_raw))  # in (0, 1)

    b_raw = mx.random.normal((B, T, Hv))
    beta = mx.sigmoid(b_raw) * (2.0 if allow_neg_eigval else 1.0)

    state = mx.random.normal((B, Hv, Dv, Dk)) * 0.1 if use_init_state else None
    mask = None
    if use_mask:
        # Mix of valid and masked tokens (including trailing padding and interior masks)
        mask = mx.random.uniform(shape=(B, T)) > 0.2
        # Zero q/k/v at masked positions as qwen4_exp does so y at masked positions is 0 in both
        q = mx.where(mask[:, :, None, None], q, 0.0)
        k = mx.where(mask[:, :, None, None], k, 0.0)
        v = mx.where(mask[:, :, None, None], v, 0.0)

    # Forward comparison
    y_ref, s_ref = gated_delta_ops_ref(q, k, v, g, beta, state=state, mask=mask)
    y_chk, s_chk = gated_delta_chunked(
        q, k, v, g, beta, state=state, mask=mask, chunk_size=chunk_size
    )
    mx.eval(y_ref, s_ref, y_chk, s_chk)

    y_diff = float(mx.max(mx.abs(y_ref - y_chk)).item())
    s_diff = float(mx.max(mx.abs(s_ref - s_chk)).item())

    # Backward gradient comparison w.r.t. (q, k, v, g, beta)
    w_y = mx.random.normal(y_ref.shape)
    if mask is not None:
        w_y = mx.where(mask[:, :, None, None], w_y, 0.0)
    w_s = mx.random.normal(s_ref.shape)

    def loss_ref(q_, k_, v_, g_, beta_):
        y_, s_ = gated_delta_ops_ref(q_, k_, v_, g_, beta_, state=state, mask=mask)
        return mx.sum(y_ * w_y) + mx.sum(s_ * w_s)

    def loss_chk(q_, k_, v_, g_, beta_):
        y_, s_ = gated_delta_chunked(
            q_, k_, v_, g_, beta_, state=state, mask=mask, chunk_size=chunk_size
        )
        return mx.sum(y_ * w_y) + mx.sum(s_ * w_s)

    l_ref, grads_ref = mx.value_and_grad(loss_ref, argnums=(0, 1, 2, 3, 4))(
        q, k, v, g, beta
    )
    l_chk, grads_chk = mx.value_and_grad(loss_chk, argnums=(0, 1, 2, 3, 4))(
        q, k, v, g, beta
    )
    mx.eval(l_ref, l_chk, *grads_ref, *grads_chk)

    grad_names = ("dq", "dk", "dv", "dg", "dbeta")
    grad_diffs = {
        gn: float(mx.max(mx.abs(gr - gc)).item())
        for gn, gr, gc in zip(grad_names, grads_ref, grads_chk)
    }
    max_grad_diff = max(grad_diffs.values())

    assert y_diff < 1e-3, f"[{name}] forward y max_abs_diff={y_diff:.3e} >= 1e-3"
    assert s_diff < 1e-3, f"[{name}] forward state max_abs_diff={s_diff:.3e} >= 1e-3"
    assert max_grad_diff < 1e-3, (
        f"[{name}] backward max_abs_diff={max_grad_diff:.3e} >= 1e-3 ({grad_diffs})"
    )

    print(
        f"PASS {name:34s} | y={y_diff:.2e} s={s_diff:.2e} | "
        + " ".join(f"{gn}={grad_diffs[gn]:.2e}" for gn in grad_names)
    )
    return {
        "name": name,
        "y_diff": y_diff,
        "s_diff": s_diff,
        "grad_diffs": grad_diffs,
    }


def _benchmark_seq(
    T: int,
    *,
    B: int = 1,
    Hk: int = 16,
    Hv: int = 32,
    Dk: int = 128,
    Dv: int = 128,
    chunk_size: int = 64,
    iters: int = 5,
    dtype=mx.bfloat16,
) -> dict:
    mx.random.seed(42)
    q = mx.random.normal((B, T, Hk, Dk)).astype(dtype)
    k = mx.random.normal((B, T, Hk, Dk)).astype(dtype)
    q = (Dk**-0.5) * q / mx.sqrt(mx.sum(q.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6).astype(dtype)
    k = k / mx.sqrt(mx.sum(k.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6).astype(dtype)
    v = mx.random.normal((B, T, Hv, Dv)).astype(dtype)
    g = mx.exp(-mx.logaddexp(0.0, mx.random.normal((B, T, Hv)) * 0.5 - 2.0))
    beta = mx.sigmoid(mx.random.normal((B, T, Hv))).astype(dtype)
    mx.eval(q, k, v, g, beta)

    def fwd_bwd_chunked(q_, k_, v_, g_, beta_):
        y_, _ = gated_delta_chunked(q_, k_, v_, g_, beta_, chunk_size=chunk_size)
        return mx.sum(y_.astype(mx.float32))

    def fwd_bwd_ref(q_, k_, v_, g_, beta_):
        y_, _ = gated_delta_ops_ref(q_, k_, v_, g_, beta_)
        return mx.sum(y_.astype(mx.float32))

    vg_chk = mx.value_and_grad(fwd_bwd_chunked, argnums=(0, 1, 2, 3, 4))
    vg_ref = mx.value_and_grad(fwd_bwd_ref, argnums=(0, 1, 2, 3, 4))

    # Warmup chunked
    for _ in range(2):
        y_, s_ = gated_delta_chunked(q, k, v, g, beta, chunk_size=chunk_size)
        mx.eval(y_, s_)
        l_, gs_ = vg_chk(q, k, v, g, beta)
        mx.eval(l_, *gs_)

    chk_fwd_times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y_, s_ = gated_delta_chunked(q, k, v, g, beta, chunk_size=chunk_size)
        mx.eval(y_, s_)
        chk_fwd_times.append((time.perf_counter() - t0) * 1e3)

    chk_fb_times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        l_, gs_ = vg_chk(q, k, v, g, beta)
        mx.eval(l_, *gs_)
        chk_fb_times.append((time.perf_counter() - t0) * 1e3)

    # Reference timing (1 warmup + repeated warm runs; catch Metal buffer OOM gracefully)
    ref_fwd_ms = None
    ref_fb_ms = None
    ref_err = None
    try:
        t_w = time.perf_counter()
        y_, s_ = gated_delta_ops_ref(q, k, v, g, beta)
        mx.eval(y_, s_)
        w_ms = (time.perf_counter() - t_w) * 1e3
        n_ref_fwd = 2 if w_ms > 1000 else min(iters, 3)
        ref_fwd_times = []
        for _ in range(n_ref_fwd):
            t0 = time.perf_counter()
            y_, s_ = gated_delta_ops_ref(q, k, v, g, beta)
            mx.eval(y_, s_)
            ref_fwd_times.append((time.perf_counter() - t0) * 1e3)
        ref_fwd_ms = min(ref_fwd_times)

        t_w = time.perf_counter()
        l_, gs_ = vg_ref(q, k, v, g, beta)
        mx.eval(l_, *gs_)
        w_ms = (time.perf_counter() - t_w) * 1e3
        n_ref_fb = 2 if w_ms > 2000 else min(iters, 3)
        ref_fb_times = []
        for _ in range(n_ref_fb):
            t0 = time.perf_counter()
            l_, gs_ = vg_ref(q, k, v, g, beta)
            mx.eval(l_, *gs_)
            ref_fb_times.append((time.perf_counter() - t0) * 1e3)
        ref_fb_ms = min(ref_fb_times)
    except Exception as exc:
        ref_err = f"{type(exc).__name__}: {exc}"

    chk_fwd_ms = min(chk_fwd_times)
    chk_fb_ms = min(chk_fb_times)
    fwd_speedup = (ref_fwd_ms / chk_fwd_ms) if ref_fwd_ms is not None else math.nan
    fb_speedup = (ref_fb_ms / chk_fb_ms) if ref_fb_ms is not None else math.nan

    print(
        f"BENCH T={T:4d} (B={B} Hk={Hk} Hv={Hv} D={Dk} {dtype}) | "
        f"fwd: chunked={chk_fwd_ms:7.2f}ms ref={str(round(ref_fwd_ms, 2)) if ref_fwd_ms else 'ERR':>9s}ms "
        f"({fwd_speedup:5.1f}x) | "
        f"fwd+bwd: chunked={chk_fb_ms:7.2f}ms ref={str(round(ref_fb_ms, 2)) if ref_fb_ms else 'ERR':>9s}ms "
        f"({fb_speedup:5.1f}x)"
        + (f" [ref_err={ref_err}]" if ref_err else ""),
        flush=True,
    )
    return {
        "T": T,
        "chk_fwd_ms": chk_fwd_ms,
        "ref_fwd_ms": ref_fwd_ms,
        "fwd_speedup": fwd_speedup,
        "chk_fb_ms": chk_fb_ms,
        "ref_fb_ms": ref_fb_ms,
        "fb_speedup": fb_speedup,
        "ref_err": ref_err,
    }


def run_self_test() -> None:
    print(f"MLX {mx.__version__} on {mx.default_device()}")
    print("=== Correctness (forward + value_and_grad, fp32, threshold < 1e-3) ===")
    _run_correctness_case("scalar_T128", B=2, T=128, Hk=2, Hv=4, Dk=32, Dv=32, seed=1)
    _run_correctness_case("scalar_T200_nonmult", B=2, T=200, Hk=2, Hv=4, Dk=32, Dv=32, seed=2)
    _run_correctness_case(
        "scalar_T200_negeig_state_mask",
        B=2,
        T=200,
        Hk=2,
        Hv=4,
        Dk=32,
        Dv=32,
        allow_neg_eigval=True,
        use_init_state=True,
        use_mask=True,
        seed=3,
    )
    _run_correctness_case(
        "vec_T128", B=2, T=128, Hk=2, Hv=4, Dk=32, Dv=32, vectorized=True, seed=4
    )
    _run_correctness_case(
        "vec_T200_nonmult_negeig_state_mask",
        B=2,
        T=200,
        Hk=2,
        Hv=4,
        Dk=32,
        Dv=32,
        vectorized=True,
        allow_neg_eigval=True,
        use_init_state=True,
        use_mask=True,
        seed=5,
    )
    _run_correctness_case(
        "scalar_T1_edge", B=2, T=1, Hk=2, Hv=4, Dk=32, Dv=32, use_init_state=True, seed=6
    )

    print("\n=== Microbenchmark (Qwen4-35B-A3B head dims: Hk=16 Hv=32 Dk=Dv=128, bf16) ===")
    _benchmark_seq(2048)
    _benchmark_seq(4096)


if __name__ == "__main__":
    run_self_test()
