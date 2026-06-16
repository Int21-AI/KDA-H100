# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import os

import torch

from flashkda_C import fwd_select as _fwd_select_raw
from flashkda_C import get_workspace_size as _get_workspace_size_raw

try:
    from flashkda_C import fwd_select_varlen_split as _fwd_select_varlen_split_raw
except Exception:
    _fwd_select_varlen_split_raw = None

try:
    from flashkda_C import fwd_select_hybrid as _fwd_select_hybrid_raw
except Exception:
    _fwd_select_hybrid_raw = None


_last_backend = None
_BACKENDS = {"tma", "fixed_tma", "hybrid_tma", "varlen_split_tma", "notma"}


def get_workspace_size(T_total, H, N=1):
    return int(_get_workspace_size_raw(int(T_total), int(H), int(N)))


def _varlen_lengths(cu_seqlens, n_seq, total_t):
    cu_host = cu_seqlens.detach().cpu()
    return tuple(
        int(cu_host[i + 1].item() - cu_host[i].item()) for i in range(n_seq)
    )


def _fixed_view_eligible(lengths):
    if not lengths:
        return False
    first = int(lengths[0])
    return first > 0 and first % 16 == 0 and all(int(x) == first for x in lengths)


def _fixed_view_backend_eligible(lengths, h, initial_state, final_state):
    return _fixed_view_eligible(lengths) and not (
        h >= 64 and _uses_fp32_state(initial_state, final_state)
    )


def _uses_fp32_state(initial_state, final_state):
    return (
        (initial_state is not None and initial_state.dtype == torch.float32)
        or (final_state is not None and final_state.dtype == torch.float32)
    )


def _selected_backend(cu_seqlens, n_seq, total_t, h, initial_state, final_state):
    forced = os.environ.get("FLASHKDA_BACKEND", "auto").strip().lower()
    if forced and forced != "auto":
        if forced not in _BACKENDS:
            raise RuntimeError(f"unknown FLASHKDA_BACKEND: {forced}")
        if forced == "fixed_tma":
            if cu_seqlens is None:
                raise RuntimeError("fixed_tma backend requires cu_seqlens")
            lengths = _varlen_lengths(cu_seqlens, n_seq, total_t)
            if not _fixed_view_backend_eligible(
                lengths, h, initial_state, final_state
            ):
                raise RuntimeError("fixed_tma backend is not valid for these inputs")
        return forced
    return "tma"


def _view_fixed_varlen(q, k, v, g, beta, out, cu_seqlens, n_seq, total_t):
    lengths = _varlen_lengths(cu_seqlens, n_seq, total_t)
    if not _fixed_view_eligible(lengths):
        raise RuntimeError("fixed_tma backend requires equal 16-token-aligned lengths")
    seq_t = int(lengths[0])
    h = int(q.shape[2])
    d = int(q.shape[3])
    return (
        q.view(n_seq, seq_t, h, d),
        k.view(n_seq, seq_t, h, d),
        v.view(n_seq, seq_t, h, d),
        g.view(n_seq, seq_t, h, d),
        beta.view(n_seq, seq_t, h),
        out.view(n_seq, seq_t, h, d),
    )


def _call_backend(
    backend,
    q,
    k,
    v,
    g,
    beta,
    scale,
    out,
    workspace,
    A_log,
    dt_bias,
    lower_bound,
    initial_state,
    final_state,
    cu_seqlens,
    n_seq,
    total_t,
):
    if backend == "fixed_tma":
        q, k, v, g, beta, out = _view_fixed_varlen(
            q, k, v, g, beta, out, cu_seqlens, n_seq, total_t
        )
        cu_seqlens = None
        use_tma = True
    elif backend == "notma":
        use_tma = False
    else:
        use_tma = True

    if backend == "varlen_split_tma":
        _fwd_select_varlen_split_raw(
            q, k, v, g, beta, float(scale), out, workspace,
            A_log, dt_bias, float(lower_bound),
            initial_state, final_state, cu_seqlens, True,
        )
        return

    if backend == "hybrid_tma":
        if _fwd_select_hybrid_raw is None:
            raise RuntimeError("hybrid_tma backend is not available")
        _fwd_select_hybrid_raw(
            q, k, v, g, beta, float(scale), out, workspace,
            A_log, dt_bias, float(lower_bound),
            initial_state, final_state, cu_seqlens, True, False,
        )
        return

    _fwd_select_raw(
        q, k, v, g, beta, float(scale), out, workspace,
        A_log, dt_bias, float(lower_bound),
        initial_state, final_state, cu_seqlens, use_tma,
    )


def fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    out,
    A_log,
    dt_bias,
    lower_bound,
    initial_state=None,
    final_state=None,
    cu_seqlens=None,
):
    """FlashKDA-compatible forward entry point.

    The tensor contract matches ``FlashKDA.flash_kda.fwd``: BF16
    ``[B, T, H, 128]`` inputs, BF16 output, FP32 ``A_log``/``dt_bias``, and
    optional BF16/FP32 ``[N, H, 128, 128]`` state tensors.
    """
    global _last_backend

    B, T, H, _ = q.shape
    total_t = int(B * T)
    n_seq = int(cu_seqlens.numel() - 1) if cu_seqlens is not None else int(B)
    backend = _selected_backend(
        cu_seqlens, n_seq, total_t, int(H), initial_state, final_state
    )
    workspace = torch.empty(
        get_workspace_size(total_t, int(H), n_seq),
        dtype=torch.uint8,
        device=q.device,
    )

    _call_backend(
        backend,
        q,
        k,
        v,
        g,
        beta,
        float(scale),
        out,
        workspace,
        A_log,
        dt_bias,
        float(lower_bound),
        initial_state,
        final_state,
        cu_seqlens,
        n_seq,
        total_t,
    )
    _last_backend = backend


__all__ = ["fwd", "get_workspace_size"]
