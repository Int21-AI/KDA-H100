# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import math

import pytest
import torch
import torch.nn.functional as F

import flash_kda
from torch_ref import torch_ref


D = 128
LOWER_BOUND = -5.0


def _cuda_available():
    return torch.cuda.is_available()


def _make_inputs(B, T, H, seed=123):
    torch.manual_seed(seed)
    q = F.normalize(
        torch.randn((B, T, H, D), dtype=torch.float32, device="cuda"),
        p=2,
        dim=-1,
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn((B, T, H, D), dtype=torch.float32, device="cuda"),
        p=2,
        dim=-1,
    ).to(torch.bfloat16)
    v = torch.randn((B, T, H, D), dtype=torch.bfloat16, device="cuda")
    g = torch.randn((B, T, H, D), dtype=torch.bfloat16, device="cuda")
    beta = torch.randn((B, T, H), dtype=torch.bfloat16, device="cuda")
    A_log = torch.rand(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.rand(H, D, dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(D)
    return q, k, v, g, beta, A_log, dt_bias, scale


def _assert_close(actual, expected):
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=0.035,
        atol=0.055,
    )


def _run_flash_and_ref(
    q,
    k,
    v,
    g,
    beta,
    scale,
    A_log,
    dt_bias,
    initial,
    final,
    cu_seqlens=None,
):
    initial_ref = None if initial is None else initial.clone()
    final_ref = None if final is None else torch.zeros_like(final)
    if final is not None:
        final.zero_()
    out = torch.zeros_like(q)
    flash_kda.fwd(
        q, k, v, g, beta, scale, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial, final_state=final, cu_seqlens=cu_seqlens,
    )
    torch.cuda.synchronize()

    expected = torch.zeros_like(q)
    torch_ref(
        q, k, v, g, beta, scale, expected,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial_ref, final_state=final_ref, cu_seqlens=cu_seqlens,
    )
    _assert_close(out, expected)
    if final is not None:
        _assert_close(final, final_ref)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is required")
@pytest.mark.parametrize("has_state", [False, True])
def test_fixed_small(has_state):
    q, k, v, g, beta, A_log, dt_bias, scale = _make_inputs(1, 32, 2)
    initial = None
    final = None
    initial_ref = None
    final_ref = None
    if has_state:
        initial = torch.randn((1, 2, D, D), dtype=torch.bfloat16, device="cuda")
        initial_ref = initial.clone()
        final = torch.zeros_like(initial)
        final_ref = torch.zeros_like(initial)

    out = torch.zeros_like(q)
    flash_kda.fwd(
        q, k, v, g, beta, scale, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial, final_state=final,
    )
    torch.cuda.synchronize()

    expected = torch.zeros_like(q)
    torch_ref(
        q, k, v, g, beta, scale, expected,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial_ref, final_state=final_ref,
    )
    _assert_close(out, expected)
    if final is not None:
        _assert_close(final, final_ref)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is required")
def test_forced_varlen_equal_uses_fixed_view_backend(monkeypatch):
    monkeypatch.setenv("FLASHKDA_BACKEND", "fixed_tma")
    q, k, v, g, beta, A_log, dt_bias, scale = _make_inputs(1, 64, 4)
    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.long, device="cuda")
    initial = torch.randn((2, 4, D, D), dtype=torch.float32, device="cuda")
    initial_ref = initial.clone()
    final = torch.zeros_like(initial)
    final_ref = torch.zeros_like(initial)

    out = torch.zeros_like(q)
    flash_kda.fwd(
        q, k, v, g, beta, scale, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial, final_state=final, cu_seqlens=cu_seqlens,
    )
    torch.cuda.synchronize()
    assert flash_kda._last_backend == "fixed_tma"

    expected = torch.zeros_like(q)
    torch_ref(
        q, k, v, g, beta, scale, expected,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial_ref, final_state=final_ref,
        cu_seqlens=cu_seqlens,
    )
    _assert_close(out, expected)
    _assert_close(final, final_ref)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is required")
def test_varlen_tail_fp32_state():
    seq_lens = [17, 9, 23]
    total = sum(seq_lens)
    cu_seqlens = torch.tensor([0, 17, 26, total], dtype=torch.long, device="cuda")
    q, k, v, g, beta, A_log, dt_bias, scale = _make_inputs(1, total, 1)
    initial = torch.randn((3, 1, D, D), dtype=torch.float32, device="cuda")
    initial_ref = initial.clone()
    final = torch.zeros_like(initial)
    final_ref = torch.zeros_like(initial)

    out = torch.zeros_like(q)
    flash_kda.fwd(
        q, k, v, g, beta, scale, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial, final_state=final, cu_seqlens=cu_seqlens,
    )
    torch.cuda.synchronize()

    expected = torch.zeros_like(q)
    torch_ref(
        q, k, v, g, beta, scale, expected,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial_ref, final_state=final_ref,
        cu_seqlens=cu_seqlens,
    )
    _assert_close(out, expected)
    _assert_close(final, final_ref)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is required")
def test_short_eight_sequence_varlen_avoids_zero_width_compact_launch():
    seq_lens = [1] * 8
    total = sum(seq_lens)
    cu_seqlens = torch.arange(9, dtype=torch.long, device="cuda")
    q, k, v, g, beta, A_log, dt_bias, scale = _make_inputs(1, total, 4)

    _run_flash_and_ref(
        q, k, v, g, beta, scale, A_log, dt_bias, None, None, cu_seqlens
    )


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is required")
def test_forced_short_tail_fp32_state_uses_hybrid_backend(monkeypatch):
    monkeypatch.setenv("FLASHKDA_BACKEND", "hybrid_tma")
    seq_lens = [17, 256]
    total = sum(seq_lens)
    cu_seqlens = torch.tensor([0, 17, total], dtype=torch.long, device="cuda")
    q, k, v, g, beta, A_log, dt_bias, scale = _make_inputs(1, total, 64)
    initial = torch.randn((2, 64, D, D), dtype=torch.float32, device="cuda")
    initial_ref = initial.clone()
    final = torch.zeros_like(initial)
    final_ref = torch.zeros_like(initial)

    out = torch.zeros_like(q)
    flash_kda.fwd(
        q, k, v, g, beta, scale, out,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial, final_state=final, cu_seqlens=cu_seqlens,
    )
    torch.cuda.synchronize()
    assert flash_kda._last_backend == "hybrid_tma"

    expected = torch.zeros_like(q)
    torch_ref(
        q, k, v, g, beta, scale, expected,
        A_log=A_log, dt_bias=dt_bias, lower_bound=LOWER_BOUND,
        initial_state=initial_ref, final_state=final_ref,
        cu_seqlens=cu_seqlens,
    )
    _assert_close(out, expected)
    _assert_close(final, final_ref)


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is required")
def test_equal_varlen_fp32_h96_avoids_unsafe_fixed_view_backend():
    cu_seqlens = torch.tensor([0, 16, 32], dtype=torch.long, device="cuda")
    q, k, v, g, beta, A_log, dt_bias, scale = _make_inputs(1, 32, 96)
    initial = torch.randn((2, 96, D, D), dtype=torch.float32, device="cuda")
    final = torch.zeros_like(initial)

    _run_flash_and_ref(
        q, k, v, g, beta, scale, A_log, dt_bias, initial, final, cu_seqlens
    )
    assert flash_kda._last_backend == "tma"


@pytest.mark.skipif(not _cuda_available(), reason="CUDA is required")
def test_forced_imbalanced_aligned_varlen_uses_split_backend(monkeypatch):
    monkeypatch.setenv("FLASHKDA_BACKEND", "varlen_split_tma")
    seq_lens = [256, 256, 4096]
    total = sum(seq_lens)
    cu_seqlens = torch.tensor([0, 256, 512, total], dtype=torch.long, device="cuda")
    q, k, v, g, beta, A_log, dt_bias, scale = _make_inputs(1, total, 32)

    _run_flash_and_ref(
        q, k, v, g, beta, scale, A_log, dt_bias, None, None, cu_seqlens
    )
    assert flash_kda._last_backend == "varlen_split_tma"


def test_unknown_forced_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("FLASHKDA_BACKEND", "unknown")
    with pytest.raises(RuntimeError, match="unknown FLASHKDA_BACKEND"):
        flash_kda._selected_backend(None, 1, 16, 1, None, None)


def test_public_wrapper_has_no_execution_shortcut_cache():
    forbidden = (
        "_cuda_graph_cache",
        "_prepared_workspace_cache",
        "_prepared_workspace_key",
        "_workspace_cache",
        "_varlen_length_cache",
    )
    for name in forbidden:
        assert not hasattr(flash_kda, name)
