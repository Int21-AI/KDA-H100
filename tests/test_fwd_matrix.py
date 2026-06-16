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


def _make_inputs(batch, tokens, heads, seed):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    shape = (batch, tokens, heads, D)
    q = F.normalize(
        torch.randn(shape, dtype=torch.float32, device="cuda", generator=generator),
        p=2,
        dim=-1,
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(shape, dtype=torch.float32, device="cuda", generator=generator),
        p=2,
        dim=-1,
    ).to(torch.bfloat16)
    v = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
    g = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
    beta = torch.randn(
        (batch, tokens, heads),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    A_log = torch.rand(heads, dtype=torch.float32, device="cuda", generator=generator)
    dt_bias = torch.rand(heads, D, dtype=torch.float32, device="cuda", generator=generator)
    return q, k, v, g, beta, A_log, dt_bias


def _state_args(n_seq, heads, state_mode, io_mode, seed):
    if state_mode == "none":
        return None, None
    dtype = torch.bfloat16 if state_mode == "bf16" else torch.float32
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    shape = (n_seq, heads, D, D)
    initial = None
    final = None
    if io_mode in ("in", "in_out"):
        initial = torch.randn(shape, dtype=dtype, device="cuda", generator=generator)
    if io_mode in ("out", "in_out"):
        final = torch.empty(shape, dtype=dtype, device="cuda")
    return initial, final


def _assert_close(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.035, atol=0.055)


def _run_case(batch, tokens, heads, state_mode, io_mode="in_out", cu_seqlens=None):
    seed = 100003 + batch * 101 + tokens * 17 + heads
    q, k, v, g, beta, A_log, dt_bias = _make_inputs(batch, tokens, heads, seed)
    n_seq = batch if cu_seqlens is None else cu_seqlens.numel() - 1
    initial, final = _state_args(n_seq, heads, state_mode, io_mode, seed + 29)
    initial_ref = None if initial is None else initial.clone()
    final_ref = None if final is None else torch.empty_like(final)
    out = torch.empty_like(q)
    expected = torch.empty_like(q)
    scale = 1.0 / math.sqrt(D)

    flash_kda.fwd(
        q,
        k,
        v,
        g,
        beta,
        scale,
        out,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=LOWER_BOUND,
        initial_state=initial,
        final_state=final,
        cu_seqlens=cu_seqlens,
    )
    torch.cuda.synchronize()
    torch_ref(
        q,
        k,
        v,
        g,
        beta,
        scale,
        expected,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=LOWER_BOUND,
        initial_state=initial_ref,
        final_state=final_ref,
        cu_seqlens=cu_seqlens,
    )

    _assert_close(out, expected)
    if final is not None:
        _assert_close(final, final_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("tokens", [16, 17, 64, 97, 256, 1024, 4096, 8192])
@pytest.mark.parametrize("heads", [1, 4, 32, 64, 96])
@pytest.mark.parametrize("state_mode", ["none", "bf16", "fp32"])
def test_fixed_matrix(tokens, heads, state_mode):
    _run_case(1, tokens, heads, state_mode)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("io_mode", ["in", "out", "in_out"])
@pytest.mark.parametrize("state_mode", ["bf16", "fp32"])
def test_optional_state_io(io_mode, state_mode):
    _run_case(1, 37, 4, state_mode, io_mode)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("batch,tokens,heads", [(2, 16, 4), (3, 37, 32), (4, 64, 1)])
@pytest.mark.parametrize("state_mode", ["none", "bf16", "fp32"])
def test_batched_matrix(batch, tokens, heads, state_mode):
    _run_case(batch, tokens, heads, state_mode)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "seq_lens",
    [
        [16, 16],
        [4, 8, 12],
        [64, 128, 256],
        [1300, 547, 2048, 963, 271, 3063],
        [1024] * 8,
        [17, 33, 65],
    ],
)
@pytest.mark.parametrize("heads", [1, 4, 32, 64, 96])
@pytest.mark.parametrize("state_mode", ["none", "bf16", "fp32"])
def test_varlen_matrix(seq_lens, heads, state_mode):
    offsets = [0]
    for length in seq_lens:
        offsets.append(offsets[-1] + length)
    cu_seqlens = torch.tensor(offsets, dtype=torch.long, device="cuda")
    _run_case(1, offsets[-1], heads, state_mode, cu_seqlens=cu_seqlens)
