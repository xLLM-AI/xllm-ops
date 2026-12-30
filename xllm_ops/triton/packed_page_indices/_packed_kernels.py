# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm-ops/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton Ascend kernels for the two packed page lookup paths."""

import triton
import triton.language as tl


@triton.jit
def _prefix(X, CU, C: tl.constexpr, P: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // CHUNKS
    col = (pid % CHUNKS) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(CU + row)
    end = tl.load(CU + row + 1)
    # Keep addresses inside both allocations even on a malformed update.
    bounds = (start >= 0) & (start <= end) & (end <= P)
    active = bounds & (col < C) & (col < end - start)
    # Tails may contain arbitrary values, including INT32_MAX.
    logical = tl.load(X + row * C + col, mask=active, other=-1)
    return start, col, active, logical


@triton.jit
def translate(
    X,
    M,
    CU,
    OUT,
    C: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start, col, active, logical = _prefix(X, CU, C, P, CHUNKS, BLOCK)
    layer = tl.program_id(1)
    valid = (logical >= 0) & (logical < B)
    index = tl.where(valid, logical, 0)
    page = tl.load(M + layer * B + index, mask=active & valid, other=-1)
    tl.store(OUT + layer * P + start + col, page, mask=active)


@triton.jit
def pack_indices(
    X,
    CU,
    INDICES,
    PAD,
    C: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start, col, active, logical = _prefix(X, CU, C, P, CHUNKS, BLOCK)
    valid = (logical >= 0) & (logical < B)
    # All layers share the same int64 Gather indices and padding mask.
    index = tl.where(valid, logical, 0)
    tl.store(INDICES + start + col, index.to(tl.int64), mask=active)
    tl.store(PAD + start + col, ~valid, mask=active)
