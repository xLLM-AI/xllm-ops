#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import math

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")


def _probabilities(logits):
    logits = logits.to(torch.float64)
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    weights = shifted.exp()
    return weights / weights.sum(dim=-1, keepdim=True)


def _sample_from_probabilities(probabilities, uniform):
    cumulative = torch.cumsum(probabilities.to(torch.float64), dim=0)
    threshold = float(uniform) * float(cumulative[-1])
    token = torch.searchsorted(cumulative, threshold, right=False)
    return min(int(token), probabilities.numel() - 1)


def _make_cdf_logits(vocab, distribution):
    indices = torch.arange(vocab, dtype=torch.float32)
    dense = (-0.01 * indices + 2.0 * torch.sin(0.31 * indices)
             + 0.7 * torch.cos(0.07 * indices))
    if distribution == "dense":
        return dense, vocab
    if distribution == "truncated64":
        return dense.masked_fill(indices >= 64, -math.inf), 64
    raise ValueError(f"unsupported distribution: {distribution}")


def _collect_first_tokens(logits, dtype, width, trials, chunk_size, seed):
    torch.npu.manual_seed(seed)
    single = logits.to(dtype).npu()
    vocab = single.numel()
    tokens = []
    for start in range(0, trials, chunk_size):
        count = min(chunk_size, trials - start)
        target = single.view(1, 1, vocab).expand(count, width, vocab)
        draft_ids = torch.zeros(
            (count, width - 1), dtype=torch.int64, device="npu")
        uniforms = torch.rand(
            (count, width), dtype=torch.float32, device="npu")
        output = custom_ops.rejection_sample_npu(
            target, draft_ids, None, uniforms, None)
        torch.npu.synchronize()
        tokens.append(output[:, 0].cpu())
    return torch.cat(tokens)


def _compute_cdf_error(tokens, logits, dtype, support):
    expected = torch.softmax(
        logits.to(dtype).to(torch.float64), dim=0)[:support]
    counts = torch.bincount(
        tokens.to(torch.int64), minlength=support)[:support].to(torch.float64)
    empirical_cdf = counts.cumsum(0) / tokens.numel()
    expected_cdf = expected.cumsum(0)
    return float((empirical_cdf - expected_cdf).abs().max())


def _rejection_sample_reference(target_logits,
                                draft_ids,
                                draft_logits=None,
                                uniforms=None,
                                do_sample=None):
    batch, width, vocab = target_logits.shape
    draft_width = width - 1
    output = torch.full((batch, width), -1, dtype=torch.int64)

    for row in range(batch):
        random = uniforms is not None and (
            do_sample is None or bool(do_sample[row]))
        step = 0
        while step < width:
            bonus = step == width - 1
            token_id = -1 if bonus else int(draft_ids[row, step])
            valid = 0 <= token_id < vocab
            p = _probabilities(target_logits[row, step])

            if not random:
                token = int(p.argmax())
            elif draft_logits is not None and valid:
                q = _probabilities(draft_logits[row, step])
                accept_probability = min(
                    1.0, float(p[token_id] / q[token_id]))
                if float(uniforms[row, step]) < accept_probability:
                    output[row, step] = token_id
                    step += 1
                    continue

                residual = torch.clamp(p - q, min=0.0)
                if float(residual.sum()) <= 0.0:
                    residual = p
                token = _sample_from_probabilities(
                    residual, uniforms[row, width - 1])
                output[row, step] = token
                step += 1
                break
            else:
                token = _sample_from_probabilities(
                    p, uniforms[row, step])
                output[row, step] = token
                if not valid or token != token_id:
                    step += 1
                    break
                step += 1
                continue

            output[row, step] = token
            if not valid or token != token_id:
                step += 1
                break
            step += 1

        while step < width:
            output[row, step] = -1
            step += 1

    return output


def _run_and_check(target_logits,
                   draft_ids,
                   expected,
                   draft_logits=None,
                   uniforms=None,
                   do_sample=None):
    actual = custom_ops.rejection_sample_npu(
        target_logits.npu(),
        draft_ids.npu(),
        None if draft_logits is None else draft_logits.npu(),
        None if uniforms is None else uniforms.npu(),
        None if do_sample is None else do_sample.npu(),
    )
    torch.npu.synchronize()
    actual_cpu = actual.cpu()

    assert actual_cpu.dtype == torch.int64
    assert actual_cpu.shape == expected.shape
    assert torch.equal(actual_cpu, expected), (
        f"rejection_sample mismatch\n"
        f"expected={expected}\nactual={actual_cpu}")


def test_rejection_sample_greedy():
    target_logits = torch.tensor(
        [
            [[0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]],
            [[0.0, 0.0, 5.0], [0.0, 5.0, 0.0], [5.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    draft_ids = torch.tensor([[1, 0], [0, 1]], dtype=torch.int64)
    expected = _rejection_sample_reference(target_logits, draft_ids)
    _run_and_check(target_logits, draft_ids, expected)


def test_rejection_sample_greedy_mask_without_uniforms():
    target_logits = torch.tensor(
        [
            [[0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]],
            [[0.0, 0.0, 5.0], [0.0, 5.0, 0.0], [5.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    draft_ids = torch.tensor([[1, 0], [0, 1]], dtype=torch.int64)
    do_sample = torch.zeros((2,), dtype=torch.bool)
    expected = _rejection_sample_reference(
        target_logits, draft_ids, do_sample=do_sample)
    _run_and_check(
        target_logits, draft_ids, expected, do_sample=do_sample)


def test_rejection_sample_random_point_mass_and_mixed_mask():
    target_logits = torch.tensor(
        [
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        ],
        dtype=torch.float32,
    )
    draft_ids = torch.tensor([[0, 1], [0, 0]], dtype=torch.int64)
    uniforms = torch.tensor(
        [[0.1, 0.8, 0.6], [0.5, 0.5, 0.5]], dtype=torch.float32)
    do_sample = torch.tensor([True, False])
    expected = _rejection_sample_reference(
        target_logits,
        draft_ids,
        uniforms=uniforms,
        do_sample=do_sample,
    )
    _run_and_check(
        target_logits,
        draft_ids,
        expected,
        uniforms=uniforms,
        do_sample=do_sample,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rejection_sample_probabilistic_residual(dtype):
    target_logits = torch.tensor(
        [[[0.2, 0.8], [0.8, 0.2]]], dtype=torch.float32).to(dtype)
    draft_logits = torch.tensor(
        [[[0.9, 0.1]]], dtype=torch.float32).to(dtype)
    draft_ids = torch.zeros((1, 1), dtype=torch.int64)
    uniforms = torch.tensor([[0.9, 0.5]], dtype=torch.float32)
    expected = _rejection_sample_reference(
        target_logits,
        draft_ids,
        draft_logits=draft_logits,
        uniforms=uniforms,
    )
    _run_and_check(
        target_logits,
        draft_ids,
        expected,
        draft_logits=draft_logits,
        uniforms=uniforms,
    )


CDF_CASES = [
    (torch.bfloat16, "dense", 1, 257, 262144, 8192, 0.0065),
    (torch.bfloat16, "dense", 3, 257, 262144, 8192, 0.0065),
    (torch.bfloat16, "dense", 15, 257, 262144, 8192, 0.0065),
    (torch.bfloat16, "truncated64", 1, 257, 262144, 8192, 0.0065),
    (torch.bfloat16, "truncated64", 3, 257, 262144, 8192, 0.0065),
    (torch.bfloat16, "truncated64", 15, 257, 262144, 8192, 0.0065),
    (torch.float16, "dense", 1, 257, 262144, 8192, 0.0065),
    (torch.float16, "dense", 3, 257, 262144, 8192, 0.0065),
    (torch.float16, "dense", 15, 257, 262144, 8192, 0.0065),
    (torch.float16, "truncated64", 1, 257, 262144, 8192, 0.0065),
    (torch.float16, "truncated64", 3, 257, 262144, 8192, 0.0065),
    (torch.float16, "truncated64", 15, 257, 262144, 8192, 0.0065),
    (torch.bfloat16, "truncated64", 3, 248320, 32768, 512, 0.02),
    (torch.float16, "truncated64", 3, 248320, 32768, 512, 0.02),
]


@pytest.mark.parametrize(
    "dtype,distribution,k,vocab,trials,chunk_size,threshold",
    CDF_CASES,
)
def test_rejection_sample_matches_cpu_fp64_cdf(
        dtype, distribution, k, vocab, trials, chunk_size, threshold):
    logits, support = _make_cdf_logits(vocab, distribution)
    tokens = _collect_first_tokens(
        logits,
        dtype,
        width=k + 1,
        trials=trials,
        chunk_size=chunk_size,
        seed=20261214,
    )
    max_error = _compute_cdf_error(tokens, logits, dtype, support)

    assert bool(tokens.lt(support).all()), (
        f"out-of-support token for {distribution=}, {dtype=}")
    assert max_error <= threshold, (
        f"{distribution=} {dtype=} {k=} {vocab=} {trials=}: "
        f"max CDF error {max_error} > {threshold}")
    torch.npu.empty_cache()
