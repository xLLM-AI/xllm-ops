<!-- Copyright 2026 The xLLM Authors. All Rights Reserved. -->

# RejectionSample

## Overview

`aclnnRejectionSample` verifies a batch of speculative token proposals. It is
designed for speculative decoding and accepts logits that have already been
processed by the caller, including temperature, masks and top-k/top-p
transforms. Logprob reporting, draft generation and model forward are outside
this operator.

## Directory structure

```text
rejection_sample/
├── op_host/   # operator definition, shape inference and tiling
├── op_kernel/ # Ascend C kernel implementation
└── README.md
```

## Operator Description

| Tensor | Shape | Type | Description |
|---|---|---|---|
| `target_logits` | `[B, K+1, V]` | FP32 / FP16 / BF16 | target-model logits |
| `draft_ids` | `[B, K]` | INT64 | proposed token ids; `-1` forces rejection |
| `draft_logits` | `[B, K, V]` | same as target | optional probabilistic draft logits |
| `uniforms` | `[B, K+1]` | FP32 | optional independent draws in `[0, 1)` |
| `do_sample` | `[B]` | BOOL | optional per-sequence random/greedy mask |
| `tokens` | `[B, K+1]` | INT64 | accepted prefix, recovery/bonus token, then `-1` |

`draft_logits`, `uniforms` and `do_sample` are optional.

- Greedy verification is used when `uniforms` is absent or the corresponding
  `do_sample` entry is false.
- `do_sample` may be supplied without `uniforms`; all rows then use greedy
  verification.
- For a point-mass draft, the kernel samples from the target distribution and
  accepts when the sampled token equals the proposed token.
- For a probabilistic draft, the kernel accepts with probability
  `min(1, p[id] / q[id])`. On rejection it samples from `max(p - q, 0)`.
- The last uniform in each row is reserved for residual sampling.
- At least one finite logit must exist in each row used for sampling. `-inf`
  masks are supported.

Supported ranges:

- `1 <= K <= 127`
- `1 <= V <= 1048576`
- contiguous ND tensors
- Ascend 910B
- Ascend 910_93

The AIV processes one sequence at a time and stops at the first rejection.
Logits are read in 8192-element tiles, with two adjacent tiles prefetched per
DMA. The kernel keeps the inverse-CDF reduction order in FP32 and does not
allocate vocabulary-sized noise or residual tensors.

## Build

The operator is included in the default Ascend 910B and Ascend 910_93 build
lists. To build only this operator package:

```bash
cd xllm_ops
bash build.sh --op-name rejection_sample --compute-unit=ascend910b
bash build.sh --op-name rejection_sample --compute-unit=ascend910_93
```


## Test

The Python test checks greedy verification, mixed random/greedy masks,
point-mass proposals and probabilistic residual sampling against a CPU
reference. It also compares the random sampling marginal distribution with a
CPU FP64 CDF across BF16/FP16, `K = 1/3/15`, and `V = 257/248320`.

```bash
cd test/python_test
bash build_and_run.sh
pytest -q test_rejection_sample.py
```
