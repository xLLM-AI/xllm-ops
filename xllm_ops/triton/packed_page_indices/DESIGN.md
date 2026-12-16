# Packed page indices

## Interface

`prepare([X, M, cu], {})` validates the inputs and returns a plan.
`plan.run()` allocates a fresh output on each call. The convenience function
`run(inputs, attributes)` includes preparation. The operator has no attributes.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| X | `[R,C]` | Logical page IDs in request order |
| M | `[B]` or `[L,B]` | Nonnegative physical page IDs for one or more layers |
| cu | `[R+1]` | Cumulative active lengths, starting at zero |
| Output | `[P]` or `[L,P]` | Packed physical pages with the rank of M |

All tensors are contiguous ND int32 on one NPU. A nonzero storage offset is
valid. Each input and the output must fit within 2,147,483,647 elements.
`L` and `B` are positive. `R`, `C` and `P = cu[R]` may be zero.
For request `r`, let `n = cu[r+1] - cu[r]`. Require `0 <= n <= C`. For
each `0 <= j < n` and layer `l`, the translation is

```text
p = cu[r] + j
v = X[r, j]
Y[l, p] = -1 if v < 0 else M[l, v]
```

A one-dimensional mapping omits the layer axis. Every nonnegative active
page must be smaller than `B`. Values in the inactive suffix are unrestricted.
The half-open intervals `[cu[r], cu[r+1])` partition the output of each
layer, so repeated offsets represent empty requests and require no atomics.

## Preparation and updates

The Python entry point raises `TypeError` or `ValueError` for invalid inputs.
It reads the offsets once, computes lengths as Python integers, checks the
mapping minimum and reduces only active prefixes for the logical upper bound.
This preflight can synchronize the NPU. Its offsets, temporary prefix tensor
and reduction results are discarded before returning the plan.

The plan retains the three input tensors, shape and launch metadata, and the
loaded code. Each call rechecks shape, device, dtype, contiguity and ND format.
It reads the current X, M and cu directly on the device. In-place updates and
same-shape `set_()` are supported. Callers must keep the values valid and the
total P unchanged. Call `prepare` again when changing P, shape or device.
There is no per-call copy of page data to the host.

## Execution and storage

A Triton program handles one row and one column block. Its loads and stores
use the prefix length read from cu at launch. For a valid prefix, row-major
input addresses are `r*C + j` and `l*B + v`. The packed output address is
`l*P + p`. Storage offsets are already included in tensor data pointers.

| Output elements | Work per call | Explicit allocation beyond the output |
| --- | --- | --- |
| Zero | Return an empty tensor of the requested rank | None |
| Fewer than 32,768 | Fuse packing and lookup with one program per layer and row block, using blocks of 64, 128 or 256 columns | None |
| At least 32,768 | Pack once in blocks of 256 columns, then gather all layers and restore negative padding | `8*P` bytes of int64 indices and `P` bytes of boolean padding |

The small path saves the intermediate writes and the extra operator launches.
The large path shares packed indices across layers. It substitutes index zero
for negative pages before the native Gather. The C++ helper constructs the
mapping view on each call, uses ATen `index_select` and fills masked lanes in
place. The output occupies `4*L*P` bytes with `L = 1` for a vector. The table
excludes allocator rounding and scratch space inside runtime operations.

The plan keeps the public Triton JIT launcher for the selected grid. Every
call passes four tensors and the same five compile-time arguments. Triton
chooses a cached specialization for the current alignment and launches on
the current NPU stream. The C++ helper uses that same stream. Each call owns
its output and temporary tensors. Callers must order input producers and consumers
across streams and keep their storage alive until pending work completes.

## Measurement protocol

The PyTorch baseline precomputes positions for the fixed timing distribution.
Each call gathers the logical pages from X, converts to int64, gathers from M
and replaces negatives with `-1`. The candidate reads cu on every call.

| Case | X | M | P | Mean latency target |
| --- | --- | --- | ---: | ---: |
| `packed_perf_small` | 8 × 64 | 8 × 1024 | 287 | ≤ 40 µs |
| `packed_perf_large` | 64 × 256 | 32 × 4096 | 7898 | ≤ 75 µs |
| `packed_route_32736` | 7 × 385 | 32 × 67 | 1023 | Report only |
| `packed_route_32768` | 7 × 385 | 32 × 67 | 1024 | Report only |

After 50 warmup calls per implementation, six paired rounds alternate the
order of the two implementations. Each round times 200 complete calls plus
final device synchronization, divided by 200. This includes Python dispatch
and allocation. Preparation, data generation, compilation and the oracle run
outside the timed region.

For both primary cases the candidate must meet its mean target and reduce
both the mean and the median. The lower endpoint of the paired 95% interval
for mean savings must be positive. The driver resamples the six round
differences 10,000 times with seed 20261031 and linear percentile interpolation.

The allocator check keeps both plans and their inputs alive. It records the
peak increment for one warmed call and checks that active bytes return to the
starting value after dropping the output and releasing 20 further results.
These measurements cover allocations visible to the PyTorch NPU allocator.
