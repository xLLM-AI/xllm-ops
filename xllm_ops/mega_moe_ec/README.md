# MegaMoE EC

On Ascend A3, MegaMoeEcOverlap runs router projection, expert selection,
dispatch, shared and routed FFNs, and weighted aggregation in one MIX launch.
Use BF16 with prepacked NZ weights and a single expert team (16 or 48 ranks).
For EP48, all 48 ranks share one set of experts, one expert per rank.
The first four outputs must point to the original symmetric SHMEM allocations
(scores, published tokens, reverse positions and expert results). Only the
last output is the model activation. All ranks must use the same OPP version.

The xLLM runtime keeps Publish, GlobalExperts and Finalize for other layouts
and older packages. Route and Experts remain available for two-call users.
Router, Scores and Slots remain available for split-path comparisons.

As in `mc2`, each operator has its own `op_host` and `op_kernel`.
The OPP build discovers `mega_moe_ec/op_host/CMakeLists.txt`. This entry
delegates to the same category CMake file as directory-based builds.
Only the selected child operators are included in the package.
Each host entry registers a public ACLNN operator and its kernel options.

## Build and install

After a plain Git clone, source CANN and run the standard build from the
xllm-ops root. The first build needs Git access to the submodule repositories.

```bash
bash build.sh -c ascend910_93
```

The build initializes the top-level dependencies before applying the
CATLASS compatibility patch. A3 Route, Scores, Slots and Experts use the
[CATCCOS](https://gitcode.com/cann/catccos) headers in `third_party/catccos`
and invoke the native CMake install target of its pinned `3rdparty/shmem`.
CATCCOS is a header-only dependency for these kernels. All EC kernels use the
top-level CATLASS headers. Router alone does not build SHMEM.

The generated vendor includes the SHMEM host headers under
`op_api/include/aclnnop/shmem` and the runtime, utilities and both bootstrap
plugins under `op_api/lib`. Incremental builds repair missing install files.
The xLLM build can use this SDK directly from the installed vendor.

For an offline build, initialize the submodules before disconnecting or set
`CATCCOS_PATH` to an existing CATCCOS checkout and `SHMEM_HOME_PATH` to an
installation containing `shmem/include`, `shmem/src/device` and `shmem/lib`.
An external CATCCOS checkout must already have SHMEM installed or use
`SHMEM_HOME_PATH`. These overrides take precedence and are never modified.
The pinned SHMEM revision resolves runtime symbols from `libruntime.so`
on CANN 9.0 and 9.1.

The SHMEM kernels compile with `ASCENDC_DUMP=0` to avoid allocating
and draining device print buffers on every launch. Keep this option the
same for both paths when measuring the routing speedup.
For an EC-only build from a plain clone, choose one command below. The root script
replaces the installed `custom_xllm_math` vendor, so keep the full build for
a deployment that needs other operators.

```bash
# Fused inference
bash build.sh -c ascend910_93 --no-build-flash --no-build-transformer \
    -n 'mega_moe_ec_route;mega_moe_ec_experts'

# Fused and split inference, including the independent tests
bash build.sh -c ascend910_93 --no-build-flash --no-build-transformer \
    -n 'mega_moe_ec_route;mega_moe_ec_router;mega_moe_ec_scores;mega_moe_ec_slots;mega_moe_ec_experts'
```

Each selection generates only the requested ACLNN interfaces. The standard
vendor package installs the public headers in
`$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include/aclnnop`.
The Experts operator also installs `mega_moe_ec_profile.h` there so that
xLLM and host tiling use the same window layout. For a non-default
installation, source the installed vendor's `bin/set_env.bash`.

## Three-kernel inference with replicated experts

Build the three operators together on Ascend A3 with the standard selection.

~~~bash
bash build.sh -c ascend910_93 --no-build-flash --no-build-transformer \
    -n 'mega_moe_ec_publish;mega_moe_ec_global_experts;mega_moe_ec_finalize'
~~~

Use one MTE-addressable SHMEM world of W = E × D ordered ranks. E is
host-local EP and divides 48. D is EDP (1, 2 or 3). Each contiguous group
of E ranks owns all 48 experts and lives on one host. For D > 1 use the
row team from aclshmem_team_split_2d with row width E. Rank attributes
are world-relative. Cross-host token routing requires direct peer access.

For T real tokens, R = ceil(T / W), L = 48 / E, S = align_up(R, 8),
P = align_up(R, 16). C is the sum of the per-sample capacities. Use the
installed mega_moe_ec_world.h and PlanWorld for all byte offsets.

| ACLNN call | Work | Output |
| --- | --- | --- |
| aclnnMegaMoeEcPublish | Project router logits and publish the input. Pack expert columns after the dense logits. | Symmetric BF16 scores [R + P, 48] and published input [R, 6144] |
| aclnnMegaMoeEcGlobalExperts | Fetch only owned columns from all ranks while running shared FC1. Select globally, compact team-local hits and run routed experts. | Symmetric INT32 positions [L, E × S], BF16 bank [L × C, 6144] and private BF16 shared activation [R, J] |
| aclnnMegaMoeEcFinalize | Exchange positions within the row team, normalize, combine and merge shared FC2 and gate. | Private BF16 output [R, 6144] |

J is the shared intermediate width. All ranks must use the same request,
sample boundaries, weight layout and stream order. Use contiguous ND views
of the original symmetric allocation for scores, published input, positions
and bank. Do not copy or reuse those buffers between calls. Allocate the
workspace returned by each ACLNN query separately from the symmetric heap.
Keys 0 and 1 select ND and packed NZ weights. Activations remain ND.

## Single-team operators

Let E be the EP size, L = 48 / E the number of local experts, and T the
total number of real tokens. Each rank owns R = ceil(T / E) token rows
including sequence padding. S = ceil(R / 8) * 8 is the aligned FP32 slot
stride of each owner. C is the sum of the per-sample capacities per expert.

| Directory | ACLNN interface | Result |
| --- | --- | --- |
| `mega_moe_ec_route` | `aclnnMegaMoeEcRoute` | Publish the local token shard and produce [L, C] IDs, [R, 48] slots and [R, 48] scales |
| `mega_moe_ec_router` | `aclnnMegaMoeEcRouter` | Project [R, 6144] to [R, 48] scores and publish the local token shard |
| `mega_moe_ec_scores` | `aclnnMegaMoeEcScores` | Gather [E * R, 48] scores in rank order |
| `mega_moe_ec_slots` | `aclnnMegaMoeEcSlots` | Exchange [L, E * S] one-based addresses to produce [48, S] owner slots |
| `mega_moe_ec_experts` | `aclnnMegaMoeEcExperts` | Run routed and shared experts and combine their outputs into [R, 6144] |

Each interface has a generated `GetWorkspaceSize` function. Use the installed
headers in `op_api/include/aclnnop` for the exact argument order. Route, Router
and Experts take `weight_nz` as the last attribute. Tiling keys 0 and 1
select ND and CATLASS zN respectively. Both use contiguous ND descriptors with
logical [N, K] or [L, N, K] dimensions. For key 1, the caller supplies bytes
packed as [..., N/16, K/16, 16_k, 16_n]. Pad the shared gate to 16 output
channels. Activations and the final Experts output are BF16 ND for both keys.

## Tensor and communication contracts

The EP size must divide 48. Both paths require `0 < C <= T` and
`L * C <= 2²⁴` under the shared schedule. The hidden and routed intermediate
dimensions are 6144 and 4096. The shared width is 8192 or 16384.

The caller uses `mega_moe_ec::SelectSchedule` to validate the request and
determine the symmetric window size and offsets. All ranks must use the same
request and call sequence. Launch Route and Experts on the same stream using
the same symmetric window. Keep the tokens at `Schedule::input` intact until
Experts finishes. The framework manages the SHMEM session and ACLNN launches.

### Fused routing

Route takes the original SHMEM window as a contiguous UINT8 vector,
BF16 activations `x[R, 6144]`, BF16 router weights `weight[48, 6144]`,
FP32 `offsets[1, T]` and INT64 `columns[C]`. The attributes are the SHMEM
FFTS configuration `sync`, `ep_size` and `weight_nz`. For a standalone
Route call the window must cover at least `Schedule::input + R * 12288`
bytes. Reserve the full window for a layer that also calls Experts.

For each sample with length `n`, zero-based sample index `s` and global
start `b`, use offset `2 * s` for all its tokens. Append the first
`min(n, ceil(n * top_p))` columns starting at `b` to the list of kept
columns. These offsets separate samples when sorting sigmoid scores.
Only the first T tokens participate in selection. For each selected token
the slot address is `1 + local_expert * C + position` with zero-based expert
and position indices. Unselected and padded slots are zero.

Pass the INT32 global token IDs, INT32 slots and FP32 scales directly to
Experts. For each real token, let `p` be its vector of sigmoid probabilities
and `mask` the indicator of positive slots. The owner computes
`p / max(sum(p * mask), 1e-9) * sqrt(sum(mask))` for all 48 experts and
rounds through BF16 before storing FP32. Padding rows have zero scales.

The caller allocates the workspace reported by the ACLNN query separately
from the SHMEM window. `common/mega_moe_ec_route_workspace.h` accounts for
the gathered scores, both sort buffers and the incoming slot slices.

### Split routing

Router writes scores at the window base. Scores, Slots and Experts reuse
this storage in sequence. The framework performs the intervening SHMEM
barriers, token selection and weight normalization.

For each selected token `i`, the Slots input column is
`(i / R) * S + i % R` using integer division. The split path represents
the same one-based addresses in FP32.

| EP16 sample lengths with top-p 0.125 | R | S | C |
| --- | ---: | ---: | ---: |
| (125230, 124678) | 15620 | 15624 | 31239 |
| (125230,) | 7827 | 7832 | 15654 |

## Test the installed operators independently

Use the same checkout as the build. On one Ascend A3 host, run the following from the repository
root. No xLLM build, model weights or xLLM export library are required.

```bash
source "$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/bin/set_env.bash"
cd test/python_test
python3 setup.py build_ext --inplace
export TASK_QUEUE_ENABLE=0
torchrun --standalone --nproc-per-node=16 -m pytest -q -x test_mega_moe_ec.py
```

Append `-k ec_route_`, `-k router`, `-k scores`, `-k slots` or `-k experts`
to select one operator. The trailing underscore in `ec_route_` excludes
Router. For example, use `-k 'ec_route_ and NZ'` to run one fused case
in isolation. Each distributed case broadcasts a fresh SHMEM ID over
Gloo, allocates its own symmetric window and calls only the selected
ACLNN operator. The test extension containing SHMEM bindings is optional
and loads only for the distributed cases.

| Operator | Positive cases | CPU reference | Rejected input |
| --- | ---: | --- | --- |
| Route | 2 | Published tokens, stable per-sample IDs and one-based slots exact, all scales with rtol 0.008 and atol 0 | Extra offset row |
| Router | 6 | Exact scores and published tokens from one-hot inputs | Unknown weight layout |
| Scores | 3 | Exact BF16 shards in rank order | Extra expert column |
| Slots | 3 | One-based FP32 addresses for this owner, including zero padding | Unaligned owner slice |
| Experts | 6 | Synthetic dispatch, SwiGLU, routed and shared FC2, gate and weighted combine, BF16 with rtol 0.01 and atol 0 | Unpadded shared gate |

Route runs in ND and NZ on a short request of lengths (1, 2049, 2053) with
top-p 0.125. It checks tied scores, the sort tile boundary, zero-hit tokens
and sequence padding. The other four operators use the two requests above
and a third request of lengths (1, 65539, 65543) with top-p 0.25 and shared
width 16384. Router and Experts each run in ND and NZ. Each negative case
checks for a failure from the corresponding ACLNN workspace query. The EP16
command runs all 25 tests on each rank.

For a single NPU or a build without SHMEM, run
`python3 -m pytest -q test_mega_moe_ec.py -k router`. Plain pytest skips
the multi-rank tests. The Experts test generates token choices and weights
directly. To compare fused and split routing through the framework, see
`tests/core/kernels/npu/test_mega_moe_ec.py` in xLLM.
