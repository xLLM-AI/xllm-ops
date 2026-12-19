# MegaMoE EC

Expert-choice MoE inference on one Ascend A3 host. As in `mc2`, each
operator has its own `op_host` and `op_kernel`. The OPP build discovers
`mega_moe_ec/*/op_host/CMakeLists.txt` through `op_add_subdirectory`.
Directory-based builds use the category and per-operator CMake files.
Each host entry registers a public ACLNN operator and its kernel options.

## Build and install

Source CANN and initialize the xllm-ops submodules with
`git submodule update --init --recursive`. All four operators use
the repository's `third_party/catlass/include` through `CANN_3RD_LIB_PATH`,
as in `x_attention` and `mc2/dispatch_ffn_combine`. The router only needs
CATLASS. Scores, slots and experts also use
[CATCCOS](https://gitcode.com/cann/catccos) and SHMEM built for the installed
CANN version. Set these paths before running the standard build from the
repository root or starting the xLLM build that compiles this submodule.

```bash
export CATCCOS_PATH=/path/to/catccos
export SHMEM_HOME_PATH="$CATCCOS_PATH/3rdparty/shmem/install"
bash build.sh -c ascend910_93
```

The default A3 build includes this family when the dependencies are available.
Without CATCCOS or SHMEM, the router and unrelated operators can still build. To select only the EC
operators on an isolated machine, use the following command. The root script
replaces the installed `custom_xllm_math` vendor, so keep the full build for
a deployment that needs other operators.

```bash
bash build.sh -c ascend910_93 -n 'mega_moe_ec_router;mega_moe_ec_scores;mega_moe_ec_slots;mega_moe_ec_experts'
```

Each selection generates only the requested ACLNN interfaces. The standard
vendor package installs the public headers in
`$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include/aclnnop`.
The Experts operator also installs `mega_moe_ec_profile.h` there so that
xLLM and host tiling use the same window layout. For a non-default
installation, source the installed vendor's `bin/set_env.bash`.

## Operators

Let E be the EP size, L = 48 / E the number of local experts, and T the
total number of real tokens. Each rank owns R = ceil(T / E) token rows
including sequence padding. S = ceil(R / 8) * 8 is the aligned FP32 slot
stride of each owner. C is the sum of the per-sample capacities per expert.

| Directory | ACLNN interface | Result |
| --- | --- | --- |
| `mega_moe_ec_router` | `aclnnMegaMoeEcRouter` | Project [R, 6144] to [R, 48] scores and publish the local token shard |
| `mega_moe_ec_scores` | `aclnnMegaMoeEcScores` | Gather [E * R, 48] scores in rank order |
| `mega_moe_ec_slots` | `aclnnMegaMoeEcSlots` | Exchange [L, E * S] one-based addresses to produce [48, S] owner slots |
| `mega_moe_ec_experts` | `aclnnMegaMoeEcExperts` | Run routed and shared experts and combine their outputs into [R, 6144] |

Each interface has a generated `GetWorkspaceSize` function. Use the installed
headers in `op_api/include/aclnnop` for the exact argument order. The router and
expert operators take `weight_nz` as the last attribute. Tiling keys 0 and 1
select ND and CATLASS zN respectively. Both use contiguous ND descriptors with
logical [N, K] or [L, N, K] dimensions. For key 1, the caller supplies bytes
packed as [..., N/16, K/16, 16_k, 16_n]. Pad the shared gate to 16 output
channels. Activations and outputs are BF16 ND for both keys.

## Tensor and communication contracts

The EP size must divide 48. The hidden and routed intermediate dimensions
are 6144 and 4096. The shared width is 8192 or 16384.

The caller uses `mega_moe_ec::SelectSchedule` to validate the request and
determine the symmetric window size and offsets. On each rank, the Router
writes scores at the base of this window and published tokens at
`Schedule::input`. Scores, Slots and Experts reuse the base at different
points in the same stream. Keep the published tokens intact until Experts
finishes. The framework owns the SHMEM session, stream barriers, selection
of real tokens and ACLNN launches.

For each selected token `i`, the Slots input column is
`(i / R) * S + i % R` using integer division. The FP32 address is
`1 + local_expert * C + position`. Unselected entries and padding are zero.
`L * C` must be at most 2²⁴ for exact FP32 addresses.

| EP16 sample lengths with top-p 0.125 | R | S | C |
| --- | ---: | ---: | ---: |
| (125230, 124678) | 15620 | 15624 | 31239 |
| (125230,) | 7827 | 7832 | 15654 |

## Test the installed operators independently

Source the installed vendor and use the same CATCCOS and SHMEM versions
as the build. On one Ascend A3 host, run the following from the repository
root. No xLLM build, model weights or xLLM export library are required.

```bash
cd test/python_test
export LD_LIBRARY_PATH="$SHMEM_HOME_PATH/shmem/lib:${LD_LIBRARY_PATH:-}"
python3 setup.py build_ext --inplace
export TASK_QUEUE_ENABLE=0
torchrun --standalone --nproc-per-node=16 -m pytest -q -x test_mega_moe_ec.py
```

Append `-k router`, `-k scores`, `-k slots` or `-k experts` to select one
operator. For example, use `-k 'experts and NZ and distilled'` to run one
case in isolation. Each distributed case broadcasts a fresh SHMEM ID
over Gloo, fills its own symmetric window and calls only the selected
ACLNN operator. The test extension containing SHMEM bindings is optional
and loads only for the distributed cases.

| Operator | Positive cases | CPU reference | Rejected input |
| --- | ---: | --- | --- |
| Router | 6 | Exact scores and published tokens from one-hot inputs | Unknown weight layout |
| Scores | 3 | Exact BF16 shards in rank order | Extra expert column |
| Slots | 3 | One-based FP32 addresses for this owner, including zero padding | Unaligned owner slice |
| Experts | 6 | Synthetic dispatch, SwiGLU, routed and shared FC2, gate and weighted combine, BF16 with rtol 0.01 and atol 0 | Unpadded shared gate |

At EP16 the positive cases use the two requests above and a third request
of lengths (1, 65539, 65543) with top-p 0.25 and shared width 16384. Router
and Experts each run in ND and NZ. Each negative case checks for a failure
from the corresponding ACLNN workspace query. All 22 tests run on each rank.

For a single NPU or a build without SHMEM, run
`python3 -m pytest -q test_mega_moe_ec.py -k router`. Plain pytest skips
the multi-rank tests. The Experts test generates token choices and weights
directly. To check the four operators together through the framework, see
`tests/core/kernels/npu/test_mega_moe_ec.py` in xLLM.
