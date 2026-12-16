# MegaMoE EC

Expert-choice MoE inference on one Ascend A3 host. The four operators use
the same CMake registration, ACLNN code generation and OPP package as the
`attention` operators.

## Build and install

Source CANN and initialize the xllm-ops submodules. All four operators use
the repository's `third_party/catlass/include` through `CANN_3RD_LIB_PATH`,
as in `x_attention` and `mc2/dispatch_ffn_combine`. The router only needs
CATLASS. Scores, slots and experts also use
[CATCCOS](https://gitcode.com/cann/catccos) and SHMEM built for the installed
CANN version. Run the standard build from the repository root.

```bash
export CATCCOS_PATH=/path/to/catccos
export SHMEM_HOME_PATH="$CATCCOS_PATH/3rdparty/shmem/install"
export LD_LIBRARY_PATH="$SHMEM_HOME_PATH/shmem/lib:${LD_LIBRARY_PATH:-}"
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

A partial selection generates the requested ACLNN interfaces. Selecting
all four also includes the session functions in the same `libcust_opapi.so`.
SHMEM is loaded on demand when starting a session. For a non-default
installation, source the installed vendor's `bin/set_env.bash` before
launching the workers.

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

## Session and routing

Use one process per device and the same ordered EP and SP ranks. E must
divide 48 and both TP and expert TP must be 1. The hidden and routed
intermediate dimensions are 6144 and 4096. The shared width is 8192 or 16384.

The optional C session functions in `op_api/mega_moe_ec_runtime.cpp` call
the generated ACLNN interfaces and own the symmetric SHMEM window.
`common/mega_moe_ec_profile.h` defines the request and layout.

1. Call `mega_moe_ec_supports_model` before loading weights. Set `validTokens`
   to T, `capacity` to C, `firstCapacity` to the first sample's capacity and
   `routedScale` to the finite model scale. Each non-empty sample contributes
   `ceil(length * top_p)` positions for `0 < top_p <= 1`.
2. Call `mega_moe_ec_plan` before any collective. Both queries return 1 on
   success. The planner bounds 32-bit tensor indexing and requires L * C
   to be at most 2²⁴ for exact FP32 addresses. Reserve `layout.windowBytes`
   plus 64 MiB of SHMEM heap overhead and sufficient space for model tensors.
3. Create a unique ID on the first rank, broadcast it and call
   `mega_moe_ec_init_shmem_window(rank, &request, uid, weight_nz)` on each
   rank with identical metadata.
4. Call `mega_moe_ec_publish` on the current stream. Select real tokens
   only. Scatter token ID i to column `(i / R) * S + i % R` using integer
   division. The address is `1 + local_expert * C + position`. Use zero for
   unselected entries and padding.
5. Call `mega_moe_ec_exchange_slots`, derive owner weights using the first
   R columns, then call `mega_moe_ec_forward`. Repeat for compatible layers.
   Synchronize the stream before `mega_moe_ec_release_shmem_window`.
   Never interleave requests on a window.

| EP16 sample lengths with top-p 0.125 | R | S | C |
| --- | ---: | ---: | ---: |
| (125230, 124678) | 15620 | 15624 | 31239 |
| (125230,) | 7827 | 7832 | 15654 |

## Test the installed operators

```bash
export TASK_QUEUE_ENABLE=0
for layout in ND NZ; do
    MEGA_MOE_EC_WEIGHT_FORMAT=$layout torchrun --standalone --nproc_per_node=16 \
        test/python_test/test_mega_moe_ec.py
done
```

The test checks scores and slot addresses exactly and compares the final
BF16 output with an analytical reference. EP16 covers production, distilled
and three-sample requests. Smaller groups use shorter sequences.
