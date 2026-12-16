# JoyOV2 MegaMoE for Ascend A3

This is a single-node expert-choice inference path. Run one process per device
with the same ordered EP and SP ranks. The group size must evenly divide
48 experts. TP and expert TP are both 1. Inputs are BF16 and the hidden,
routed intermediate and shared dimensions are 6144, 4096 and either 8192
or 16384, respectively.

## Build the libraries used by xLLM

Source the CANN environment. Use a recursive [CATCCOS](https://gitcode.com/cann/catccos)
checkout with its matching [CATLASS](https://gitcode.com/cann/catlass) submodule.
Build SHMEM according to the CATCCOS instructions. The commands below assume
the default SHMEM install prefix. Run them from the xllm-ops repository root.

```bash
export CATCCOS_PATH=/path/to/catccos
export SHMEM_HOME_PATH="$CATCCOS_PATH/3rdparty/shmem/install"
export LD_LIBRARY_PATH="$SHMEM_HOME_PATH/shmem/lib:${LD_LIBRARY_PATH:-}"
export XLLM_JOYO_MOE_LIB_DIR="$PWD/build/joyo_mega_moe"
bash xllm_ops/joyo_mega_moe/build.sh "$XLLM_JOYO_MOE_LIB_DIR"
```

The script produces `libxllm_joyo_mega_moe.so` (ND) and
`libxllm_joyo_mega_moe_nz.so` (packed B). Both use BF16 ND activations
and outputs. In the NZ build all projections use CATLASS zN. Pack a logical
weight stored as [N, K] into [N/16, K/16, 16_k, 16_n]. Keep the expert
dimension outermost. Pad the shared gate to 16 output channels.

## Test the operator

```bash
export TASK_QUEUE_ENABLE=0
for layout in ND NZ; do
    JOYO_WEIGHT_FORMAT=$layout torchrun --standalone --nproc_per_node=16 \
        test/python_test/test_joyo_mega_moe.py
done
```

The test checks scores and slot addresses exactly and compares the final
BF16 output against an analytical reference. On 16 ranks it exercises
production, single-sample distilled and three-sample requests. Change
`--nproc_per_node` to test smaller groups with shorter sequences.

## Operators and ordering

Let E be the number of EP ranks, L = 48 / E the number of local experts
and T the total number of real tokens. R = ceil(T / E) includes sequence
padding on the last ranks. S = ceil(R / 8) * 8 is the independently
aligned FP32 slot stride of each token owner. C is the sum of the
per-sample capacities for each expert.

| Directory | Inputs | Result |
| --- | --- | --- |
| `joyo_moe_router` | [R, 6144] tokens and [48, 6144] router | [R, 48] scores and published tokens |
| `joyo_moe_scores` | Symmetric local scores | [E * R, 48] scores in rank order |
| `joyo_moe_slots` | [L, E * S] FP32 one-based addresses, zero for a miss | [48, S] slots for the local owner |
| `joyo_moe_experts` | Published tokens, [L, C] token IDs, weights, slots, scales and [1, T] offsets | [R, 6144] routed plus gated shared output |

## Request planning

Rebuild both libraries and the xLLM adapter together. The dynamic planner
uses `joyo_moe_plan_v2`. The older layout and slot table are incompatible.

1. Call `joyo_moe_supports_model(&request)` with the EP size, expert count,
   hidden size, intermediate size and shared width before weight loading.
2. Set `validTokens` to T, `capacity` to C, `firstCapacity` to the first
   sample's capacity and `routedScale` to the model's finite FP32 scale.
   Each non-empty sample contributes `ceil(length * top_p)` positions for
   `0 < top_p <= 1`. A single sample uses `firstCapacity == capacity`.
3. Call `joyo_moe_plan_v2(&request, &layout)`. Both queries return 1 for
   supported inputs and 0 otherwise. Select a fallback before any collective
   on rejection. The planner bounds 32-bit tensor indexing and requires
   `L * C <= 2^24` for exact FP32 slot IDs. Check that each device can fit
   `layout.windowBytes`, 64 MiB of SHMEM overhead and the model.
4. Initialize all ranks with `joyo_init_shmem_window(rank, &request, uid)`
   using identical request metadata and the same group unique ID.
5. On a single stream call `joyo_moe_publish`, select real tokens only,
   call `joyo_moe_exchange_slots`, derive owner weights and call
   `joyo_moe_forward`. Repeat for compatible layers. Synchronize before
   `joyo_release_shmem_window()`. Never interleave requests on a window.

Scatter token ID i into column `(i / R) * S + i % R` using integer division.
The value is `1 + local_expert * C + position`. Each owner uses the first
R returned columns. All padding entries are zero. Slot padding changes only
the exchange table. Expert IDs always refer to the original token order.

Example requests with EP16 and top-p 0.125 use the same compiled libraries.

| Sample lengths | R | S | C |
| --- | ---: | ---: | ---: |
| (125230, 124678) | 15620 | 15624 | 31239 |
| (125230,) | 7827 | 7832 | 15654 |

See `common/joyo_moe_profile.h` for the host planner and
`test/python_test/test_joyo_mega_moe.py` for the pointer ABI.

## Registered operator build

Each operator has its own `op_host` registration, inference and tiling files
and an `op_kernel` implementation. With the dependencies above, select all
four ND operators from the repository build.

```bash
bash build.sh -c ascend910_93 -n 'joyo_moe_router;joyo_moe_scores;joyo_moe_slots;joyo_moe_experts'
```

These low-level entries require a live SHMEM group. Use
`joyo::SelectSchedule(request, plan)` to size the window. Bind scores and
the slot table to its base in separate phases. Publish the local tokens at
byte offset `plan.input` and pass that same window to the expert operator.
Fence publication and reuse across ranks. Supply `shmemx_get_ffts_config()`
as the sync attribute of each communication kernel. Scores also takes
`ep_size`. Slots derives E from the input's local expert count. The expert
entry takes `first_capacity` and `routed_scale`. It derives C and E from
the ID tensor and T from the sample offsets, then verifies R and the
window size. The direct library manages this lifetime for both layouts.
