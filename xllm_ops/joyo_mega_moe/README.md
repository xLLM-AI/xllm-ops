# JoyOV2 MegaMoE for Ascend A3

This is a single-node expert-choice inference path. Run one process per device
with the same 16 ranks in the same order for EP and SP. TP and expert TP are
both 1. Each rank owns 3 of 48 routed experts.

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

## Test on 16 NPUs

```bash
export TASK_QUEUE_ENABLE=0
for layout in ND NZ; do
    JOYO_WEIGHT_FORMAT=$layout torchrun --standalone --nproc_per_node=16 \
        test/python_test/test_joyo_mega_moe.py
done
```

The test generates sparse weights, checks gathered scores and slot addresses
exactly, and compares the final BF16 output against an analytical reference.

## Operators and ordering

| Directory | Inputs | Result |
| --- | --- | --- |
| `joyo_moe_router` | [15620, 6144] local tokens and [48, 6144] router | [15620, 48] scores and a published copy of the tokens |
| `joyo_moe_scores` | Symmetric local scores | [249920, 48] all-gather in rank order |
| `joyo_moe_slots` | [3, 249920] FP32 one-based slot addresses, zero for a miss | [48, 15624] aligned owner slice |
| `joyo_moe_experts` | Published tokens, expert IDs, weights, owner slots and scales | [15620, 6144] routed plus gated shared output |

## Request planning

The compiled specialization is defined in `common/joyo_moe_profile.h`.
Its model geometry and tile schedules are shared by the OPP and direct
paths. The current geometry uses 6144 hidden channels, routed width 4096
and shared width 8192 or 16384. The direct interface consumes a
`joyo::Request`. Rebuild dependent clients when replacing the old
fixed-shape libraries. The router computes stripe boundaries from the
local shard and the device's cube core count. This preserves the local
projection's BF16 accumulation order near expert-choice cutoffs.

1. Call `joyo_moe_supports_model(&request)` with EP size, expert count,
   hidden size, intermediate size and shared width before weight loading.
2. Pass the actual valid token count, the first sample's capacity, the total
   capacity per expert and the model's FP32 routed scale. Each sample
   contributes `ceil(length * top_p)` selected tokens. The current two-sample
   plan requires positive capacities, at most 32768 positions per expert,
   a finite routed scale and 15620 tokens per rank after padding
   (249905 through 249920 valid tokens in total).
3. Call `joyo_moe_plan(&request, &layout)`. Both queries return 1 for
   supported inputs and 0 otherwise. Use `layout.rows`, `layout.slotStride`
   and `layout.slotAlignment` for allocation. The first owned column is
   `(rank * layout.rows) % layout.slotAlignment`. Unsupported requests must
   select the fallback before allocating a communication window.
4. Initialize all ranks with `joyo_init_shmem_window(rank, &request, uid)`
   using the same unique ID and request. The runtime reserves a 3 GiB
   symmetric window per rank plus 64 MiB of heap capacity.
5. On a single stream call `joyo_moe_publish`, perform expert choice,
   call `joyo_moe_exchange_slots`, derive owner weights and call
   `joyo_moe_forward`. Repeat for compatible layers. Synchronize before
   `joyo_release_shmem_window()`. Never interleave requests on a window.

For example, lengths (125230, 124678) at top-p 0.125 give 15654 and 15585
selected tokens per expert. These values determine the live stripe boundaries.
The caller computes routing weights in FP32. For C ABI call signatures
and a complete run, see `test/python_test/test_joyo_mega_moe.py`.

## Registered operator build

Each operator has its own `op_host` registration, inference and tiling files
and an `op_kernel` implementation. With the dependencies above, select all
four ND operators from the repository build.

```bash
bash build.sh -c ascend910_93 -n 'joyo_moe_router;joyo_moe_scores;joyo_moe_slots;joyo_moe_experts'
```

These low-level entries require a live EP16 SHMEM group. The caller must bind
the score output and slot table to the window base and the published tokens
to byte offset `kLocalExperts * kMaxCapacity * kHidden * sizeof(BF16)`.
Pass the same window to the expert kernel. Fence publication and reuse across
ranks. Supply `shmemx_get_ffts_config()` as the sync attribute of the
communication kernels. The expert entry also takes `first_capacity` (integer)
and `routed_scale` (float). It reads the total capacity from the ID tensor
and the valid token count from the sample offsets. The xLLM library handles
this lifetime and ordering for both layouts.
