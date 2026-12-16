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

The input contains 125230 and 124678 valid tokens followed by 12 padding rows.
Each expert selects 31239 tokens across the two samples, using top-p 0.125.
The caller sorts scores and computes routing weights in FP32. Start reading
the 15620 owner columns at offset 0 on even ranks and 4 on odd ranks. Routed
FFNs have width 4096. Shared widths 8192 and 16384 use different stripe plans.
The final routed contribution is scaled by 10.

`joyo_moe_runtime.cpp` builds the four device sources into a single host
library. It owns one 3 GiB symmetric window per rank and an extra 64 MiB of
heap capacity. Initialize once with a shared unique ID. Call
`joyo_route_and_publish_ep16_tile`, compute expert choice, call
`joyo_exchange_ep16_router_metadata`, derive owner weights, then call
`joyo_ep16_tile_forward_published` on the same stream. Synchronize before
releasing the window. All ranks must use the same format and stripe plan.
Never interleave independent requests on a window.

## Registered operator build

Each operator has its own `op_host` registration, inference and tiling files
and an `op_kernel` implementation. With the dependencies above, select all
four ND operators from the repository build.

```bash
bash build.sh -c ascend910_93 -n 'joyo_moe_router;joyo_moe_scores;joyo_moe_slots;joyo_moe_experts'
```

These low-level entries require a live EP16 SHMEM group. The caller must bind
the score output and slot table to the window base and the published tokens
to byte offset `3 * 31239 * 6144 * 2`. Pass the same window to the expert
kernel. Fence publication and reuse across ranks, pass the local rank to
the router, and supply `shmemx_get_ffts_config()` as the sync attribute of
the communication kernels. The xLLM library handles this lifetime and ordering
for both layouts.
