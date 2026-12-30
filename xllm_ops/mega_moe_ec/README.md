# MegaMoE EC on Ascend

Both architectures use the operator `mega_moe_ec` (registered as `MegaMoeEc`).
Include `aclnn_mega_moe_ec.h` and call `aclnnMegaMoeEcGetWorkspaceSize`
followed by `aclnnMegaMoeEc`. Rebuild callers against the matching headers
and operator package when upgrading.

## Ascend 950 EP8

Use a single host with eight mutually accessible NPUs. Each rank owns
six consecutive experts. BF16 inputs, NZ weights and TP=1 follow the
same tensor contract as A3. The 950 implementation uses the CATLASS
Ascend950 backend, hardware synchronization and one AIC per two AIVs.
The host tiler admits EP8 only for DAV_3510. The common layout helper
can plan layouts for multiple architectures, so check the target before
allocating any windows.

Build from a clean checkout with the pinned CATLASS submodule and a
configured CANN environment. The tested toolchain is CANN 9.2.0 on
AArch64. In the repository root run

```bash
git submodule update --init third_party/catlass
cd xllm_ops
bash build_aclnn.sh "$PWD" ascend950 "" mega_moe_ec
bash build/cann-ops-xllm*.run --install-path="$PWD/ec_opp" --quiet
source "$PWD/ec_opp/vendors/custom_xllm_math/bin/set_env.bash"
export LD_LIBRARY_PATH="$PWD/ec_opp/vendors/custom_xllm_math/op_api/lib:${LD_LIBRARY_PATH:-}"
```

Use `sync=0`, `weight_nz=1` and a unique rank in [0, 7]. A5 uses hardware
synchronization without the A3 C2C control address. Each rank allocates
`kControlBytes + plan.windowBytes` bytes. Initialize the control area to
zero once before the first launch. Keep the counters across launches.
For every rank, create the following views within its local allocation.

| Output | Byte offset from the end of the 4096-byte control area |
| --- | ---: |
| scores | 0 |
| published | plan.published |
| positions | plan.positions |
| window | plan.bank |

Allocate the fifth output, `out`, separately from the four window views.
The int64 `peer_table` contains rank, 8 and eight mapped base addresses
in rank order, each pointing at the start of the control area.
The caller must validate the mappings, spans, window aliases and matching
parameters across ranks before entering the collective. Launch each
layer on one stream in the same order on all ranks. Drain all ranks
before unmapping memory. A separate allocation for any of the first
four outputs breaks remote address translation.

Framework callers must provide mutually accessible EP8 windows. One
option is to allocate dedicated ACL IPC windows, authorize the seven peer
PIDs and exchange mapping metadata through HCCL. The kernel reads peer
rows directly using MTE. This setup avoids the A3-specific
`HcclCreateOpResCtx` path.

### EP8 scheduling and reference timings

The main pipeline overlaps expert dispatch, FC1, SwiGLU and FC2 across
stripes. The last stripe can hand a short final tile directly from Cube
to Vector through UB. Each Cube core then reuses its own SwiGLU slice in
L1 for FC2. The other slices still come from global memory. Reserving the
last tile avoids overwriting live L1 data during the main pipeline.

The handoff has two 32-row slots. A larger tail would have to wait for
the previous writes before reusing a slot. The scheduler keeps such
tails on the main path. For the three workloads in the table below,
the final stripe has 5,158, 2,713 or 2,661 rows. Its last 256-row tile
therefore contains 38, 153 or 101 valid rows. Only H8 uses the handoff.

The following times come from one complete run on a shared host with
eight Ascend 950PR NPUs (32 Cube and 64 Vector cores per NPU) and CANN
9.2.0. The measurements used deterministic BF16 inputs and prepacked NZ
weights. After two warmups each rank timed five calls per batch and
divided by five. We took the maximum across ranks for each batch, then
computed percentiles over all 24 batches. These are single-layer wall times.

| Case | Global tokens | P50 (ms) | P90 (ms) |
| --- | ---: | ---: | ---: |
| H8 | 125,230 | 47.382 | 47.428 |
| M8 | 54,470 | 20.625 | 20.643 |
| L8 | 21,286 | 8.109 | 8.119 |

All eight ranks passed the output, routing, position and window reuse
checks in each case. Two earlier runs did not complete, one during H8
and one during HCCL initialization. Neither contributes samples to the
table. The cause of the stalls on the shared host remains unresolved.

In a separate alternating comparison, keeping every routed and shared
SwiGLU activation local required smaller row tiles and more weight loads.
The adaptive schedule was faster in all 72 paired batches. Its H8, M8
and L8 medians were 47.398, 20.606 and 8.105 ms, compared with 235.265,
102.378 and 42.259 ms for the fully local experiment. The experiment's
last H8 batch took 303 seconds for five calls. We kept it in the sample.
Even its fastest H8 batch averaged 235.210 ms per call.

## Ascend A3 EP16 and EP48

Build the fused operator from the xllm_ops directory on an AArch64 A3 host
with CANN 9.1 and CATLASS. Install the generated package into a clean vendor
directory. Source its bin/set_env.bash before configuring xLLM and before
starting the workers. The installed mega_moe_ec_window.h and
aclnn_mega_moe_ec.h must come from the same build.

```bash
bash build_aclnn.sh "$PWD" ascend910_93 "" mega_moe_ec
bash build/cann-ops-xllm*.run --install-path="$PWD/ec_opp" --quiet
source "$PWD/ec_opp/vendors/custom_xllm_math/bin/set_env.bash"
```

Enable JOYO_MEGA_MOE=1 for JoyOV2. One SP group owns all 48 experts.
Use EP16 on one host or EP48 in one fully connected A3 SuperPod, TP=1,
BF16 inputs and NZ weights. The hidden and expert widths are 6144 and 4096.
Use the same package and rank order on all workers.

xLLM creates a private HCCL communicator and maps each input window.
The int64 peer_table contains local rank, group size and one window base
per rank in rank order. Reserve and zero the first 4096 bytes per rank
before the first launch. Scores, published tokens, positions and expert
outputs use the offsets from PlanWorld relative to the remaining payload.
The kernel pulls remote rows through MTE2 and keeps its barrier counters
in the reserved area. Run every layer in the same order, on one stream
per worker. Drain all pending work before closing the communicator.
