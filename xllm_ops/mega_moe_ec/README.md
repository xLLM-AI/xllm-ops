# MegaMoE EC on Ascend A3

Build the fused operator from the xllm_ops directory on an AArch64 A3 host
with CANN 9.1 and CATLASS. Install the generated package into a clean vendor
directory. Source its bin/set_env.bash before configuring xLLM and before
starting the workers. The installed mega_moe_ec_window.h and
aclnn_mega_moe_ec_overlap.h must come from the same build.

```bash
bash build_aclnn.sh "$PWD" ascend910_93 "" mega_moe_ec_overlap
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
