# SegmentAwareRaggedAttention

Segment-aware prefill attention over ragged live query/key/value tensors and a
paged historical KV prefix. The kernel consumes segment boundaries and rules
directly without constructing a complete token-level attention mask on device.

## Supported inputs

- Contiguous ND tensors; BFLOAT16 query/key/value/cache and output.
- Eight query heads; KV heads 1, 2, 4, or 8; head dimension 32, 64, or 128.
- Page size 128 and an aligned historical prefix; INT32 offsets and page table.
- FLOAT32 `sm_scale`, rank-0 or `[1]`.
- Rule 0: causal prefix; rule 1: all keys through the segment end; rule 2:
  all preceding segments and the query's own key.
- Prefill only. Decode, MLA, noncontiguous tensors, empty input tensors and
  nonfinite floating-point inputs are outside the task's supported scope.

The caller supplies valid monotonic segment offsets and referenced page indices.
The ACLNN API and parameter shapes are documented in
[docs/aclnnSegmentAwareRaggedAttention.md](docs/aclnnSegmentAwareRaggedAttention.md).

## Build in xllm-ops

Run these commands from the repository root with the Ascend 950 CANN toolkit.
The kernel uses the repository's pinned CATLASS submodule.

```bash
export CANN_PATH=/path/to/cann
source "$CANN_PATH/set_env.sh"
git submodule update --init -- third_party/catlass
bash xllm_ops/build.sh --pkg --soc=ascend950 \
    --ops=segment_aware_ragged_attention --vendor_name=sara950 -j8
```

Install the generated package into an isolated directory before running the example:

```bash
SARA_INSTALL_ROOT=$(mktemp -d)
bash "xllm_ops/build_out/cann-ops-xllm-sara950_linux-$(uname -m).run" \
    --quiet --install-path="$SARA_INSTALL_ROOT"
export ASCEND_CUSTOM_OPP_PATH="$SARA_INSTALL_ROOT/vendors/sara950_xllm_math"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0
```

The operator targets Ascend 950 and uses the `op_kernel/arch35` implementation.
Tiling uses 32 pipeline stages and a notification interval of 4. No separate
TileLang checkout or Python runtime is required to build
the operator. The MIT-licensed helper functions and their attribution are
included in `op_kernel/third_party/tilelang`.

## Tests

The ACLNN example compares device outputs with a CPU float64 reference on
representative segment, paged KV, and GQA inputs. See the
[test instructions](tests/README.md).

The [66-case pytest suite](tests/pytest/cases.json) compares the installed
ACLNN operator with a CPU float64 reference. See the
[test instructions](tests/README.md#full-accuracy-suite) for the command and
per-case report.

## Directory layout

```text
op_host/       OpDef, shape/type inference and tiling
op_kernel/     Ascend C kernel and its local helper headers
examples/      Compilable ACLNN call and numerical regression
tests/pytest/  Accuracy cases, CPU reference and ACLNN test helper
docs/          ACLNN interface and design documentation
```
