# common

Sources and build support shared by the operators under `xllm_ops/mc2` that run on the mc2 pipeline of
ops-transformer: `alltoall_gate_matmul` and `alltoall_gate_matmul_rmsnorm_gate_add`.

| File | Content |
| --- | --- |
| `mc2_common.cmake` | Build support. `add_mc2_common_support(<OpName>)`, called from the `op_host/CMakeLists.txt` of an operator, compiles the mc2 host sources of the `third_party/ops-transformer` submodule that the two operators use into the host targets of the build (once per build) and adds the include directories of that operator's kernel (the `mc2` directory of the submodule and `op_kernel/` of this directory). |
| `op_kernel/window_communicator.h` | HcclShmem window direct-write communicator (default for `AlltoallGateMatmulRmsnormGateAdd`, `XLLM_A2AMM_WINCOMM=1` for `AlltoallGateMatmul`), used by the kernels of both operators. |
| `op_kernel/mc2_vec_transpose_gate.h` | Gate transpose stage of the matmul pipeline, used by the kernels of both operators. |
| `op_host/alltoall_gate_matmul_ext.h` | Input and attribute indices that the gate extension adds to AlltoAllMatmul. The tiling utilities of ops-transformer are used unchanged. |
| `op_host/cann_log_macros.h` | Corrects `OP_LOGE_WITH_INVALID_INPUT` for the CANN 9.0.0 toolkit; included before every translation unit that compiles the mc2 host sources of ops-transformer. |
| `utils/mc2_comm_algo_selector.h`, `.cpp` | The communication algorithm selector of ops-transformer with one change, see below. |

`mc2_comm_algo_selector.{h,cpp}` is the only file here that replaces a file of ops-transformer. It adds
the topology flag `TOPO_FLAG_L0_NONCOVER_INST` (an L0 instance type exists that does not cover the whole
L0) and requires it in `TOPO_FLAG_L0_MESH_1D_CLOS`, so that the table entry of the mixed mesh + CLOS
topology no longer matches full-mesh topologies, in which the 1D mesh instances cover the whole L0 as
well. The build compiles this copy instead of the one of the submodule, and `allto_all_comm_algo_table.h`
of the submodule is compiled against this header. Everything else of the mc2 sources is used from the
submodule unchanged.

The mc2 host sources need `op_const_def.h` of opbase, which is not part of the ops-transformer tree.
`mc2_common.cmake` runs `cmake/third_party/opbase.cmake` of the submodule, which checks out the commit
pinned there into `third_party/opbase` of the submodule checkout, or reuses the checkout that is already
there.
