# QkvPartRmsnormRope API

单分支 QKV/gate 投影 + 后处理融合算子：`y = post_part(x @ weightᵀ)`。
`part=0/1` 为 Q/K（逐 head RMSNorm + RoPE），`part=2` 为 V（恒等），
`part=3` 为 gate（sigmoid）。内部设计与数值口径见 [design.md](design.md)。

## aclnn

头文件由构建生成，随 vendor 包发布：

```cpp
#include "aclnnop/aclnn_qkv_part_rmsnorm_rope.h"

aclnnStatus aclnnQkvPartRmsnormRopeGetWorkspaceSize(
    const aclTensor *x,        // [1, rows, hidden]  BF16  ND
    const aclTensor *weight,   // [nCols, hidden]    BF16  ND
    const aclTensor *gamma,    // [128]              BF16  ND
    const aclTensor *rope,     // [rows, 128]        FLOAT ND
    int64_t part,              // 0=Q  1=K  2=V  3=gate
    const aclTensor *y,        // [1, rows, nCols]   BF16  ND
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnQkvPartRmsnormRope(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

四个输入均为 `REQUIRED` 且 `AutoContiguous`（非连续输入会被自动连续化）；
输出 `y` 由 kernel 直写地址，**必须连续**。

## 参数约束

| 参数 | dtype | shape | 约束 |
| --- | --- | --- | --- |
| `x` | BF16 | `[1, rows, hidden]` | dim0 固定 1；`0 < rows ≤ INT32_MAX`；`hidden % 256 == 0` 且 `hidden ≤ 6144` |
| `weight` | BF16 | `[nCols, hidden]` | dim1 必须等于 `x.hidden`；非 gate：`nCols % 128 == 0` 且 `nCols/128 ≤ 8192`；gate：`0 < nCols ≤ 128` |
| `gamma` | BF16 | `[128]` | 固定 128（head_dim） |
| `rope` | FLOAT | `[rows, 128]` | 行数与 `x.rows` 一致；布局 `[cos(64) | sin(64)]`（rotate_half） |
| `part` | int64 属性 | — | 仅接受 0/1/2/3，`REQUIRED` |
| `y` | BF16 | `[1, rows, nCols]` | 由 InferShape 推出，kernel 原地直写 |

语义速览（逐级 bf16 舍入链、跨架构位级差异说明见
[design.md §2](design.md#2-数学语义)）：

```text
part=0/1:  y_head = bf16( bf16(x̂₁·cos) ∓ bf16(x̂₂·sin) 组合 )，x̂ = bf16(rmsnorm(r)·gamma)，eps=1e-6
part=2:    y = r
part=3:    y = sigmoid(r) = 1/(1+exp(−r))
```

## 支持平台与运行配置

| 项 | 值 |
| --- | --- |
| SOC | `ascend910b`、`ascend910_93`、`ascend950`（op def AddConfig） |
| 核数要求 | AIC ≥ 24 且 AIV ≥ 48，否则 Tiling 拒绝 |
| 执行形态 | `MIX_AIC_1_2`，`SetBlockDim(24)`，tilingKey=0（单编译实例） |
| 动态 shape | `DynamicShapeSupportFlag(true)`：InferShape 放行 `-1` 维，运行期 Tiling 按上表静态合同复检 |
| workspace | `GetWorkspaceSize` 返回 `LibApiWorkSpaceSize + 3 MiB`（24 核 × 2 槽 × 256×128 BF16） |

## 调用示例

```cpp
// 生产形态：rows=15620, hidden=6144；四分支 nCols = 6144/2048/2048/48。
// 设备内存均已由 aclrtMalloc 分配并填充。
// 连续张量的 strides 为逐维元素步长（行主序累乘），storageDims 与 dims 相同。
static aclTensor *mkTensor(const std::vector<int64_t> &dims, aclDataType dt, void *addr) {
    std::vector<int64_t> strides(dims.size());
    int64_t acc = 1;
    for (size_t i = dims.size(); i-- > 0;) { strides[i] = acc; acc *= dims[i]; }
    return aclCreateTensor(dims.data(), dims.size(), dt, strides.data(), 0,
                           ACL_FORMAT_ND, dims.data(), dims.size(), addr);
}

aclTensor *xT = mkTensor({1, rows, hidden}, ACL_BF16,  xPtr);
aclTensor *wT = mkTensor({nCols, hidden},   ACL_BF16,  wPtr);
aclTensor *gT = mkTensor({128},             ACL_BF16,  gammaPtr);
aclTensor *rT = mkTensor({rows, 128},       ACL_FLOAT, ropePtr);
aclTensor *yT = mkTensor({1, rows, nCols},  ACL_BF16,  yPtr);

uint64_t wsSize = 0;
aclOpExecutor *exec = nullptr;
aclnnStatus st = aclnnQkvPartRmsnormRopeGetWorkspaceSize(
    xT, wT, gT, rT, /*part=*/0, yT, &wsSize, &exec);
// st == 0 后按 wsSize 分配 workspace（可与其它算子复用的独立缓冲）
st = aclnnQkvPartRmsnormRope(wsPtr, wsSize, exec, stream);
aclrtSynchronizeStream(stream);
// 用完销毁 tensor 描述符
aclDestroyTensor(xT); /* ... wT/gT/rT/yT 同理 */
```

编译链接（vendor 包安装后）：

```text
export ASCEND_CUSTOM_OPP_PATH=<vendor_root>
g++ -O2 -std=c++17 app.cpp -o app \
  -I$ASCEND_CUSTOM_OPP_PATH/op_api/include -I$ASCEND_HOME_PATH/include \
  -L$ASCEND_CUSTOM_OPP_PATH/op_api/lib -L$ASCEND_HOME_PATH/lib64 \
  -lcust_opapi -lascendcl -lnnopbase -lopapi -ldl
```

## 失败行为与返回码

所有非法输入都在 kernel launch **之前**被拒（op def 参数校验或 Tiling 合同
校验），输出缓冲不会被触碰，设备状态不受影响；拒绝序列之后的合法调用仍成功。

| 层 | 触发条件 | 实测表现 |
| --- | --- | --- |
| op def / tensor 校验 | dtype 错配（x=FP16、rope=BF16、y=FP32）、非法描述符（rows=0 等） | `GetWorkspaceSize` 返回 `161002`（参数类错误），或 `aclCreateTensor` 直接返回空 |
| Tiling 合同（[design.md §7](design.md#7-shape-合同与守卫)） | part 越界；`x.dim0≠1` 或 rank≠3；hidden 非 256 倍数或 >6144；`weight.dim1≠hidden`；`gamma≠[128]`；rope 行数/列数不符；非 gate `nCols%128≠0`；`heads>8192`；gate `nCols>128`；平台 AIC<24 或 AIV<48 | `GetWorkspaceSize` 返回 `561002`（`GRAPH_FAILED` 上抛） |
| 成功 | — | `ACLNN_SUCCESS (0)` |

看护用例对上述 15 类拒绝场景逐一验证（含「拒绝后 y 不脏写」与设备健康检查）。

## 性能参考

生产形态四分支串行（avg，墙钟）：A3 合计 8.750 ms（Q 5.394 / K 1.534 /
V 1.542 / gate 0.281）；A5 合计 7.317 ms（Q 4.261 / K 1.461 / V 1.420 /
gate 0.175），A5 较 A3 **−16.4%**。完整方法学与设备端数据见
[design.md §9](design.md#9-性能基线)。
