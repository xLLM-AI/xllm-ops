# DualAffineLayerNorm

对同一个 `x[N,H]` 共享一次行统计和归一化，再输出 `z*gamma1+beta1` 与 `z*gamma2+beta2`。输入和输出为 FP16 或 BF16，内部计算为 FP32。仅支持前向。

- 平台：Ascend910_93（本次验证为 Ascend910_9382 / 48 Vector Core）。
- 范围：`1 <= N <= 4096`、`1 <= H <= 8192`；所有张量为 ND 连续布局，四个仿射输入为 `[H]`，同设备、同 dtype。允许非零 storage offset。
- 属性：`epsilon` 默认 `1e-5`，有效范围 `[1e-7, 1e-2]`。有限输入值域 `abs(x)<=10000`、仿射参数绝对值不超过 8，由调用方保证。
- 两阶段接口：生成 `aclnnDualAffineLayerNormGetWorkspaceSize` 和 `aclnnDualAffineLayerNorm`。显式 GM workspace 为 0。调用方分配两个独立输出并保证指针、ND 描述和存储合法。

## 内核设计

每个 Vector Core 按 `row = core_id; row < N; row += cores` 处理整行，`cores=min(N, vector_core_count)`。每核仅加载一次四个仿射参数。行宽按 16 个元素向上对齐，使半精度缓冲及四个参数的起始位置均满足 32 字节要求。输入和输出使用 `DataCopyPad`，只读写实际 H 个元素，不读写相邻行尾。

先将整行转换到 FP32，然后减去首元素 `origin`。在平移后的数据上求均值、中心化、求平方和，除以 H 并加 epsilon，再归一化。平移不改变数学结果，避免大偏移、小方差输入的相消；常量行和 H=1 的中心化结果严格为零，因此两路结果严格等于各自 beta。

两路仿射共享 FP32 归一化结果。每路依次转换 gamma、乘法、转换 beta、加法，最后舍入为输入类型。不使用半精度统计，也不使用输出作为临时存储。

片上分配按对齐宽度 A 计算：四参数 `8A` 字节、输入队列 `2A`、输出队列 `2A`、三个 FP32 工作缓冲各 `4A`，合计 `24A` 字节；H=8192 时为 192 KiB。归约临时空间复用计算缓冲，不申请 GM 中间张量。队列承担搬运与计算的依赖，编译开启 `--cce-auto-sync=on`，读取归约标量前显式执行 V→S 事件同步。

## 构建

在 xllm_ops 仓库加载 CANN 9.1.0 后，通过既有构建入口选择单算子：

```bash
bash build.sh --op-name dual_affine_layer_norm -c ascend910_93 \
  --build-dir=/absolute/work/build-ops --no-build-transformer --no-build-flash
```

将生成的 `.run` 安装到用户指定目录，并加载该 vendor 的 `bin/set_env.bash`；保留系统 CANN 安装。

## Kernel 直调

`direct/` 从同一内核源文件实例化 FP16、BF16 两个入口，按传入的 N/H/Core 数构造与 ACLNN 相同的 tiling。测试入口需要单独构建，不增加默认产品依赖。

```bash
cmake -S xllm_ops/dual_affine_layer_norm/direct -B /absolute/work/build-direct \
  -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend910_9382 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.1.0
cmake --build /absolute/work/build-direct -j4
```

主仓 `tests/npu/dual_affine_layer_norm/` 提供两阶段 C++ 调用样例、PyTorch 直调绑定和正式回归测试。
