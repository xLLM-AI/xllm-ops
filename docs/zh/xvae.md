<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# XVAE 分块解码算子

[English](../en/xvae.md) | 简体中文

A3（`ascend910_93`，CANN 9.x）使用仓库常规构建和安装流程，8 个 ACLNN 算子随自定义算子包装入同一 vendor。各节点还需配套的 xLLM 调用代码，无需另装 XVAE 扩展。

## 存储与切分

单视频的 NDC1HWC0 物理存储按 BF16 `[T, C/16, H, W, 16]` 描述，沿用原地址。最后一层只用 16 个通道中的 12 个。调用方根据实际行宽生成 INT32 字节偏移表，内核从 tiling 参数读取局部尺寸。

| ACLNN 名称 | 功能及约束 |
| --- | --- |
| XvaeResidualHalo | 可选残差相加、归一化和 SiLU，输出预留一圈或两圈边界的张量、残差和（有残差时）及上下左右边条。 |
| XvaeFillHalo | 将左右边条和含角点的上下边条写入当前帧的预留区域。 |
| XvaeMaskedNorm | 支持 FP32 空间掩码，完成归一化、激活并在头部保留两帧历史。 |
| XvaeConv | 用 FRACTAL_Z_3D 权重和 FP32 偏置执行 3×3×3 卷积，支持 26→24、10→8 和 3→1 帧，每批含两帧历史。其他批长由框架卷积处理。 |
| XvaeResidualAdd | 将同形状的 BF16 张量相加，直接写入目标范围。 |
| XvaeRepeatRows | 含边界的特征图沿高、宽各放大两倍。 |
| XvaePhaseAdd | 将重排后的捷径分支与卷积结果的内部区域相加，时间倍率为 1 或 2。 |
| XvaePackRgb | 将四组 RGB 子像素交织写入 UINT8 `[T, 2H, 2W, 3]`。 |

两种归一化算子都可接收前一批最后两个物理时间平面，首批补零。使用带边界的卷积输入或缓存它的历史之前，须先补齐边界。

241 帧、6×8 网格时，首次空间上采样后，1920×1088 的局部块为 11 或 12 行、15 列，1280×704 为 7 或 8 行、10 列，768×448 为 4 或 5 行、6 列。RGB 打包前的高、宽又各放大了 8 倍。帧分批和回退由框架控制。

在 A3 上进入 `test/python_test`，编译仓库的测试扩展后运行 `python3 -m pytest -q test_xvae_a3.py`。

## Ascend 950PR 的连续布局

CANN 9.1 上的 `ascend950` 构建将以下四个算子装入同一 vendor 包。它们使用连续的 BF16 `[1, C, T, H, W]` 特征，面向单机 2×4 网格的 1920×1088、241 帧视频。每个 rank 部署同一版本。1280×704 与 768×448 走框架通用路径。A3 的八个算子继续使用上文的分块布局。两种芯片共用 `XvaeConv` 和 `XvaePackRgb` 的注册与接口。Host 根据芯片选择分块参数，内核按目标架构编译，无需调用方传入芯片型号。

| ACLNN 接口 | 输入和输出 |
| --- | --- |
| XvaeConv | 无填充的 3×3×3 卷积。权重按 `[3,C/16,3,3,C/16,16,16]` 排列，偏置为 BF16。Head 的 640、1280 通道支持 62→60 帧，Tail 的 160、320 通道支持 10→8 和 3→1 帧。打包前用 `aclnnXvaeConvSupportsDense` 查询具体形状。 |
| XvaeJoinHistory | 按时间拼入前两帧，按需在高度两端拼入两行边界。左右边界由调用方提前交换，历史输入为独立连续的两帧。 |
| XvaeRmsNormSilu | 在 160 或 320 通道上做 RMSNorm，使用 FP32 归约，归一化结果转回 BF16 后做 SiLU。 |
| XvaePackRgb | 将 12 个 272×240 的子像素平面按 INT32 字节偏移表重排并量化为 UINT8 `[T,544,480,3]`。 |

卷积使用 CANN 9.1 的 arch35 Conv3DV2 头文件，构建时校验 528 字节的 tiling 结构。使用仓库根目录的 `bash build.sh --compute-unit=ascend950`。在 `test/python_test` 编译测试扩展后运行 `python3 -m pytest -q test_xvae_a5.py`。卷积和激活的绝对与相对容差均为 0.015625，历史拼接与 RGB 打包要求逐元素相同。
