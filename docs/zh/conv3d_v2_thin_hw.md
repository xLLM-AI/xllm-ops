# Ascend910_93 薄空间 Conv3D 改写

## 问题

A3 上 Conv3DV2 的 matmul M 轴取自单帧输出，即 `M = ho * wo`。视频 VAE 的 latent 恰好与
图像场景相反：时间轴很长、单帧空间极小。以 JoyOV2 的
`1x1280x61x6x7, kernel 3x3x3, pad (2,0,0) -> 1x1280x63x4x5` 为例，输出单帧只有
`4*5 = 20` 个像素，导致 basic block 被限制在 `mAL1 = 32`、`nBL1 = 32`，MMA 块只有 32x32。

设备实测 tiling：

```
singleCoreM=20  mAL1=32  nBL1=32  kAL1=34560  kBL1=1440
iterateMNOrder=1(N_FST)  blockDim=24  ->  约 42 TFLOP/s
```

同一算子在 `mAL1/nBL1 = 256` 时可跑到约 290 TFLOP/s。扫 `abL1Mode` 无效：默认的四个模式里
当前选择已经最快，另外两个把 `nBL1` 抬到 160 的模式运行时直接失败（`507015`），
因为整条 K 的权重 tile 约需 11 MB L1。

## 做法

把时间维（以及可选的竖直维）tap 折进输入通道。折完之后卷积核不再跨行，输出的 `(d, h)`
就可以并成一个行轴，`M` 从 20 涨到 `Do * H * Wo = 1890`；`K` 仍是 `Cin * kd * kh * kw`，
除了 `H / Ho` 的行重叠之外 FLOPs 不变。

`kd == 1` 时无需折叠也无拷贝：NCDHW 中 D 与 H 内存相邻，合并只是 view。

不需要 guard 行：帧 f 占行 `[f*H, f*H+H-1]`，其 Ho 个有效输出起始于 `f*H+i (i<Ho)`，
窗口末尾为 `f*H+Ho+kh-2 = f*H+H-1`，仍在帧内。

## 实测收益（host102，Ascend910_9382，BF16）

26 个 profile 形状，计时前逐形状做 fp32 等价校验，同进程交替取中位：

```
实测基线合计          89.3 ms
实际节省              16.0 ms (18.0%)
正确性失败            0 / 26

conv_1280_61_6_7_1280_3_3_3_2_0_0   2633.9 -> 1074.3 us  -59.2%  (10 次, +15.6 ms)
conv_1280_61_4_5_1280_1_1_1         261.1  ->   92.5 us  -64.6%  (4 次, +0.67 ms)
conv_128_61_6_7_1280_3_3_3_2_0_0    331.7  ->  255.3 us  -23.0%
其余 23 个形状                      在噪声内（保持 F.conv3d 原路径）
```

显存方面，每个改写调用峰值增加约 40 MB（折叠输入加一份临时拷贝），该负载约有 13 GB 余量。

## 用法与限制

```python
from conv3d_thin_hw import conv3d_auto
y = conv3d_auto(x, weight, bias=None, stride=1, padding=(2, 0, 0))
```

启用判据为 `ho * wo <= 32`、`Cin >= 128`、合并后行数 `do * ho * wo >= 512`，且空间 padding 为 0；
另有 `kd == kh == kw == 1` 的零拷贝 view 路径。判据之外实测更慢（`ho*wo = 80` 慢 13%、`320` 慢 40%），
而帧数过短时重排成本直接盖过收益（`Cin=128, D=21` 的情形慢 1.9 倍），因此判据是必需的、不是装饰。
仅支持 stride 1；带空间 padding 的形状回退到 `F.conv3d`。

bf16 下结果不逐位一致，因为归约顺序改变；fp32 一致性约 `3e-7`。默认开启前仍需在消费模型里
做端到端质量验证。

测试：`test/python_test/test_conv3d_thin_hw.py`（CPU float32 等价、判据行为、可选 NPU 提速）。
