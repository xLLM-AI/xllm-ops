# MegaMoE

## 产品支持情况

| 产品                                                         |  是否支持   |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR&950DT系列产品</term>                             |    √    |
| <term>Atlas A3系列产品</term>       |    √    |
| <term>Atlas A2系列产品</term> |    √    |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×    |
| <term>Atlas推理系列产品</term>                               |    ×    |
| <term>Atlas训练系列产品</term>                              |    ×    |

## 功能说明

- 算子功能：MegaMoE算子将MoE层的专家FFN的完整计算流程及前后数据通信（即 Dispatch + Linear1 + Activation + Linear2 + Combine）融合为单个算子，实现了通信和计算的掩盖。

- 计算公式：
  - 输入：
    - $\mathbf{X} \in \mathbb{R}^{\text{totalNumTokens} \times \text{hidden}}$：激活矩阵，对应入参 `x`。$\text{totalNumTokens}$ 是全局总 token 数，$\text{hidden}$ 是隐藏层维度。
    - $\mathbf{E} \in \mathbb{Z}^{\text{totalNumTokens} \times \text{topK}}$：token 选择的专家编号矩阵，对应入参 `topkIds`。$\text{topK}$ 是每个 token 选择的专家数量。
    - $\mathbf{G} \in \mathbb{R}^{\text{totalNumTokens} \times \text{topK}}$：token 选择的专家的门控权重矩阵，对应入参 `topkWeights`。
    - $\mathbf{W}_1^{\mathrm{moe}} \in \mathbb{R}^{\text{localMoeExpertNum} \times \text{hidden} \times (2 \text{intermediateHidden})}$：路由 MoE 专家的 Linear1 权重，对应入参 `weight1` 的 MoE 专家部分。
    - $\mathbf{W}_2^{\mathrm{moe}} \in \mathbb{R}^{\text{localMoeExpertNum} \times \text{intermediateHidden} \times \text{hidden}}$：路由 MoE 专家的 Linear2 权重，对应入参 `weight2` 的 MoE 专家部分。
    - $\mathbf{W}_1^{\mathrm{shared}} \in \mathbb{R}^{\text{sharedExpertNumPerRank} \times \text{hidden} \times (2 \text{intermediateHidden})}$：共享专家的 Linear1 权重，对应入参 `sharedWeight1`。
    - $\mathbf{W}_2^{\mathrm{shared}} \in \mathbb{R}^{\text{sharedExpertNumPerRank} \times \text{intermediateHidden} \times \text{hidden}}$：共享专家的 Linear2 权重，对应入参 `sharedWeight2`。
  - 输出：

    - $\mathbf{Y} \in \mathbb{R}^{\text{totalNumTokens} \times \text{hidden}}$：最终输出矩阵，对应出参 `y`。
  - 约定：
    - $⋅$ 表示矩阵乘法，$⊙$ 表示逐元素乘法。
    - $\left \lfloor z\right \rceil$ 表示将 $z$ 四舍五入到最近的整数，$\left \lfloor z\right \rfloor$ 表示将 $z$ 向下取整。
    - $|z|$ 表示取绝对值，$\max(z)$ 表示取最大值。
    - 全体 token 的集合为 $\{ \text{token}_i \mid i \in \{0, 1, \dots, \text{totalNumTokens} - 1\} \}$。
    - $\text{token}_i$ 的 token 表示（即隐藏状态向量）为 $\mathbf{x}_i \in \mathbb{R}^{1 \times \text{hidden}}$，且 $\mathbf{x}_i = \mathbf{X}[i,:]$。
    - $\text{token}_i$ 的专家索引为 $e_{i,k} = \mathbf{E}[i,k],\quad k \in \{0,\dots,\text{topK} - 1\},\quad e_{i,k} \in \{0,\dots,\text{moeExpertNum} - 1\}$。
    - $\mathbb{Z}_4 = \{ x \in \mathbb{Z} \mid -8 \le x \le 7 \}, \quad \mathbb{Z}_8^{\text{sym}} = \{ x \in \mathbb{Z} \mid -127 \le x \le 127 \}, \quad \mathbb{Z}_{32} = \{ x \in \mathbb{Z} \mid -2^{31} \le x \le 2^{31}-1 \}$。其中 $\mathbb{Z}_8^{\text{sym}}$ 的上标 $\text{sym}$ 表示对称量化值域区间：其值域关于 $-127$ 与 $127$ 对称取整，与标准 INT8 的 $[-128, 127]$ 值域不同，故以 $\text{sym}$ 上标区分。
    - 张量切片操作采用Python风格的 `start:stop:step` 表示法，例如$[0::2, :]$ 代表取偶数行、$[1::2, :]$ 代表取奇数行。
    - $\mathrm{bitcast}_{T}(\mathbf{Z})$ 表示二进制重解释操作，将张量$\mathbf{Z}$的底层二进制数据按目标类型 $T$ 重新解释。
  - <span id="activation-formulas">激活函数公式：</span>
    - 记 Linear1 输出拆分后的 gate 分支为 $\mathbf{G}$，up 分支为 $\mathbf{U}$，激活输出为 $\mathbf{A}$。下文将由 `activation` 和 `activation_params` 共同确定的具体激活计算统称为 Activation。Sigmoid 函数和 SiLU 函数定义为：
      $$
      \sigma(z)=\frac{1}{1+e^{-z}}, \qquad
      \operatorname{SiLU}(z)=z\cdot\sigma(z)=\frac{z}{1+e^{-z}}.
      $$
      记截断值为 $c$；未启用截断（未配置或配置为 $0$）时，数学上取 $c=+\infty$。定义
      $\mathbf{G}_c=\min(\mathbf{G},c)$，$\mathbf{U}_c=\operatorname{clip}(\mathbf{U},-c,c)$。
    - `swiglu`：
      $$
      \mathbf{A}=\operatorname{SwiGLU}(\mathbf{G},\mathbf{U})
      =\operatorname{Swish}_1(\mathbf{G}_c)\odot\mathbf{U}_c
      =\operatorname{SiLU}(\mathbf{G}_c)\odot\mathbf{U}_c.
      $$
    - `swiglustep`：
      $$
      \mathbf{A}=\operatorname{SwiGLUStep}(\mathbf{G},\mathbf{U})=\min\!\left(\operatorname{SiLU}(\mathbf{G}),c\right)\odot\mathbf{U}_c.
      $$
    - `swigluoai`：
      $$
      \mathbf{A}=\operatorname{SwiGLUOAI}(\mathbf{G},\mathbf{U})=\mathbf{G}_c\odot\sigma(\alpha\mathbf{G}_c)\odot(\mathbf{U}_c+\beta).
      $$
    - `situglu`：
      $$
      \mathbf{A}=\operatorname{SiTUGLU}(\mathbf{G},\mathbf{U})=\beta\tanh\!\left(\frac{\mathbf{G}}{\beta}\right)\odot\sigma(\mathbf{G})\odot L(\mathbf{U};\beta_{\mathrm{linear}}),
      $$
      其中
      $$
      L(\mathbf{U};\beta_{\mathrm{linear}})=
      \begin{cases}
      \mathbf{U}, & \text{未配置 linear\_beta},\\
      \beta_{\mathrm{linear}}\tanh\!\left(\dfrac{\mathbf{U}}{\beta_{\mathrm{linear}}}\right),
      & \text{已配置 linear\_beta}.
      \end{cases}
      $$
    - `gelu`：逐元素激活，不做gate/up拆分，直接作用于Linear1的完整输出 $\mathbf{Z}$，也不受截断值 $c$ 影响。采用tanh近似：
      $$
      \mathbf{A}=\operatorname{GELU}(\mathbf{Z})
      =\frac{1}{2}\mathbf{Z}\left(1+\tanh\!\left(\sqrt{\tfrac{2}{\pi}}\left(\mathbf{Z}+0.044715\,\mathbf{Z}^{3}\right)\right)\right)
      =\mathbf{Z}\odot\sigma\!\left(\sqrt{\tfrac{8}{\pi}}\left(\mathbf{Z}+0.044715\,\mathbf{Z}^{3}\right)\right).
      $$
      其中 $\mathbf{Z}$ 为 Linear1 的完整输出。`weight1` 的 Linear1 输出宽度恒为 2 × `intermediateHidden`，与 `activation` 无关：门控激活把它按 gate、up 各分一半，激活输出宽度为 `intermediateHidden`；`gelu` 不拆分、整段参与激活，激活输出宽度即 2 × `intermediateHidden`。因此本文其余位置出现的「$W_1$ 沿列方向分为两半」「激活输出维度 $N/2$」，以及用 `intermediateHidden` 表示激活输出宽度、`weight2` 输入维、`weightScales2` 末维的表述，均以门控激活为前提，`activation` = "gelu" 时相应位置为 2 × `intermediateHidden`；而 2 × `intermediateHidden` 形式的 `weight1` 侧表述对两种激活同时适用。
- 计算过程

    各产品支持的**Linear计算时**的激活矩阵A和权重矩阵W的数据类型如下：

    | 场景名    |  A |  W   |
    | --- | :---:  | :---:        |
    | A16W16   | BFLOAT16     |BFLOAT16        |
    | A8W8-INT | INT8   | INT8         |
    | A8W8-FP  | FLOAT8_E4M3FN、FLOAT8_E5M2 |FLOAT8_E4M3FN、FLOAT8_E5M2 |
    | A8W4-INT | INT8        | INT4            |
    | A8W4-FP | FLOAT8_E4M3FN        | FLOAT4_E2M1          |
    | A4W4-FP | FLOAT4_E2M1        | FLOAT4_E2M1            |

    - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：不支持上表中A8W8-FP场景。
    - <term>Ascend 950PR&950DT系列产品</term>：不支持上表中A8W8-INT、A8W4-INT场景。
    - <term>Ascend 950PR&950DT系列产品</term>的dispatch阶段有三条路径：`dispatchQuantMode` = 4时，按下文各量化场景的描述由算子内部对BF16的`x`做MX逐组量化；`dispatchQuantMode` = 0且`dispatchQuantOutDtype`为23、24或296时为预量化直通，`x`已经是量化后的数据、缩放因子由`scales`入参给出，算子跳过下文第一阶段的量化步骤，直接用`x`与`scales`参与后续矩阵乘；`dispatchQuantMode` = 0、`x`为BF16且`dispatchQuantOutDtype`保持默认值DT_UNDEFINED时为A16W16非量化直通，算子全程不做量化与反量化，`scales`、`weightScales1`、`weightScales2`均传入空指针。其余阶段与下文一致。
    - <term>Ascend 950PR&950DT系列产品</term>：MoE专家与共享专家可以采用不同的权重类型与量化类型，共享专家的量化输出类型由`sharedExpertQuantOutDtype`指定，未显式配置时与`dispatchQuantOutDtype`一致。

    <details>
    <summary> A16W16 非量化场景</summary>

    - **EP Dispatch**

        在 Dispatch 阶段，每个 $\text{token}_i$ 将其token表示 $\mathbf{x}_i$ 发送给专家 $e_{i,0}, e_{i,1}, \dots, e_{i,\text{topK}-1}$。即对于每个 $k$，专家 $e_{i,k}$ 接收一份 $\mathbf{x}_i$。

        记 $I_e = \{\, i \mid \exists k,\ \mathbf{E}[i,k]=e \,\}$ 为所有被分派给专家 $e$ 的 token 索引集合，集合 $I_e$ 的大小 $N_e = |I_e|$ 即为专家 $e$ 需要处理的 token 总数，则有 $\mathbf{X}_e \in \mathbb{R}^{N_e \times \text{hidden}}$ 是由所有满足 $i \in I_e$ 的token表示 $\mathbf{x}_i$ **按任意固定顺序行堆叠**而成的矩阵，该矩阵即为专家 $e$ 经过 Dispatch 后收到的全部 token 表示。

        对于每个 $\text{token}_i$ 及其选中的第 $k$ 个专家 $e_{i,k}$，存在唯一的行索引 $\operatorname{row}(i,k) \in \{0,\dots,N_{e_{i,k}}-1\}$，使得 $\mathbf{X}_{e_{i,k}}[\operatorname{row}(i,k), :] = \mathbf{x}_i$。该映射记录了 $\mathbf{x}_i$ 在专家 $e_{i,k}$ 的输入矩阵 $\mathbf{X}_{e_{i,k}}$ 中的位置。

    - **Expert Compute**

        在 MoE 层中，每个专家本质上是一个独立的前馈网络（FFN），采用由 `activation` 指定的门控激活结构以提升表达能力。整个计算过程分为如下三个子步骤。

        **1. Linear1 投影**

        Linear1 投影是专家网络的第一层线性变换，同时产生 **gate 部分** 和 **up 部分** 所需的预激活值。其计算公式为
        $$
        \mathbf{H}_e = \mathbf{X}_e \cdot \mathbf{W}_1[e]
        \quad\bigl(\in \mathbb{R}^{N_e \times 2\cdot\text{intermediateHidden}}\bigr)
        $$
        **2. 激活**

        将 $\mathbf{H}_e$ 沿列维度拆分为 gate 分支 $\mathbf{G}_e$ 和 up 分支 $\mathbf{U}_e$，根据 `activation` 计算中间激活表示 $\mathbf{A}_e$；各可选激活类型的计算方式参见[激活函数公式](#activation-formulas)。

        **3. Linear2 投影**

        Linear2 投影作为第二层线性变换，将中间激活表示 $\mathbf{A}_e$ 从高维空间投影回原始的隐藏维度 $\text{hidden}$，使专家输出能够与残差连接等后续操作兼容。
        $$
        \mathbf{Y}_e = \mathbf{A}_e \cdot \mathbf{W}_2[e]
        \quad\bigl(\in \mathbb{R}^{N_e \times \text{hidden}}\bigr)
        $$

        经过以上计算，专家 $e$ 的每一行输出对应其批次中的一个 token。对于 $\text{token}_i$，它在专家 $e_{i,k}$ 中的输出行即为 $\mathbf{Y}_{e_{i,k}}\bigl[\operatorname{row}(i,k),\,:\bigr]$。
    - **Token Combine**

        Combine 负责收集所有专家计算出的输出向量，按照每个 token 原先分配到的专家权重进行加权求和，最终为每个 token 生成一个融合后的输出。利用之前记录的位置索引 $\operatorname{row}(i,k)$，从专家 $e_{i,k}$ 的输出矩阵中收回属于 $\text{token}_i$ 的行，并与门控权重相乘后求和：

        $$
        \mathbf{y}_i = \sum_{k=0}^{\text{topK} - 1} w_k \;\cdot\;
        \mathbf{Y}_{e_{i,k}}\!\bigl[\,\operatorname{row}(i,k),\,:\,\bigr]
        \qquad\bigl(\in \mathbb{R}^{1 \times \text{hidden}}\bigr)
        $$

        其中 $w_k = \mathbf{G}[i,k]$ 为 $\text{token}_i$ 对专家 $e_{i,k}$ 的门控权重。

        所有 token 的输出按输入顺序堆叠为最终输出 $\mathbf{Y} \in \mathbb{R}^{\text{totalNumTokens} \times \text{hidden}}$。
    </details>

    <details>
    <summary> A8W8-INT 量化场景</summary>

    - **输入**
        - $\mathbf{S}^{W1} \in \mathbb{R}^{\text{moeExpertNum} \times (2\times \text{intermediateHidden})}$：Linear1 权重矩阵的逐通道缩放因子，对应入参 `weightScales1`。
        - $\mathbf{S}^{W2} \in \mathbb{R}^{\text{moeExpertNum} \times \text{hidden}}$：Linear2 权重矩阵的逐通道缩放因子，对应入参 `weightScales2`。

    - **EP Dispatch**

        在 Dispatch 通信之前，首先将原始 BF16 激活矩阵 $\mathbf{X}$ 量化为 INT8。对每个 $\text{token}_i$，计算其逐 token 缩放因子：
        $$
        s^{X}_i = \frac{\max(|\mathbf{X}[i,:]|)}{127} \in \mathbb{R}
        $$
        然后量化得到 INT8 表示：
        $$
        \mathbf{q}_i = \left\lfloor \frac{\mathbf{X}[i,:]}{s^{X}_i} \right\rceil \quad \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{1 \times \text{hidden}}
        $$

        在 Dispatch 通信阶段，每个 $\text{token}_i$ 将其量化后的向量 $\mathbf{q}_i$ 和缩放因子 $s^{X}_i$ 发送给专家 $e_{i,0}, e_{i,1}, \dots, e_{i,\text{topK}-1}$（$e_{i,k} = \mathbf{E}[i,k]$）。

        记 $I_e = \{\, i \mid \exists k,\ \mathbf{E}[i,k]=e \,\}$ 为所有被分派给专家 $e$ 的 token 索引集合，集合 $I_e$ 的大小 $N_e = |I_e|$ 即为专家 $e$ 需要处理的 token 总数。则有 $\mathbf{Q}_e \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{N_e \times \text{hidden}}$ 是由所有满足 $i \in I_e$ 的 $\mathbf{q}_i$ **按任意固定顺序行堆叠**而成的矩阵，该矩阵即为专家 $e$ 经过 Dispatch 后收到的全部 token 表示；同理，对应的专家 $e$ 收到的缩放因子向量记为 $\mathbf{s}^{X}_e \in \mathbb{R}^{N_e}$，其元素由所有满足 $i \in I_e$ 的 $s^{X}_i$ 按与 $\mathbf{Q}_e$ 相同的行顺序堆叠而成。

        对于每个 $\text{token}_i$ 及其选中的第 $k$ 个专家 $e_{i,k}$，存在唯一的行索引 $\operatorname{row}(i,k) \in \{0,\dots,N_{e_{i,k}}-1\}$，使得 $\mathbf{Q}_{e_{i,k}}[\operatorname{row}(i,k), :] = \mathbf{q}_i$。该映射记录了 $\mathbf{q}_i$ 在专家 $e_{i,k}$ 的输入矩阵中的位置。

    - **Expert Compute**

        在 MoE 层中，每个专家本质上是一个独立的前馈网络（FFN），采用由 `activation` 指定的门控激活结构以提升表达能力。在A8W8场景下，两个线性层都使用 INT8 输入和 INT8 权重进行矩阵乘，得到 INT32 中间结果并反量化。具体分为三个子步骤。

        **1. Linear1 投影（INT8 矩阵乘 + 反量化）**

        Linear1 投影是专家网络的第一层线性变换，同时产生 **gate 部分** 和 **up 部分** 所需的预激活值。计算时执行 INT8 矩阵乘法，得到 INT32 计算结果：
        $$
        \mathbf{C}_e^{\text{int32}} = \mathbf{Q}_e \cdot \mathbf{W}_1[e]^{\text{int8}} \quad \in \mathbb{Z}_{32}^{N_e \times 2\cdot\text{intermediateHidden}}
        $$
        然后反量化为预激活值 $\mathbf{H}_e$：
        $$
        \mathbf{H}_e = \left( \mathbf{C}_e^{\text{int32}} \odot \mathbf{s}^{W1}_e \right) \odot \mathbf{s}^{X}_e \quad \in \mathbb{R}^{N_e \times 2\cdot\text{intermediateHidden}}
        $$

        **2. 激活**

        将 $\mathbf{H}_e$ 沿列维度拆分为 gate 分支 $\mathbf{G}_e$ 和 up 分支 $\mathbf{U}_e$，根据 `activation` 计算中间激活表示 $\mathbf{A}_e$；各可选激活类型的计算方式参见[激活函数公式](#activation-formulas)。

        **3. Linear2 投影（量化 + INT8 矩阵乘 + 反量化）**

        Linear2 投影作为第二层线性变换，将中间激活表示 $\mathbf{A}_e$ 从高维空间投影回原始的隐藏维度 $\text{hidden}$，使专家输出能够与残差连接等后续操作兼容。
        在 A8W8 场景下，需要将激活值量化为 INT8，因此先对 $\mathbf{A}_e$ 的每一行（每个 token）计算缩放因子：
        $$
        s^{A_e}_i = \frac{\max(|\mathbf{A}_e[i,:]|)}{127}, \quad i=0,\dots,N_e-1
        $$
        得到专家 $e$ 在 Linear2 计算时的激活缩放因子 $\mathbf{s}^{A_e}_e \in \mathbb{R}^{N_e}$。然后量化：
        $$
        \mathbf{A}_e^{\text{int8}}[i,:] = \left\lfloor \frac{\mathbf{A}_e[i,:]}{s^{A_e}_i} \right\rceil \quad \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{N_e \times \text{intermediateHidden}}
        $$
        再执行 INT8 矩阵乘法并反量化：
        $$
        \mathbf{D}_e^{\text{int32}} = \mathbf{A}_e^{\text{int8}} \cdot \mathbf{W}_2[e]^{\text{int8}} \quad \in \mathbb{Z}_{32}^{N_e \times \text{hidden}}
        $$
        $$
        \mathbf{Y}_e = \left( \mathbf{D}_e^{\text{int32}} \odot \mathbf{s}^{W2}_e \right) \odot \mathbf{s}^{A_e}_e \quad \in \mathbb{R}^{N_e \times \text{hidden}}
        $$

        经过以上计算，专家 $e$ 的每一行输出对应其批次中的一个 token。对于 $\text{token}_i$，它在专家 $e_{i,k}$ 中的输出行即为 $\mathbf{Y}_{e_{i,k}}\bigl[\operatorname{row}(i,k),\,:\bigr]$。

    - **Token Combine**

        Combine 负责收集所有专家计算出的输出向量，按照每个 token 原先分配到的专家权重进行加权求和，最终为每个 token 生成一个融合后的输出。利用之前记录的位置索引 $\operatorname{row}(i,k)$，从专家 $e_{i,k}$ 的输出矩阵中收回属于 $\text{token}_i$ 的行，并与门控权重相乘后求和：
        $$
        \mathbf{y}_i = \sum_{k=0}^{\text{topK} - 1} w_k \;\cdot\; \mathbf{Y}_{e_{i,k}}\!\bigl[\,\operatorname{row}(i,k),\,:\,\bigr] \quad \in \mathbb{R}^{1 \times \text{hidden}}
        $$
        其中 $w_k = \mathbf{G}[i,k]$ 为 $\text{token}_i$ 对专家 $e_{i,k}$ 的门控权重。

        所有 token 的输出按输入顺序堆叠为最终输出 $\mathbf{Y} \in \mathbb{R}^{\text{totalNumTokens} \times \text{hidden}}$。

    </details>

    <details>
    <summary> A8W4-INT 量化场景</summary>

    - **输入**
        - $\mathbf{S}^{W1} \in \mathbb{R}^{\text{moeExpertNum} \times (2\times \text{intermediateHidden})}$：Linear1 权重矩阵的逐通道缩放因子，对应入参 `weightScales1`。
        - $\mathbf{S}^{W2} \in \mathbb{R}^{\text{moeExpertNum} \times \text{hidden}}$：Linear2 权重矩阵的逐通道缩放因子，对应入参 `weightScales2`。
        - $\mathbf{B}_1 \in \mathbb{R}^{\text{moeExpertNum} \times (2\times \text{intermediateHidden})}$：Linear1 的偏置矩阵，由 INT4 量化过程离线生成，对应入参 `bias1`。
        - $\mathbf{B}_2 \in \mathbb{R}^{\text{moeExpertNum} \times \text{hidden}}$：Linear2 的偏置矩阵，由 INT4 量化过程离线生成，对应入参 `bias2`。

    - **EP Dispatch**

        在 Dispatch 通信之前，首先将原始 BF16 激活矩阵 $\mathbf{X}$ 量化为 INT8。对每个 $\text{token}_i$，计算其逐 token 缩放因子：
        $$
        s^{X}_i = \frac{\max(|\mathbf{X}[i,:]|)}{127} \in \mathbb{R}
        $$
        然后量化得到 INT8 表示：
        $$
        \mathbf{q}_i = \left\lfloor \frac{\mathbf{X}[i,:]}{s^{X}_i} \right\rceil \quad \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{1 \times \text{hidden}}
        $$

        在 Dispatch 通信阶段，每个 $\text{token}_i$ 将其量化后的向量 $\mathbf{q}_i$ 和缩放因子 $s^{X}_i$ 发送给专家 $e_{i,0}, e_{i,1}, \dots, e_{i,\text{topK}-1}$

        记 $I_e = \{\, i \mid \exists k,\ \mathbf{E}[i,k]=e \,\}$ 为所有被分派给专家 $e$ 的 token 索引集合，集合 $I_e$ 的大小 $N_e = |I_e|$ 即为专家 $e$ 需要处理的 token 总数。则有 $\mathbf{Q}_e \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{N_e \times \text{hidden}}$ 是由所有满足 $i \in I_e$ 的 $\mathbf{q}_i$ **按任意固定顺序行堆叠**而成的矩阵，该矩阵即为专家 $e$ 经过 Dispatch 后收到的全部 token 表示；同理，对应的专家 $e$ 收到的缩放因子向量记为 $\mathbf{s}^{X}_e \in \mathbb{R}^{N_e}$，其元素由所有满足 $i \in I_e$ 的 $s^{X}_i$ 按与 $\mathbf{Q}_e$ 相同的行顺序堆叠而成。

        对于每个 $\text{token}_i$ 及其选中的第 $k$ 个专家 $e_{i,k}$，存在唯一的行索引 $\operatorname{row}(i,k) \in \{0,\dots,N_{e_{i,k}}-1\}$，使得 $\mathbf{Q}_{e_{i,k}}[\operatorname{row}(i,k), :] = \mathbf{q}_i$。该映射记录了 $\mathbf{q}_i$ 在专家 $e_{i,k}$ 的输入矩阵中的位置。

    - **Expert Compute**

        在 MoE 层中，每个专家本质上是一个独立的前馈网络（FFN），采用由 `activation` 指定的门控激活结构以提升表达能力。在A8W4-INT场景下，两个线性层都采用MSD（Mixed-precision Split-activation Decomposition，混合精度激活拆分分解）方案进行矩阵乘，通过将 INT8 值拆为高4位和低4位两个有符号 INT4，使得 INT8×INT4 的矩阵乘可分解为两个 INT4×INT4 的矩阵乘，从而利用硬件的 INT4 矩阵乘加速。该方案的数学原理和实现逻辑可参阅[GroupedMatmul W4A8量化与MSD方案](https://atomgit.com/cann/ops-transformer/wiki/GMM--GroupedMatmul%E9%87%8F%E5%8C%96%E6%9E%81%E8%87%B4%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96-%E6%8E%A8%E7%90%86%E6%8F%90%E5%8D%87%E7%99%BE%E5%88%86%E4%B9%8B%E4%B8%89%E5%8D%81)。

        **1. 生成精度补偿的偏置矩阵（离线生成，在算子外完成，并作为算子输入）**

        MSD 方案的核心是将量化后的 INT8 激活值二进制重解释地拆分为两个 INT4 分量。由于低位 INT4 分量按 $(\mathbf{X}^{\text{int8}} \mathbin{\&} 0x0F) - 8$ 定义，其数值范围被映射到 $[-8, 7]$，这相当于在原始无符号低 4 位（0~15）的基础上减去了 8。当将高、低位的 INT4 分别与权重矩阵做矩阵乘并合并时，该偏移会引入一个常数项，需要在最终结果中予以补偿。

        记原始 INT8 激活矩阵为 $\mathbf{X}^{\text{int8}}$，拆分后的高位和低位 INT4 激活矩阵分别为 $\mathbf{X}_1^{\text{int4}}$ 和 $\mathbf{X}_2^{\text{int4}}$，权重矩阵为 $\mathbf{W}$。恢复关系为：

        $$
        \mathbf{X}^{\text{int8}} = 16 \times \mathbf{X}_1^{\text{int4}} + (\mathbf{X}_2^{\text{int4}} + 8 \cdot \mathbf{1}_{\text{mat}})
        $$

        其中 $\mathbf{1}_{\text{mat}}$ 为与 $\mathbf{X}_2^{\text{int4}}$ 形状相同的全 1 矩阵，用于逐元素加 8。令 $\mathbf{1}$ 为形状与输入特征维度一致的全 1 列向量，则矩阵乘展开为：

        $$
        \mathbf{X}^{\text{int8}} \cdot \mathbf{W} = 16 \cdot (\mathbf{X}_1^{\text{int4}} \cdot \mathbf{W}) + (\mathbf{X}_2^{\text{int4}} \cdot \mathbf{W}) + 8 \cdot (\mathbf{1}^\top \cdot \mathbf{W})
        $$

        这里 $\mathbf{1}^\top \cdot \mathbf{W}$ 表示对权重矩阵 $\mathbf{W}$ 的每一列求和，其结果为一个行向量（形状与输出维度相同）。在具体实现中，该行向量会被广播到批次维度，加到所有 token 的输出上。可见，若只计算前两项，会缺失一个正数项。为了精确恢复结果，需预先计算补偿偏置：

        $$
        \text{bias} = 8 \cdot (\mathbf{1}^\top \cdot \mathbf{W}),
        $$

        $\mathbf{B}_1$ 和 $\mathbf{B}_2$ 均按此法，分别使用对应的全 1 列向量（维度分别为 $\text{hidden}$ 和 $\text{intermediateHidden}$）与各自的权重矩阵相乘，得到形状匹配的偏置行向量。这些偏置在离线阶段计算完成后传入算子，在合并高低位结果时直接参与加法，从而消除偏移引入的误差。

        **2. Linear1 投影（INT4 × INT4 矩阵乘 + 反量化）**

        Linear1 投影是专家网络的第一层线性变换，同时产生 **gate 部分** 和 **up 部分** 所需的预激活值。

        **(1) 激活重解释为INT4**

        将 INT8 激活张量 $\mathbf{Q}_e^{\text{int8}} \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{N_e \times \text{hidden}}$ 二进制重解释为两个 INT4 交替拼接的视图：

        $$
        \mathbf{Q}_e^{\text{int4}} = \mathrm{bitcast}_{\mathbb{Z}_4^{2N_e \times \text{hidden}}} \left( \mathbf{Q}_e^{\text{int8}} \right) \in \mathbb{Z}_4^{2N_e \times \text{hidden}}
        $$

        其中高位和低位分量直接由 $\mathbf{Q}_e^{\text{int4}}$ 的偶数行和奇数行给出：

        $$
        \mathbf{Q}_e^{\text{high}} = \mathbf{Q}_e^{\text{int4}}[0::2, :] \in \mathbb{Z}_4^{N_e \times \text{hidden}}, \quad
        \mathbf{Q}_e^{\text{low}} = \mathbf{Q}_e^{\text{int4}}[1::2, :] \in \mathbb{Z}_4^{N_e \times \text{hidden}}
        $$

        它们在数值上可以由原 INT8 经如下计算得到：

        $$
        \mathbf{Q}_e^{\text{high}} = \left\lfloor \frac{\mathbf{Q}_e^{\text{int8}}}{16} \right\rfloor, \quad
        \mathbf{Q}_e^{\text{low}} = (\mathbf{Q}_e^{\text{int8}} \mathbin{\&} 0x0F) - 8
        $$

        恢复关系为 $\mathbf{Q}_e^{\text{int8}} = 16\mathbf{Q}_e^{\text{high}} + (\mathbf{Q}_e^{\text{low}} + 8)$。由于 $\mathrm{bitcast}$ 仅改变类型视图，$\mathbf{Q}_e^{\text{int4}}$ 与 $\mathbf{Q}_e^{\text{int8}}$ 共享底层物理内存，无需任何数据重排或拷贝。

        **(2) INT4 × INT4 矩阵乘与权重反量化**

        将重解释后的 INT4 激活视图 $\mathbf{Q}_e^{\text{int4}} \in \mathbb{Z}_4^{2N_e \times \text{hidden}}$ 与权重矩阵 $\mathbf{W}_1[e] \in \mathbb{R}^{\text{hidden} \times 2\cdot\text{intermediateHidden}}$ 执行矩阵乘，并应用权重缩放因子 $\mathbf{s}^{W1}_e$ 进行反量化，得到结果：

        $$
        \mathbf{C}_e = \bigl( \mathbf{Q}_e^{\text{int4}} \cdot \mathbf{W}_1[e] \bigr) \odot \mathbf{s}^{W1}_e
        \;\in\; \mathbb{R}^{2N_e \times 2\cdot\text{intermediateHidden}}
        $$

        将结果按偶数行和奇数行分别记为如下的矩阵视图，它们即对应于$\mathbf{Q}_e^{\text{high}}$和$\mathbf{Q}_e^{\text{low}}$的计算结果：

        $$
        \mathbf{C}_e^{\text{high}} = \mathbf{C}_e[0::2, :] \in \mathbb{R}^{N_e \times 2\cdot\text{intermediateHidden}}, \qquad
        \mathbf{C}_e^{\text{low}}  = \mathbf{C}_e[1::2, :] \in \mathbb{R}^{N_e \times 2\cdot\text{intermediateHidden}}
        $$

        **(3) 精度补偿与激活反量化**

        利用偏置 $\mathbf{B}_1[e]$ 和激活缩放因子 $\mathbf{s}^{X}_e$（行向量）分别进行精度补偿和激活反量化，最终预激活值为：

        $$
        \mathbf{H}_e = \Bigl( 16 \cdot \mathbf{C}_e^{\text{high}} + \mathbf{C}_e^{\text{low}} + \mathbf{B}_1[e] \Bigr) \odot \mathbf{s}^{X}_e \quad\in \mathbb{R}^{N_e \times 2\cdot\text{intermediateHidden}}
        $$

        其中 $\odot \mathbf{s}^{X}_e$ 表示将矩阵的每一行乘以 $\mathbf{s}^{X}_e$ 中对应的标量。

        **3. 激活**

        将 $\mathbf{H}_e$ 沿列维度拆分为 gate 分支 $\mathbf{G}_e$ 和 up 分支 $\mathbf{U}_e$，根据 `activation` 计算中间激活表示 $\mathbf{A}_e$；各可选激活类型的计算方式参见[激活函数公式](#activation-formulas)。

        **4. Linear2 投影（量化 + INT4 × INT4 矩阵乘 + 反量化）**

        Linear2 投影作为第二层线性变换，将中间激活表示 $\mathbf{A}_e$ 从高维空间投影回原始的隐藏维度 $\text{hidden}$，使专家输出能够与残差连接等后续操作兼容。
        在 A8W4 场景下，首先将激活值量化为 INT8，再通过二进制重解释为两个 INT4 的拼接视图，以一次矩阵乘完成计算，过程如下。

        **(1) 激活量化**

        对 $\mathbf{A}_e$ 的每一行计算缩放因子并量化至 INT8：
        $$
        s^{A_e}_i = \frac{\max(|\mathbf{A}_e[i,:]|)}{127}, \quad i=0,\dots,N_e-1
        $$
        得到专家 $e$ 在 Linear2 计算时的激活缩放因子 $\mathbf{s}^{A_e}_e \in \mathbb{R}^{N_e}$，并计算量化结果：
        $$
        \mathbf{A}_e^{\text{int8}}[i,:] = \left\lfloor \frac{\mathbf{A}_e[i,:]}{s^{A_e}_i} \right\rceil \quad \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{N_e \times \text{intermediateHidden}}
        $$

        **(2) 激活重解释为 INT4**

        将 INT8 激活张量 $\mathbf{A}_e^{\text{int8}} \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{N_e \times \text{intermediateHidden}}$ 二进制重解释为两个 INT4 交替拼接的视图：

        $$
        \mathbf{A}_e^{\text{int4}} = \mathrm{bitcast}_{\mathbb{Z}_4^{2N_e \times \text{intermediateHidden}}} \left( \mathbf{A}_e^{\text{int8}} \right) \in \mathbb{Z}_4^{2N_e \times \text{intermediateHidden}}
        $$

        其中高位和低位分量直接由 $\mathbf{A}_e^{\text{int4}}$ 的偶数行和奇数行给出：

        $$
        \mathbf{A}_e^{\text{high}} = \mathbf{A}_e^{\text{int4}}[0::2, :] \in \mathbb{Z}_4^{N_e \times \text{intermediateHidden}}, \quad
        \mathbf{A}_e^{\text{low}} = \mathbf{A}_e^{\text{int4}}[1::2, :] \in \mathbb{Z}_4^{N_e \times \text{intermediateHidden}}
        $$

        它们在数值上可以由原 INT8 经如下计算得到：

        $$
        \mathbf{A}_e^{\text{high}} = \left\lfloor \frac{\mathbf{A}_e^{\text{int8}}}{16} \right\rfloor, \quad
        \mathbf{A}_e^{\text{low}} = (\mathbf{A}_e^{\text{int8}} \mathbin{\&} 0x0F) - 8
        $$

        恢复关系为 $\mathbf{A}_e^{\text{int8}} = 16\mathbf{A}_e^{\text{high}} + (\mathbf{A}_e^{\text{low}} + 8)$。由于 $\mathrm{bitcast}$ 仅改变类型视图，$\mathbf{A}_e^{\text{int4}}$ 与 $\mathbf{A}_e^{\text{int8}}$ 共享底层物理内存，无需任何数据重排或拷贝。

        **(3) INT4 × INT4 矩阵乘与权重反量化**

        将重解释后的 INT4 激活视图 $\mathbf{A}_e^{\text{int4}} \in \mathbb{Z}_4^{2N_e \times \text{intermediateHidden}}$ 与权重矩阵 $\mathbf{W}_2[e] \in \mathbb{R}^{\text{intermediateHidden} \times \text{hidden}}$ 执行矩阵乘，并应用权重缩放因子 $\mathbf{s}^{W2}_e$ 进行反量化，得到结果：

        $$
        \mathbf{D}_e = \bigl( \mathbf{A}_e^{\text{int4}} \cdot \mathbf{W}_2[e] \bigr) \odot \mathbf{s}^{W2}_e
        \;\in\; \mathbb{R}^{2N_e \times \text{hidden}}
        $$

        将结果按偶数行和奇数行分别记为如下的矩阵视图，它们即对应于 $\mathbf{A}_e^{\text{high}}$ 和 $\mathbf{A}_e^{\text{low}}$ 的计算结果：

        $$
        \mathbf{D}_e^{\text{high}} = \mathbf{D}_e[0::2, :] \in \mathbb{R}^{N_e \times \text{hidden}}, \qquad
        \mathbf{D}_e^{\text{low}}  = \mathbf{D}_e[1::2, :] \in \mathbb{R}^{N_e \times \text{hidden}}
        $$

        **(4) 精度补偿与激活反量化**

        利用偏置 $\mathbf{B}_2[e]$ 和激活缩放因子 $\mathbf{s}^{A_e}_e$（行向量）分别进行精度补偿和激活反量化，最终输出为：

        $$
        \mathbf{Y}_e = \Bigl( 16 \cdot \mathbf{D}_e^{\text{high}} + \mathbf{D}_e^{\text{low}} + \mathbf{B}_2[e] \Bigr) \odot \mathbf{s}^{A_e}_e
        \quad\in \mathbb{R}^{N_e \times \text{hidden}}
        $$

        其中 $\odot \mathbf{s}^{A_e}_e$ 表示将矩阵的每一行乘以 $\mathbf{s}^{A_e}_e$ 中对应的标量。

        经过以上计算，专家 $e$ 的每一行输出对应其批次中的一个 token。对于 $\text{token}_i$，它在专家 $e_{i,k}$ 中的输出行即为 $\mathbf{Y}_{e_{i,k}}\bigl[\operatorname{row}(i,k),\,:\bigr]$。

    - **Token Combine**

        Combine 负责收集所有专家计算出的输出向量，按照每个 token 原先分配到的专家权重进行加权求和，最终为每个 token 生成一个融合后的输出。利用之前记录的位置索引 $\operatorname{row}(i,k)$，从专家 $e_{i,k}$ 的输出矩阵中收回属于 $\text{token}_i$ 的行，并与门控权重相乘后求和：
        $$
        \mathbf{y}_i = \sum_{k=0}^{\text{topK} - 1} w_k \;\cdot\; \mathbf{Y}_{e_{i,k}}\!\bigl[\,\operatorname{row}(i,k),\,:\,\bigr]
        \qquad\bigl(\in \mathbb{R}^{1 \times \text{hidden}}\bigr)
        $$
        其中 $w_k = \mathbf{G}[i,k]$ 为 $\text{token}_i$ 对专家 $e_{i,k}$ 的门控权重。

        所有 token 的输出按输入顺序堆叠为最终输出 $\mathbf{Y} \in \mathbb{R}^{\text{totalNumTokens} \times \text{hidden}}$。

    </details>

    <details>
    <summary> A8W8-FP 量化场景</summary>

    第一阶段对输入 Token 按专家分组收集后做 MXFP8 量化，生成各专家的量化输入与缩放因子：

    $$
    \hat{X}_e,\ S_{X,e} = \mathrm{Q}_{\text{MX}}\!\left(X[\mathcal{T}_e]\right), \quad e = 0, 1, \ldots, E_{\text{local}}-1
    $$

    说明：根据 `topkIds` 将 Token 按专家排序收集，$\mathcal{T}_e$ 为分配到专家 $e$ 的 Token 索引集合，$E_{\text{local}}$ 表示本 Rank 的路由 MoE 专家数。$X[\mathcal{T}_e]$ 为专家 $e$ 对应的输入子矩阵，其行数由该专家本次实际接收的 Token 数决定。$\mathrm{Q}_{\text{MX}}$ 表示 MX 逐组量化（group size = 32），对每组 32 个元素提取共享指数后量化为 FP8 目标类型（FLOAT8_E5M2 或 FLOAT8_E4M3FN），同时输出 FLOAT8_E8M0 缩放因子。量化后的数据将作为 GMM1 的输入。

    第二阶段对每个专家执行 GMM1 矩阵乘法（将 $W_1$ 沿列方向分为两半分别计算）、Activation 和 MX 量化：

    $$
    G_e = \mathrm{DQ}_{\text{MX}}(\hat{X}_e, S_{X,e}) \cdot \mathrm{DQ}_{\text{MX}}(W_{1,e}^{(G)}, S_{1,e}^{(G)}), \quad U_e = \mathrm{DQ}_{\text{MX}}(\hat{X}_e, S_{X,e}) \cdot \mathrm{DQ}_{\text{MX}}(W_{1,e}^{(U)}, S_{1,e}^{(U)})
    $$

    $$
    A_e = \operatorname{Activation}(G_e,U_e)
    $$

    $$
    \hat{A}_e,\ S_{A,e} = \mathrm{Q}_{\text{MX}}(A_e)
    $$

    说明：将 $W_1$ 的前 $N/2$ 列 $W_{1,e}^{(G)}$ 和后 $N/2$ 列 $W_{1,e}^{(U)}$ 分别与 MX 反量化后的输入做矩阵乘法，得到 gate 分支 $G_e$ 和 up 分支 $U_e$。具体激活函数的计算方式参见[激活函数公式](#activation-formulas)，其输出维度为 $N/2$。随后对激活输出做 MX 量化，量化类型与 Dispatch 阶段的量化类型一致，即同为 `FLOAT8_E5M2` 或同为 `FLOAT8_E4M3FN`，得到 GMM2 的量化输入 $\hat{A}_e$。

    第三阶段对每个专家执行 GMM2 矩阵乘法，并将结果按目标 Rank 分发：

    $$
    O_e = \mathrm{DQ}_{\text{MX}}(\hat{A}_e, S_{A,e}) \cdot \mathrm{DQ}_{\text{MX}}(W_{2,e}, S_{2,e})
    $$

    说明：将量化后的激活输出与第二组权重 $W_2$ 做 MX 反量化后的矩阵乘法，将 $N/2$ 维中间表示映射回 $H$ 维隐藏空间，得到每个专家的输出 $O_e$。计算完成后通过 RDMA peermem 将结果按目标 Rank 的专家偏移地址写入远端，实现跨 Rank 聚合。

    当启用共享专家（`sharedExpertNumPerRank` > 0）时，共享专家在每张卡上对本卡全部 token 本地执行与路由专家相同的 GMM1 + Activation + GMM2 计算，使用 `sharedWeight1`、`sharedWeight2`、`sharedWeightScales1`、`sharedWeightScales2`，无需参与 Dispatch 通信。各共享专家的输出记为 $O^{\mathrm{shared}}_s$，$s \in \{0, \dots, \text{sharedExpertNumPerRank} - 1\}$。

    第四阶段对所有 Token 按路由权重加权求和，并叠加共享专家输出，恢复为与输入相同形状的输出：

    $$
    Y[i] = \sum_{k=0}^{K-1} W[i,\, k] \cdot O[\pi(i,\, k)] + \sum_{s=0}^{\text{sharedExpertNumPerRank}-1} O^{\mathrm{shared}}_s[i]
    $$

    说明：对每个 Token $i$，根据排序后的路由索引 $\pi(i,k)$ 从聚合后的专家结果中取出对应行，按 `topkWeights` 中的权重逐元素加权累加，再直接加上各共享专家对当前 token 的输出，得到最终输出 $Y$。未启用共享专家时，共享专家求和项为零。`topkIds` 中取 -1 的位置不参与上式求和；某个 Token 的 topK 个位置全为 -1 时，该 Token 的输出为全 0，且不叠加共享专家输出（-1 的支持范围详见约束说明）。

    其中，$X$ 表示参数 `x`，$W$ 表示参数 `topkWeights`，$W_1$ 表示参数 `weight1`，$W_2$ 表示参数 `weight2`，$Y$ 表示参数 `y`，$E_{\text{local}}$ 表示 `localMoeExpertNum = moeExpertNum / epWorldSize`（每个 Rank 的路由 MoE 专家数），$K$ 表示 `topkIds` 的第二维度。

    局部变量说明：
    - $\mathcal{T}_e$：被路由到专家 $e$ 的 Token 索引集合，由 `topkIds` 排序后确定。
    - $m_e=|\mathcal{T}_e|$：专家 $e$ 本次实际接收的 Token 数，不同专家的 $m_e$ 可以不同。
    - $\hat{X}_e,\ S_{X,e}$：专家 $e$ 的量化输入及其 MX 缩放因子，第一阶段中间结果。
    - $W_{1,e}^{(G)}$、$W_{1,e}^{(U)}$：$W_1$ 对应专家 $e$ 的前 $N/2$ 列和后 $N/2$ 列子矩阵，由 `weight1` 按 gate 分支和 up 分支拆分推导。
    - $S_{1,e}^{(G)}$、$S_{1,e}^{(U)}$：$W_{1,e}^{(G)}$ 和 $W_{1,e}^{(U)}$ 对应的 MX 缩放因子，从 `weightScales1` 按维度截取。
    - $S_{2,e}$：$W_{2,e}$ 对应的 MX 缩放因子，来自参数 `weightScales2`。
    - $G_e,\ U_e$：GMM1 的 gate 分支和 up 分支输出，中间结果。
    - $A_e$：激活输出，维度 $m_e \times N/2$，中间结果。
    - $\hat{A}_e,\ S_{A,e}$：量化后的激活输出及其 MX 缩放因子，中间结果。
    - $O_e$：GMM2 的专家级输出，维度 $m_e \times H$，中间结果。
    - $\pi(i, k)$：Token $i$ 的第 $k$ 个 top-k 专家在展开排序后的行索引，由路由排序确定。
    - $\mathrm{Q}_{\text{MX}}(\cdot)$：MX 逐组量化操作，block size = 32，输出 FP8 数据和 E8M0 缩放因子。
    - $\mathrm{DQ}_{\text{MX}}(\cdot)$：MX 逐组反量化操作，在 matmul 内部隐式执行。
    </details>

    <details>
    <summary> A8W4-FP 量化场景</summary>

    第一阶段（Token 选择、量化与 Dispatch）：

    对本 rank 的输入 Token $X \in \mathbb{R}^{B\times H}$，根据 `topkIds` 得到每个专家 $e$ 对应的 Token 下标集合 $T_e$，并将选中的 BF16 Token 按 32 个元素一组量化为 MXFP8 E4M3：

    $$
    \hat{X}_e,\;S_{X,e}
    = \mathrm{Q}_{\mathrm{MX}}\!\left(X[T_e]\right),
    $$

    其中，$\hat{X}_e$ 的数据类型为 `FLOAT8_E4M3FN`，$S_{X,e}$ 的数据类型为 `FLOAT8_E8M0`。随后将量化后的 Token 及其缩放因子发送到专家所在 rank。

    路由 MoE 专家的第一层和第二层权重 $W_{1,e}$、$W_{2,e}$ 均为 MXFP4 E2M1 数据，缩放因子为 E8M0，$e$ 的范围为 $[0,\text{localMoeExpertNum})$。共享专家权重单独由 `sharedWeight1`、`sharedWeight2` 提供，其第一维为 `sharedExpertNumPerRank`。A8W4 kernel 在矩阵乘 Prologue 中处理 FP4 权重，送入矩阵乘的逻辑数据流为 FP8 激活乘 FP4 权重。

    第二阶段（GMM1、Activation 与再次量化）：

    对专家 $e$ 收到的 Token，第一层分组矩阵乘和激活函数计算为：

    $$
    G_e = \mathrm{DQ}_{\mathrm{MX}}\!\left(\hat{X}_e,S_{X,e}\right)
          \cdot \mathrm{DQ}_{\mathrm{MX}}\!\left(W_{1,e}^{(G)},S_{1,e}^{(G)}\right),
    $$

    $$
    U_e = \mathrm{DQ}_{\mathrm{MX}}\!\left(\hat{X}_e,S_{X,e}\right)
          \cdot \mathrm{DQ}_{\mathrm{MX}}\!\left(W_{1,e}^{(U)},S_{1,e}^{(U)}\right),
    $$

    $$
    A_e = \operatorname{Activation}(G_e,U_e).
    $$

    具体激活函数的计算方式参见[激活函数公式](#activation-formulas)。其输出继续按 32 个元素一组量化为 MXFP8 E4M3，与 Dispatch 阶段的量化类型一致，均为 `FLOAT8_E4M3FN`，供第二层矩阵乘使用：

    $$
    \hat{A}_e,\;S_{A,e}
    = \mathrm{Q}_{\mathrm{MX}}\!\left(A_e\right).
    $$

    第三阶段（GMM2）：

    第二层矩阵乘仍为 A8W4，即 FP8 E4M3 激活乘 FP4 E2M1 权重：

    $$
    O_e = \mathrm{DQ}_{\mathrm{MX}}\!\left(\hat{A}_e,S_{A,e}\right)
          \cdot \mathrm{DQ}_{\mathrm{MX}}\!\left(W_{2,e},S_{2,e}\right).
    $$

    当启用共享专家（`sharedExpertNumPerRank` > 0）时，共享专家在每张卡上对本卡全部 token 本地执行与路由专家相同的 GMM1 + Activation + GMM2 计算，使用 `sharedWeight1`、`sharedWeight2`、`sharedWeightScales1`、`sharedWeightScales2`，无需参与 Dispatch 通信。各共享专家的输出记为 $O^{\mathrm{shared}}_s$，$s \in \{0, \dots, \text{sharedExpertNumPerRank} - 1\}$。

    第四阶段（Combine 与加权合并）：

    将各专家输出送回原 rank，并根据 `topkWeights` 做加权合并，并叠加共享专家输出：

    $$
    Y[i] = \sum_{k=0}^{K-1} W[i,k] \cdot O[\pi(i,k)] + \sum_{s=0}^{\text{sharedExpertNumPerRank}-1} O^{\mathrm{shared}}_s[i],
    $$

    未启用共享专家时，共享专家求和项为零。`topkIds` 中取 -1 的位置不参与上式求和；某个 Token 的 topK 个位置全为 -1 时，该 Token 的输出为全 0，且不叠加共享专家输出（-1 的支持范围详见约束说明）。最终输出 $Y$ 的数据类型为 BF16。A8W4-FP 的主要数据类型流为：`BF16 -> MXFP8 E4M3 -> A8W4 GMM1 -> MXFP8 E4M3 -> A8W4 GMM2 -> BF16`。
    </details>

    <details>
    <summary> A4W4-FP 量化场景</summary>

    第一阶段（Token 选择、量化与 Dispatch）：

    对每个专家 $e$ 对应的 Token 集合 $T_e$，将选中的 BF16 Token 按 32 个元素一组量化为 MXFP4 E2M1：

    $$
    \hat{X}_e,\;S_{X,e}
    = \mathrm{Q}_{\mathrm{MX}}\!\left(X[T_e]\right),
    $$

    其中，$\hat{X}_e$ 的数据类型为 `FLOAT4_E2M1`，$S_{X,e}$ 的数据类型为 `FLOAT8_E8M0`。路由 MoE 专家的第一层和第二层权重 $W_{1,e}$、$W_{2,e}$ 均为 MXFP4 E2M1，$e$ 的范围为 $[0,\text{localMoeExpertNum})$；共享专家权重的第一维为 `sharedExpertNumPerRank`。权重缩放因子为 E8M0。

    第二阶段（A4W4 GMM1、Activation 与激活后量化）：

    第一层分组矩阵乘为 A4W4：

    $$
    G_e = \mathrm{DQ}_{\mathrm{MX}}\!\left(\hat{X}_e,S_{X,e}\right)
          \cdot \mathrm{DQ}_{\mathrm{MX}}\!\left(W_{1,e}^{(G)},S_{1,e}^{(G)}\right),
    $$

    $$
    U_e = \mathrm{DQ}_{\mathrm{MX}}\!\left(\hat{X}_e,S_{X,e}\right)
          \cdot \mathrm{DQ}_{\mathrm{MX}}\!\left(W_{1,e}^{(U)},S_{1,e}^{(U)}\right),
    $$

    $$
    A_e = \operatorname{Activation}(G_e,U_e).
    $$

    具体激活函数的计算方式参见[激活函数公式](#activation-formulas)。A4W4-FP 场景下，第一层矩阵乘后的激活结果按 32 个连续元素一组量化为 MXFP8 E4M3，缩放因子为 E8M0，并作为第二层矩阵乘的输入。该设计用于避免两层矩阵乘均采用 A4W4 带来较大的精度损失：

    $$
    \hat{A}_e,\;S_{A,e}
    = \mathrm{Q}_{\mathrm{MX}}\!\left(A_e\right).
    $$

    第三阶段（A8W4 GMM2）：

    由于激活输出量化后为 FP8 E4M3，而第二层权重仍为 FP4 E2M1，因此第二层矩阵乘实际为 A8W4，而不是 A4W4：

    $$
    O_e = \mathrm{DQ}_{\mathrm{MX}}\!\left(\hat{A}_e,S_{A,e}\right)
          \cdot \mathrm{DQ}_{\mathrm{MX}}\!\left(W_{2,e},S_{2,e}\right).
    $$

    当启用共享专家（`sharedExpertNumPerRank` > 0）时，共享专家在每张卡上对本卡全部 token 本地执行与路由专家相同的 GMM1 + Activation + GMM2 计算，使用 `sharedWeight1`、`sharedWeight2`、`sharedWeightScales1`、`sharedWeightScales2`，无需参与 Dispatch 通信。各共享专家的输出记为 $O^{\mathrm{shared}}_s$，$s \in \{0, \dots, \text{sharedExpertNumPerRank} - 1\}$。

    第四阶段（Combine 与加权合并）：

    $$
    Y[i] = \sum_{k=0}^{K-1} W[i,k] \cdot O[\pi(i,k)] + \sum_{s=0}^{\text{sharedExpertNumPerRank}-1} O^{\mathrm{shared}}_s[i],
    $$

    未启用共享专家时，共享专家求和项为零。`topkIds` 中取 -1 的位置不参与上式求和；某个 Token 的 topK 个位置全为 -1 时，该 Token 的输出为全 0，且不叠加共享专家输出（-1 的支持范围详见约束说明）。最终输出 $Y$ 的数据类型为 BF16。A4W4-FP 的完整数据类型流为：`BF16 -> MXFP4 E2M1 -> A4W4 GMM1 -> MXFP8 E4M3 -> A8W4 GMM2 -> BF16`。其中所有 MX 缩放因子的类型均为 `FLOAT8_E8M0`，量化粒度均为 32 个连续元素。
    </details>

## 参数说明

<table style="undefined;table-layout: fixed; width: 1392px"> <colgroup>
 <col style="width: 120px">
 <col style="width: 120px">
 <col style="width: 160px">
 <col style="width: 150px">
 <col style="width: 80px">
 </colgroup>
 <thead>
  <tr>
   <th>参数名</th>
   <th>输入/输出/属性</th>
   <th>描述</th>
   <th>数据类型</th>
   <th>数据格式</th>
  </tr>
 </thead>
 <tbody>
  <tr>
   <td>context</td>
   <td>输入</td>
   <td>本卡通信域信息数据。</td>
   <td>INT32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>x</td>
   <td>输入</td>
   <td>MoE层输入的token隐藏状态。shape为(BS, H)，H为逻辑隐藏维，与weight1的最后一维一致。除预量化直通场景外，x的数据类型必须为BF16，量化（若有）由算子内部完成；预量化直通场景（dispatchQuantMode为0且dispatchQuantOutDtype为FLOAT8_E5M2、FLOAT8_E4M3FN或FLOAT4_E2M1）下算子内部不做量化，此时x的数据类型必须与dispatchQuantOutDtype指定的逻辑类型一致，并且必须同时传入scales。各产品支持的数据类型详见约束说明。</td>
   <td>BF16、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>topkIds</td>
   <td>输入</td>
   <td>专家索引矩阵，表示每个token选择的topK个专家。元素取值范围为[0, moeExpertNum)，且同一token选择的topK个专家不能重复。</td>
   <td>INT32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>topkWeights</td>
   <td>输入</td>
   <td>表示MoE模型的专家门控网络为当前输入Token选出的topK个专家所对应的门控权重系数。</td>
   <td>FP32、BF16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>weight1</td>
   <td>输入</td>
   <td>MoE专家网络第一线性层的权重矩阵（包括门控与上投影），用于将输入映射至中间维度，输出供给激活函数。路由 MoE 专家数为 <code>localMoeExpertNum</code>。</td>
   <td>BF16、INT8、INT4、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1</td>
   <td>ND、FRACTAL_NZ、FORMAT_FRACTAL_NZ_C0_32</td>
  </tr>
  <tr>
   <td>weight2</td>
   <td>输入</td>
   <td>MoE专家网络第二线性层的权重矩阵，负责将激活后的中间特征投影回隐藏维度。数据类型与weight1一致。路由 MoE 专家数为 <code>localMoeExpertNum</code>。</td>
   <td>BF16、INT8、INT4、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1</td>
   <td>ND、FRACTAL_NZ、FORMAT_FRACTAL_NZ_C0_32</td>
  </tr>
  <tr>
   <td>weightScales1</td>
   <td>可选输入</td>
   <td>MoE专家网络第一线性层的权重矩阵的量化缩放因子。MXFP量化场景下必须输入。</td>
   <td>FLOAT8_E8M0、UINT64</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>weightScales2</td>
   <td>可选输入</td>
   <td>MoE专家网络第二线性层的权重矩阵的量化缩放因子。MXFP量化场景下必须输入。</td>
   <td>FLOAT8_E8M0、UINT64</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>bias1</td>
   <td>可选输入</td>
   <td>MoE专家网络第一线性层的偏置，仅于A8W4-INT量化场景下需要该参数，用于精度补偿。</td>
   <td>FP32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>bias2</td>
   <td>可选输入</td>
   <td>MoE专家网络第二线性层的偏置，仅于A8W4-INT量化场景下需要该参数，用于精度补偿。</td>
   <td>FP32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>xActiveMask</td>
   <td>可选输入</td>
   <td>表示token是否参与通信。</td>
   <td>INT8</td>
    <td>ND</td>
  </tr>
  <tr>
   <td>scales</td>
   <td>可选输入</td>
   <td>x的反量化缩放因子，给出x各量化组对应的缩放值。预量化直通场景（dispatchQuantMode为0且dispatchQuantOutDtype为FLOAT8_E5M2、FLOAT8_E4M3FN或FLOAT4_E2M1）下必选，shape为(BS, CeilDiv(H, 32))，数据类型必须为FLOAT8_E8M0；其余场景必须传入空指针。各产品支持情况详见约束说明。</td>
   <td>FLOAT8_E8M0、FLOAT32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>sharedWeight1</td>
   <td>可选输入</td>
   <td>共享专家网络第一线性层的权重矩阵（包括门控与上投影），用于将输入映射至中间维度，输出供给激活函数。数据类型可以与MoE专家第一线性层权重weight1不同，支持MoE专家与共享专家采用不同的权重类型与量化类型（如MoE专家W8配共享专家W4、MoE专家W4配共享专家W8）；sharedWeight1与sharedWeight2的数据类型必须一致。</td>
   <td>BF16、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1</td>
   <td>ND、FRACTAL_NZ、FORMAT_FRACTAL_NZ_C0_32</td>
  </tr>
  <tr>
   <td>sharedWeight2</td>
   <td>可选输入</td>
   <td>共享专家网络第二线性层的权重矩阵，负责将激活后的中间特征投影回隐藏维度。数据类型可以与MoE专家第二线性层权重weight2不同，取值要求同sharedWeight1。</td>
   <td>BF16、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1</td>
   <td>ND、FRACTAL_NZ、FORMAT_FRACTAL_NZ_C0_32</td>
  </tr>
  <tr>
   <td>sharedWeightScales1</td>
   <td>可选输入</td>
   <td>共享专家网络第一线性层的权重矩阵的量化缩放因子。</td>
   <td>FLOAT8_E8M0</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>sharedWeightScales2</td>
   <td>可选输入</td>
   <td>共享专家网络第二线性层的权重矩阵的量化缩放因子。</td>
   <td>FLOAT8_E8M0</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>sharedBias1</td>
   <td>可选输入</td>
   <td>共享专家网络第一线性层的偏置，暂不支持。</td>
   <td>FP32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>sharedBias2</td>
   <td>可选输入</td>
   <td>共享专家网络第二线性层的偏置，暂不支持。</td>
   <td>FP32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>moeExpertNum</td>
   <td>属性</td>
   <td>MoE模型的总专家数量。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>epWorldSize</td>
   <td>属性</td>
   <td>专家并行通信域大小。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>cclBufferSize</td>
   <td>属性</td>
   <td>CCL通信缓冲区大小。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>maxRecvTokenNum</td>
   <td>可选属性</td>
   <td>每个Rank最大可接收Token数。默认值为0。该值为0时，会按最大值bs*epWorldSize*min(topK,localMoeExpertNum)预留内存大小；不为0时，将按照输入值大小预留内存，该场景下需用户保证填入值大于等于每个rank最大可接收的Token数。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>dispatchQuantMode</td>
   <td>可选属性</td>
   <td>dispatch通信时量化模式。0表示算子内部不做dispatch量化，2表示INT8 pertoken量化，4表示算子内部执行MX逐组量化。默认值为0。各产品支持的取值、对应的计算场景以及取值0的具体含义详见约束说明。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>dispatchQuantOutDtype</td>
   <td>可选属性</td>
   <td>dispatch量化后输出的数据类型。支持1（INT8）、23（FLOAT8_E5M2）、24（FLOAT8_E4M3FN）、296（FLOAT4_E2M1）。默认值为DT_UNDEFINED。dispatchQuantMode为4时该属性表示算子内量化的输出类型；预量化直通场景（dispatchQuantMode为0且该属性为23、24或296）下表示预量化x的逻辑类型，此时必须与x的实际数据类型一致。各产品实际支持的取值范围、以及A16W16非量化场景（dispatchQuantMode为0且x为BF16）下对该属性的要求详见约束说明。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>sharedExpertQuantOutDtype</td>
   <td>可选属性</td>
   <td>共享专家输入的量化数据类型。默认值为DT_UNDEFINED，表示与dispatchQuantOutDtype保持一致；显式配置时支持23（FLOAT8_E5M2）、24（FLOAT8_E4M3FN）、296（FLOAT4_E2M1）、27（BFLOAT16），用于共享专家与MoE专家采用不同量化配置的场景，其中27（BFLOAT16）对应A16W16场景、与保持默认值等效。预量化直通（dispatchQuantMode为0且dispatchQuantOutDtype为23、24或296）场景下只能取DT_UNDEFINED或与dispatchQuantOutDtype相同。各产品实际支持的取值范围详见约束说明。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>combineQuantMode</td>
   <td>可选属性</td>
   <td>combine通信时的量化模式。0表示非量化，3表示MXFP float8_e5m2类型，4表示MXFP float8_e4m3类型, 默认值为0。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>commAlg</td>
   <td>可选属性</td>
   <td>预留参数，保持默认值即可。默认值为""。</td>
   <td>STRING</td>
   <td></td>
  </tr>
  <tr>
   <td>numMaxTokensPerRank</td>
   <td>可选属性</td>
   <td>每张卡上的token数量。当每个rank的numTokens不同时，为最大的numTokens大小。默认值为0。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>activation</td>
   <td>可选属性</td>
   <td>激活函数类型。默认值为"swiglu"。可选值为"swiglu"、"swiglustep"、"swigluoai"、"situglu"和"gelu"。其中"gelu"仅<term>Ascend 950PR&950DT系列产品</term>支持，各产品支持的取值详见约束说明。</td>
   <td>STRING</td>
   <td></td>
  </tr>
  <tr>
   <td>activation_params</td>
   <td>可选属性</td>
   <td>激活函数参数列表，默认值为[]。参数顺序和数量由activation决定："swiglu"和"swiglustep"支持[]或[clamp]；"swigluoai"支持[]或[clamp, alpha, beta]；"situglu"支持[]、[beta]或[beta, linear_beta]；"gelu"不支持配置截断值，必须传入长度为1且元素为float最大值的列表（仅作占位，不参与截断计算），不支持空列表。使用空列表时，clamp默认为float最大值，alpha默认为1.702，swigluoai的beta默认为1.0。clamp需≥0且不能为NaN；alpha和swigluoai的beta需为有限值；situglu实际使用的beta以及显式配置的linear_beta均需为大于0的有限值。各产品对"situglu"参数列表的支持差异详见约束说明。</td>
   <td>LIST_FLOAT</td>
   <td></td>
  </tr>
  <tr>
   <td>activationOutDtype</td>
   <td>可选属性</td>
   <td>激活函数输出的数据类型。默认值为DT_UNDEFINED。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>transposeWeight1</td>
   <td>可选属性</td>
   <td>weight1是否转置。默认值为false。</td>
   <td>BOOL</td>
   <td></td>
  </tr>
  <tr>
   <td>transposeWeight2</td>
   <td>可选属性</td>
   <td>weight2是否转置。默认值为false。</td>
   <td>BOOL</td>
   <td></td>
  </tr>
  <tr>
   <td>weight1Interleave</td>
   <td>可选属性</td>
   <td>weight1交错参数。预留参数，默认值为0。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>topoType</td>
   <td>可选属性</td>
   <td>通信拓扑类型，由通信域上下文自动推导。0表示MTE拓扑，1表示URMA跨超拓扑，2表示域内URMA、域间RoCE的混合拓扑。默认值为0。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>rankNumPerServer</td>
   <td>可选属性</td>
   <td>每个通信域的rank数量，按EP通信域内的rank序号等宽连续划分，不按物理server推断。默认值为2。该属性在部分产品的部分通信拓扑下不生效，详见约束说明。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>topkWeightsType</td>
   <td>可选属性</td>
   <td>topkWeights前移开关。0表示关闭，1表示开启（将topkWeights随token数据一起在dispatch阶段提前发送至目标rank，减少combine阶段通信量）。默认值为0。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>combineCommMode</td>
   <td>可选属性</td>
   <td>combine阶段通信去重开关。0表示关闭，1表示开启（同一token在本卡命中的多个专家，其combine结果先在本卡合并为一行再发回源卡，combine阶段通信量从组内行数降为1）。取值支持0、1或2：1为MTE拓扑下的卡内去重，2为Layered拓扑（topoType = 1或2）下的Server内归约及域间二级回传，两者按拓扑分流、不可互换。Atlas A3系列产品开启后算子内部仍有能力校验与收益门控（不可行配置报错或自动回退、低收益形状静默回退，详见约束说明）；<term>Ascend 950PR&950DT系列产品</term>是否开启完全由调用方按形状决定，算子内部不做收益裁决。开启会改变通信记录布局，所有Rank必须配置相同取值。默认值为0。各产品与通信拓扑对该开关的支持范围详见约束说明。</td>
   <td>INT64</td>
   <td></td>
  </tr>
  <tr>
   <td>y</td>
   <td>输出</td>
   <td>计算输出结果。shape为(BS, H)，与x的shape一致。数据类型详见约束说明。</td>
   <td>BF16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>expertTokenNums</td>
   <td>输出</td>
   <td>本卡每个专家实际收到的token数量。</td>
   <td>INT32</td>
   <td>ND</td>
  </tr>
 </tbody>
</table>

## 约束说明

- **预留和非对外参数说明**：
  - 参数表格中的部分参数、部分数据类型暂未对外提供，为预留或内部实现使用。接口参数的介绍及其约束在接口文档[MegaMoE算子接口文档](docs/torchapi_mega_moe.md)中详细说明。

- **参数一致性约束**：
  - 调用算子过程中使用的`moeExpertNum`、`maxRecvTokenNum`、`dispatchQuantMode`、`dispatchQuantOutDtype`、`numMaxTokensPerRank`、`topkWeightsType`、`combineCommMode`等参数取值，所有卡需保持一致，网络中不同层中也需保持一致。其中`topkWeightsType`、`combineCommMode`与`dispatchQuantOutDtype`决定通信记录的布局与通信buffer大小，跨卡取值不一致会导致读写错位。
  - <term>Atlas A3系列产品</term>开启combine阶段通信去重（`combineCommMode` = 1）时，要求所有卡的`BS`完全一致；`BS`不一致（即使均不小于1024）会因各卡通信chunk轮次或尾chunk布局步长不一致导致算子挂起或结果错位。各卡`BS`不一致的部署需在上层补齐后再调用。

- **通信域约束**：
  - 所有卡的`epWorldSize`、`cclBufferSize`参数取值需保持一致。
  - 通信域各节点的驱动版本应当相同。
  - <term>Ascend 950PR&950DT系列产品</term>：必须为MegaMoE配置专用通信域，不得与其他涉及通信的算子共享该通信域。
  - <term>Ascend 950PR&950DT系列产品</term>：Torch接口通过`get_symm_buffer_for_mega_moe`自动计算并申请`cclBufferSize`，同时覆盖通信窗口与算子中间计算数据区，用户无需自行计算或设置；框架workspace仅保留系统空间、不再承载业务数据。`numMaxTokensPerRank`、`intermediateHidden`、`dispatchQuantOutDtype`、`combineCommMode`均会影响所需容量，直接调用aclnn接口自行设置时取值不足，算子在tiling阶段直接报错并给出所需的最小字节数，不做静默截断。

- **组网约束**：
  - <term>Atlas A2系列产品</term>：多机通信域要求交换机组网，不支持双机直连组网。
  - <term>Atlas A3系列产品</term>：多机通信域要求在一个超节点内，不支持双机直连组网和跨超节点组网。
  - <term>Ascend 950PR&950DT系列产品</term>：`topoType` = 0、1时仅使用UB Memory通信协议；`topoType` = 2（URMA与RoCE混合拓扑）下UB域内使用UB Memory通信协议、UB域之间使用RoCE。
  - <term>Ascend 950PR&950DT系列产品</term>：`topoType` = 2（URMA与RoCE混合拓扑）要求算子包构建时配套的算子编程开发工具包与通信基础库版本均不低于9.3.0，Layered拓扑（`topoType` = 1或2）整体要求均不低于9.2.0。低于该版本的算子包不包含对应拓扑的执行分支，此时tiling阶段不会拦截、kernel不执行任何计算，`y`与`expertTokenNums`不会被写入，算子也不会主动报错或回退；使用这两类拓扑前请先确认算子包的配套组件版本。

- **参数约束**：
  - **<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>**：
    - `256 ≤ intermediateHidden ≤ 4096`，且 `intermediateHidden % 128 == 0`。
    - 场景配套矩阵：

      | 场景 | x | weight1 | weight2 | weightScales1 | weightScales2 | bias1 | bias2 | y | dispatchQuantMode | dispatchQuantOutDtype |
      | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
      | A16W16 | BF16 | BF16 | BF16 | – | – | – | – | BF16 | 0 | – |
      | A8W8-INT | BF16 | INT8 | INT8 | UINT64 | UINT64 | – | – | BF16 | 2 | 1（INT8） |
      | A8W4-INT | BF16 | INT4(INT32) | INT4(INT32) | UINT64 | UINT64 | FP32 | FP32 | BF16 | 2 | 1（INT8） |

    - `dispatchQuantMode`仅支持0和2，0对应A16W16场景（算子内部不做dispatch量化），2对应A8W8-INT、A8W4-INT场景（INT8 pertoken量化）。`dispatchQuantMode`与`dispatchQuantOutDtype`的取值由`weight1`的数据类型唯一确定，取值不匹配时算子在tiling阶段报错：`weight1`为INT4或INT8时分别取2与1（INT8）；`weight1`为BF16或FLOAT16时分别取0与`weight1`相同的数据类型。`dispatchQuantOutDtype`传DT_UNDEFINED时不做该校验，各场景的对应取值见上表。
    - `scales`为预留输入，当前必须传入空指针。
    - `activation`为"situglu"时，`activation_params`支持[]、[beta]或[beta, linear_beta]；使用空列表时`beta`默认为1.0且`linear_beta`不启用。
    - **<term>Atlas A2系列产品</term>**：不支持combine阶段通信去重，`combineCommMode`必须保持默认值0。
    - **<term>Atlas A3系列产品</term>**：combine阶段通信去重仅`A8W4-INT`场景支持，`combineCommMode`取值为0或1，其余场景必须保持默认值0（取值1时算子在tiling阶段报错）。
      - `combineCommMode` = 1时实际开启需同时满足能力约束与收益门控：`maxRecvTokenNum`不满足单轮接收约束（手动配置过小）时算子自动回退（不开启去重）并打日志说明原因；通信buffer不满足去重最小窗口需求时算子报错并给出建议值；收益门控不达标（小batch等低收益形状）时静默回退并打一条decision日志，不报错。
      - 能力约束：`maxRecvTokenNum` ≥ min(`BS`, 1024) × `epWorldSize` × min(`topK`, `localMoeExpertNum`)（保持缺省值0时由接口自动计算的取值恰好满足；不满足时自动回退）；通信buffer需满足去重布局的最小窗口需求，通过`get_symm_buffer_for_mega_moe`申请时（`combineCommMode` = 1）会自动按该需求计算，手动配置不满足时算子报错并给出建议值。
      - 开启去重时要求所有卡的`BS`完全一致；`BS`不一致（即使均不小于1024）会因各卡通信chunk轮次或尾chunk布局步长不一致导致算子挂起或结果错位。
      - `combineCommMode` = 1时，同一token在同一张卡上命中的多个专家输出改为在该卡按FP32加权累加后合并为一行再发送：与关闭态相比，除跨专家累加顺序外，加权位置与中间舍入次数也发生变化（关闭态：各专家输出先量化为BF16再乘以topk权重；开启态：FP32全程加权累加、末端一次舍入），因此即使`num_topk` = 1结果也可能不同；`y`与`combineCommMode` = 0不逐位相同属正常差异，且开启态通常更接近参考值；需要与关闭态逐位一致时请使用`combineCommMode` = 0。
      - 适用场景：`topK`较大、同一token命中同卡多个专家的比例较高、性能瓶颈在通信的形状，开启后收益明显；小batch等低收益形状由收益门控自动回退（不开启去重），无需调用方逐形状判断，门控边界附近的边缘形状建议实测后再决定。
      - 每个 rank 支持 0～2 个本地共享专家。未传共享权重时仅计算路由专家。启用共享专家时，`combineCommMode` 必须为 0。共享专家对本 rank 的全部 token 执行 FFN，无需跨卡 Dispatch。结果直接累加到路由专家输出，不乘路由权重。`xActiveMask` 仅筛选路由 token。
      - 共享专家权重与量化参数按下表配套。UINT64 scale 用于矩阵乘反量化。仅当两层共享权重均为 INT4 时，必须通过 `sharedBias1` 和 `sharedBias2` 分别传入两层的 FLOAT32 W4A8 量化补偿，定义与路由专家相同。

        | 路由专家权重 | 共享 W1 / W2 | W1 / W2 格式 | 共享量化参数 |
        | --- | --- | --- | --- |
        | BF16 | BF16 / BF16 | ND / ND | 不传 scale 或 bias |
        | INT8 或 INT4 | INT8 / INT8 | NZ / NZ | 两层均传 UINT64 scale，不传 bias |
        | INT8 或 INT4 | INT4 / INT4 | NZ / NZ | 两层均传 UINT64 scale 和 FLOAT32 量化补偿 |
        | INT8 | INT8 / BF16 | NZ / ND | 仅传 UINT64 `sharedWeightScales1` |

      - 单次调用中，各共享专家的 W1 须具有相同的数据类型和格式，W2 也须满足该要求。每层的权重列表及该层所需的 scale、bias 列表均与共享专家一一对应。
      - 所有共享专家的 FFN 中间维度 `I_s` 必须相同。`I_s` 与路由专家的中间维度 `I_r` 可独立配置，两者遵循相同的取值约束。两者不同时的目标设备精度尚待验收。
      - 共享专家支持 `swiglu`、`swiglustep`、`swigluoai` 和 `situglu`，激活参数与路由专家相同。
    - `y`的数据类型与`x`一致。

  - **<term>Ascend 950PR&950DT系列产品</term>**：
    - `activation`支持"swiglu"、"swiglustep"、"swigluoai"、"situglu"和"gelu"；其中"situglu"的`activation_params`必须显式给出，仅支持[beta]或[beta, linear_beta]，不支持空列表；"gelu"的`activation_params`也必须显式给出，仅支持长度为1且元素为float最大值的占位列表，不支持空列表，也不支持配置截断值。其余激活的参数配套关系见参数说明。
    - `BS`为本Rank本次调用的`x`.dim0，支持[1, +∞)，且不得超过创建`sym_buffer`时设置的`numMaxTokensPerRank`。不同Rank的实际`BS`可以不同，同一`sym_buffer`可以复用于多次不同`BS`的调用。
    - `numMaxTokensPerRank`取值范围[1, UINT32_MAX]且所有Rank配置一致，建议设置为`sym_buffer`复用期间所有Rank可能出现的最大单卡`BS`。设置越大，内部申请的通信内存越多。
    - `H`（`x`.dim1）范围[1024, 8192]，且各量化场景、各通信拓扑均要求`H`为64的倍数（`topoType` = 0的MTE拓扑与`topoType` = 1、2的Layered拓扑口径一致）。A4W4-FP场景仅支持`weight1`为FRACTAL_NZ格式。
    - `topK`（`topkIds`.dim1）支持[1, 32]。
    - `topkIds`的元素除[0, `moeExpertNum`)外还支持-1，表示该位置的路由被关闭：该位置不参与dispatch发送、也不参与combine加权累加，`topkWeights`中对应位置的权重不参与计算、取值任意（建议填0），无需对剩余有效权重重新归一化；某个token的topK个位置全为-1时该token的输出为全0，且不叠加共享专家输出。`topkWeightsType` = 1（topkWeights前移）下同样不发送关闭位置。仅`topoType` = 0（MTE拓扑）支持-1，Layered拓扑（`topoType` = 1或2）不支持。算子不校验`topkIds`的元素值，取值合法性由调用方保证。
    - `localMoeExpertNum`（= `moeExpertNum` / `epWorldSize`）范围 [1, 1024]；共享专家数`sharedExpertNumPerRank`另按 [0, 4] 单独约束，不计入该上限。
    - `intermediateHidden`为`weight1`的Linear1输出宽度的一半，范围[256, 4096]且128对齐（即该输出宽度为 2 × `intermediateHidden`，范围[512, 8192]且256对齐），取值范围与`activation`无关。门控激活（"swiglu"、"swiglustep"、"swigluoai"、"situglu"）将该宽度按gate、up各分一半，激活输出宽度为`intermediateHidden`；"gelu"为逐元素激活、不拆分，激活输出宽度即 2 × `intermediateHidden`。
    - `epWorldSize`范围 [2, 1024]。
    - `moeExpertNum`范围 [`epWorldSize`, 2048]，且`moeExpertNum` % `epWorldSize` == 0。
    - `maxRecvTokenNum`范围 [0, `numMaxTokensPerRank` × `epWorldSize` × min(`topK`, `localMoeExpertNum`)]，建议保持默认值0，由接口自动计算接收容量。实际生效的接收行数（取默认值0时为自动计算结果）必须不超过UINT32_MAX，超出时算子在tiling阶段报错，不做静默截断。取默认值0时的自动计算结果即为该上界。
    - `dispatchQuantOutDtype`支持23（FLOAT8_E5M2）、24（FLOAT8_E4M3FN）、296（FLOAT4_E2M1），或保持默认值DT_UNDEFINED。取23、24、296为量化场景，具体落到A8W8-FP、A8W4-FP还是A4W4-FP由该取值与`weight1`、`weight2`的数据类型及format共同决定（23对应A8W8-FP；24对应A8W8-FP或A8W4-FP；296对应A4W4-FP；完整配套关系见「MXFP量化场景约束」）；A16W16场景必须保持DT_UNDEFINED，显式传入任何数据类型（含27（BFLOAT16））都会在tiling阶段报错。
    - `dispatchQuantMode`取值为0或4。4表示算子内部对BF16的`x`做MX逐组量化（group size = 32，量化缩放因子类型为FLOAT8_E8M0），对应A8W8-FP、A8W4-FP、A4W4-FP场景；0表示预量化直通，即`x`已经是量化后的数据、算子内部不再量化，缩放因子由`scales`入参给出。
    - 预量化直通（`dispatchQuantMode` = 0且`dispatchQuantOutDtype`为23、24或296）的约束：`x`的数据类型必须与`dispatchQuantOutDtype`指定的逻辑类型一致；`scales`为必选；仅支持`topoType` = 0（MTE拓扑）；`sharedExpertQuantOutDtype`只能取DT_UNDEFINED或与`dispatchQuantOutDtype`相同。
    - A16W16非量化直通（`dispatchQuantMode` = 0且`x`为BF16）的约束：`dispatchQuantOutDtype`必须保持默认值DT_UNDEFINED；`weight1`、`weight2`必须同为BF16，启用共享专家时`sharedWeight1`、`sharedWeight2`也必须同为BF16，不允许MoE专家与共享专家一侧为A16W16、另一侧为量化场景；`weightScales1`、`weightScales2`、`sharedWeightScales1`、`sharedWeightScales2`与`scales`均必须传入空指针；`sharedExpertQuantOutDtype`取DT_UNDEFINED或27（BFLOAT16）均可，两者等效；同一专家组内`weight1`与`weight2`的format必须同为ND或同为FRACTAL_NZ，MoE专家组与共享专家组的format可以不同，共ND/ND、ND/NZ、NZ/ND、NZ/NZ四种组合；仅支持`topoType` = 0（MTE拓扑），`combineQuantMode`必须为0。以上任一条不满足，算子在tiling阶段报错，不做静默回退。
    - `combineQuantMode`取值为0、3、4，0表示非量化，3表示MXFP float8_e5m2类型，4表示MXFP float8_e4m3类型
    - `commAlg`为预留参数，请保持默认空字符串""。
    - `y`的数据类型固定为BF16。
    - 门控激活下`weight1`的Linear1输出维等于 2 × `intermediateHidden`、`weight2`的输入维等于`intermediateHidden`；"gelu"下`weight1`的Linear1输出维等于 2 × `intermediateHidden`、`weight2`的输入维等于 2 × `intermediateHidden`。不满足时算子在tiling阶段报错。
    - `localMoeExpertNum` = `moeExpertNum` / `epWorldSize`；`sharedExpertNumPerRank` = `sharedWeight1`.dim0（未启用共享专家时为0）；`expertPerRank` = `sharedExpertNumPerRank` + `localMoeExpertNum`。
    - `sharedExpertNumPerRank`范围 [0, 4]。
    - `topoType`由通信域上下文自动推导。0表示MTE拓扑，1表示URMA跨超拓扑，2表示域内URMA、域间RoCE的混合拓扑；1与2统称Layered拓扑，本节中针对URMA拓扑的约束对两者同时生效。
    - URMA与RoCE混合拓扑（`topoType` = 2）要求各UB域等宽且域内的group rank连续，`rankNumPerServer`表示每个UB域的rank数；域内走UB Memory通道、域间走RoCE，由通信域上下文查询拓扑信息决定，不按物理主机数推断。
    - Layered拓扑（`topoType` = 1或2）下`rankNumPerServer`取值范围[1, `epWorldSize`]且必须整除`epWorldSize`，不满足时算子在tiling阶段报错。
    - MTE拓扑（`topoType` = 0）下`rankNumPerServer`不生效，算子内部按`epWorldSize`处理。
    - Layered拓扑（`topoType` = 1或2）下，`activation`仅支持"swiglu"、"situglu"和"gelu"，不支持"swiglustep"和"swigluoai"。
    - `topkWeightsType`取值为0或1，0表示关闭topkWeights前移，1表示开启。
    - `combineCommMode`取值为0、1或2，0表示关闭combine阶段通信去重，1表示开启MTE拓扑下的卡内去重，2表示开启Layered拓扑下的Server内归约及域间二级回传。两种开启方式按拓扑分流：MTE拓扑只接受0或1，Layered拓扑只接受0或2，配错一律在tiling阶段报错。是否开启完全由调用方决定，算子内部不做收益裁决；所有Rank必须配置相同取值，否则跨卡的通信记录布局不一致会导致读写错位。适用场景：`topK`较大、同一token命中同卡多个专家的比例较高、性能瓶颈在通信的形状，开启后收益明显；专家数多且瓶颈在计算的形状可能没有收益甚至变慢，建议按实际形状实测后再决定。
    - `combineCommMode` = 1时的能力约束（不满足时算子在tiling阶段直接报错，不做静默回退；报错会指出越界的参数并给出可执行的改法）：仅支持`topoType` = 0（MTE拓扑），Layered拓扑（`topoType` = 1或2）的去重请改用`combineCommMode` = 2；`combineQuantMode`必须为0（combine不量化），不支持与combine侧MX量化（`combineQuantMode` = 3或4）叠加；`combineCommMode` = 1、`topkWeightsType` = 0、预量化`x`这三者不能同时成立，开启卡内去重又要用预量化`x`时把`topkWeightsType`置为1即可（`topkWeightsType` = 1叠加预量化`x`是支持的，被拦截的只有`topkWeightsType` = 0这一种组合）；`numMaxTokensPerRank`需满足 `numMaxTokensPerRank` ≤ 128 × min(512, ⌊4608 / `topK`⌋)，该上限来自去重预处理在片上缓冲的分块容量、`topK`越大上限越小（常用取值：`topK` ≤ 9时上限65536，`topK` = 16时上限36864，`topK` = 32时上限18432），超限时报错会直接给出当前`topK`下的具体上限值。
    - `combineCommMode` = 1时，同一token在同一张卡上的多个专家输出改为在该卡按FP32累加后一次转BF16发送，累加顺序与中间取整次数与关闭态不同，因此`y`与`combineCommMode` = 0的结果不逐位相同；在存在数值抵消的元素上相对偏差可能明显放大。需要与关闭态逐位一致时请使用`combineCommMode` = 0；切换该开关后请按目标形状重新做精度验证。
    - `combineCommMode` = 2时的能力约束（不满足时算子在tiling阶段直接报错，不做静默回退）：仅支持Layered拓扑（`topoType` = 1或2）；`combineQuantMode`必须为0（combine不量化）。该模式下同一域内各Rank的贡献先发往本域中继Rank归约，再由域间同编号中继回传聚合结果，累加路径与`combineCommMode` = 0不同，因此`y`与关闭态不逐位相同。
    - A8W8-FP、A8W4-FP、A4W4-FP场景下`weightScales1`和`weightScales2`为必选输入，数据类型必须为FLOAT8_E8M0；A16W16场景下两者必须传入空指针，传入非空张量时算子在tiling阶段报错。
    - `weight1`和`weight2`的数据类型必须一致，且仅支持BF16、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1，其中BF16对应A16W16场景。此处的「一致」指同一专家组内部一致，MoE专家与共享专家之间可以采用不同的权重类型与量化类型。
    - MoE专家与共享专家的量化配置不同时，仅`topoType` = 0（MTE拓扑）支持；A16W16场景不允许两组配置不同，MoE专家与共享专家必须同时为A16W16。
    - `topkWeights`数据类型仅支持BF16或FP32。
    - `xActiveMask`当前版本不支持非空输入，需传入空指针。
    - `scales`仅在预量化直通（`dispatchQuantMode` = 0且`dispatchQuantOutDtype`为FLOAT8_E5M2、FLOAT8_E4M3FN或FLOAT4_E2M1）场景为必选，shape为(`BS`, CeilDiv(`H`, 32))，数据类型必须为FLOAT8_E8M0；其余场景必须传入空指针。
    - A16W16场景的`weight1`、`weight2`、`sharedWeight1`、`sharedWeight2`的shape与TensorList布局与下文「MXFP量化场景约束」一致，区别仅在于该场景不需要`weightScales1`、`weightScales2`、`sharedWeightScales1`、`sharedWeightScales2`。

  - **MXFP量化场景约束**：
      - `weight1` shape为(`localMoeExpertNum`, 2 × `intermediateHidden`, `H`)，`weight2` shape为(`localMoeExpertNum`, `H`, `intermediateHidden`)。
      - `weightScales1` shape为(`localMoeExpertNum`, 2 × `intermediateHidden`, CeilDiv(`H`, 64), 2)。
      - `weightScales2` shape为(`localMoeExpertNum`, `H`, CeilDiv(`intermediateHidden`, 64), 2)。
      - `sharedWeight1` shape为(`sharedExpertNumPerRank`, 2 × `intermediateHidden`, `H`)，`sharedWeight2` shape为(`sharedExpertNumPerRank`, `H`, `intermediateHidden`)。
      - `sharedWeightScales1` shape为(`sharedExpertNumPerRank`, 2 × `intermediateHidden`, CeilDiv(`H`, 64), 2)，`sharedWeightScales2` shape为(`sharedExpertNumPerRank`, `H`, CeilDiv(`intermediateHidden`, 64), 2)。
      - `weightScales1`的dim3和`weightScales2`的dim3必须等于2。
      - A8W4-FP场景下，FLOAT4_E2M1类型的`weight1`必须使用FORMAT_FRACTAL_NZ_C0_32格式；A4W4-FP场景下，FLOAT4_E2M1类型的`weight1`必须使用FRACTAL_NZ格式。两种场景的`weight2`均必须使用FORMAT_FRACTAL_NZ_C0_32格式。启用共享专家时，`sharedWeight1`和`sharedWeight2`的格式按共享专家自身的量化类型确定（W8走ND或FRACTAL_NZ、W4走FRACTAL_NZ或FORMAT_FRACTAL_NZ_C0_32），与`weight1`、`weight2`的格式可以不同。
      - A8W8-FP场景下，`weight1`和`weight2`必须同为FLOAT8_E5M2或同为FLOAT8_E4M3FN。A8W4-FP和A4W4-FP场景下，两层权重均为FLOAT4_E2M1。
      - 权重及其scale支持两种TensorList布局。对于`weight1`、`weight2`、`weightScales1`和`weightScales2`，逐专家布局下四个TensorList的长度均为`localMoeExpertNum`，权重列表中的Tensor为二维，权重scale列表中的Tensor为三维；堆叠布局下四个TensorList的长度均为1，权重Tensor为三维，权重scale Tensor为四维，且各Tensor的dim0均为`localMoeExpertNum`。四个输入必须采用同一种布局；启用共享专家时，对应的四个共享专家输入也必须采用与MoE专家相同的布局。

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| PyTorch接口调用 | - | 通过[mega_moe](docs/torchapi_mega_moe.md)PyTorch接口方式调用mega_moe算子。 |
