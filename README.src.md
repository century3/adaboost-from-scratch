# AdaBoost from Scratch —— AdaBoost 的数学原理、实现与 ROC/AUC 图解

本项目是《机器学习实战》(*Machine Learning in Action*, Peter Harrington) 第 7 章「利用 AdaBoost 元算法提高分类性能」的 Python 3 实现与扩展：

- 用纯 NumPy 从零实现 **单层决策树（decision stump）** 和 **AdaBoost**；
- 在 5 个点的玩具数据上逐轮手算，在马疝病数据上观察弱分类器个数对训练 / 测试错误率的影响；
- 实现 **ROC 曲线** 的绘制与 **AUC** 的计算，并用 9 个样本的小例子把每一步画出来；
- 本 README 推导 AdaBoost 的数学原理：算法流程 → 指数损失下的前向分步推导（$`\alpha`$ 和权重更新公式从哪来）→ 训练误差上界 → 对数几率解释 → ROC / AUC，并把每个公式对应到代码。

| 三个树桩加权组合出的决策边界 | 马疝病数据上 50 个树桩的 ROC 曲线 |
|:---:|:---:|
| ![final](images/adaboost_final.png) | ![roc](images/roc_horse_50.png) |

---

## 目录

1. [集成学习与 Boosting](#1-集成学习与-boosting)
2. [弱分类器：单层决策树](#2-弱分类器单层决策树)
3. [AdaBoost 算法流程](#3-adaboost-算法流程)
4. [数学推导：前向分步算法与指数损失](#4-数学推导前向分步算法与指数损失)
5. [训练误差上界](#5-训练误差上界)
6. [手算例子：五个点三轮迭代](#6-手算例子五个点三轮迭代)
7. [统计视角：累加得分是对数几率](#7-统计视角累加得分是对数几率)
8. [ROC 曲线与 AUC](#8-roc-曲线与-auc)
9. [公式与代码对照表](#9-公式与代码对照表)
10. [实验结果](#10-实验结果)
11. [项目结构与运行方法](#11-项目结构与运行方法)
12. [参考资料与致谢](#12-参考资料与致谢)

---

## 1. 集成学习与 Boosting

给定训练集

```math
\mathcal{D} = \{(\mathbf{x}_1, y_1), \dots, (\mathbf{x}_N, y_N)\},\qquad \mathbf{x}_i \in \mathbb{R}^n,\; y_i \in \{-1, +1\}
```

**集成学习**（书中称"元算法"）不去寻找一个很强的分类器，而是把多个分类器组合起来。主要有两条路线：

| | Bagging | Boosting |
|---|---|---|
| 训练方式 | 有放回抽样得到多份数据，**并行**训练 | **串行**训练，每个新分类器重点关注之前分错的样本 |
| 组合方式 | 等权投票 | **加权**投票，权重取决于各分类器的表现 |
| 主要作用 | 降低方差 | 降低偏差 |
| 代表算法 | 随机森林 | AdaBoost、梯度提升树 |

**弱分类器**指只比随机猜测好一点的分类器（二分类错误率略低于 $`\tfrac12`$）。Boosting 要回答的问题是：能不能把一堆弱分类器"提升"成一个强分类器？AdaBoost（Adaptive Boosting，Freund 与 Schapire 提出）给出了第一个实用的肯定答案。它的最终分类器是弱分类器的加权和再取符号：

```math
F_M(\mathbf{x}) = \sum_{m=1}^{M}\alpha_m G_m(\mathbf{x}),\qquad H(\mathbf{x}) = \mathrm{sign}\big(F_M(\mathbf{x})\big)
```

其中 $`G_m(\mathbf{x}) \in \{-1,+1\}`$ 是第 $`m`$ 个弱分类器，$`\alpha_m`$ 是它的话语权。整个算法只需要回答两个问题：

1. 每一轮怎么训练 $`G_m`$，才能让它和前面的分类器**互补**？—— 给样本加权重，分错的样本权重变大。
2. 系数 $`\alpha_m`$ 怎么定？—— 错误率越低，$`\alpha_m`$ 越大。

标签取 $`\pm1`$ 而不是 $`0/1`$，是为了让"分类正确"可以统一写成 $`y_i G(\mathbf{x}_i) = +1`$、"分类错误"写成 $`y_i G(\mathbf{x}_i) = -1`$，后面的推导全靠这一点。

> **记号**：本文用 $`N`$ 表示样本数、$`n`$ 表示特征数、$`M`$ 表示弱分类器个数、$`m`$ 表示第几轮。注意代码里样本数叫 `m`、轮数叫 `numIt`。

## 2. 弱分类器：单层决策树

单层决策树（decision stump，树桩）只看**一个特征**、只切**一刀**：

```math
G(\mathbf{x};\, j, \theta, \mathtt{lt}) = \begin{cases} -1, & x_j \le \theta \\ +1, & x_j > \theta \end{cases}
\qquad\qquad
G(\mathbf{x};\, j, \theta, \mathtt{gt}) = \begin{cases} -1, & x_j > \theta \\ +1, & x_j \le \theta \end{cases}
```

它有三个参数：用哪个特征 $`j`$（代码中的 `dim`）、阈值 $`\theta`$（`thresh`）、哪一侧判为 $`-1`$（`ineq`，取 `'lt'` 或 `'gt'`）。

**带权重的训练。** 给定样本上的一个权重分布 $`D(i)`$（$`D(i)\ge 0`$，$`\sum_i D(i) = 1`$），树桩的**加权错误率**是分错样本的权重之和：

```math
\varepsilon(G) = \sum_{i=1}^{N} D(i)\,\mathbb{I}\big[G(\mathbf{x}_i) \ne y_i\big]
```

其中 $`\mathbb{I}[\cdot]`$ 是指示函数（条件成立取 1，否则取 0）。`buildStump` 用穷举法寻找加权错误率最小的树桩：对每个特征 $`j`$，记它在训练集上的最小值和最大值为 $`a_j`$、$`b_j`$，把取值范围等分成 10 份，

```math
\theta = a_j + k\cdot\frac{b_j - a_j}{10},\qquad k = -1, 0, 1, \dots, 10
```

每个阈值再试 `lt`、`gt` 两个方向，一共 $`n \times 12 \times 2`$ 个候选（玩具数据 48 个，马疝病数据 504 个）。两点说明：

- $`k=-1`$ 时阈值低于所有样本，树桩退化成**常数分类器**（`lt` 全判 $`+1`$，`gt` 全判 $`-1`$）。第 6 节的第三轮选中的就是这样一个树桩。
- 同一组 $`(j, \theta)`$ 下，`lt` 和 `gt` 的输出恰好相反，错误率分别是 $`\varepsilon`$ 和 $`1-\varepsilon`$。所以搜索到的最小加权错误率一定满足 $`\varepsilon \le \tfrac12`$。

## 3. AdaBoost 算法流程

**输入**：训练集 $`\mathcal{D}`$，轮数 $`M`$。

**第 1 步**：初始化样本权重为均匀分布

```math
D_1(i) = \frac{1}{N},\qquad i = 1,\dots,N
```

**第 2 步**：对 $`m = 1, 2, \dots, M`$ 依次执行

(a) 在权重 $`D_m`$ 下训练弱分类器，并计算它的加权错误率：

```math
G_m = \arg\min_{G}\sum_{i=1}^{N} D_m(i)\,\mathbb{I}\big[G(\mathbf{x}_i)\ne y_i\big],\qquad
\varepsilon_m = \sum_{i=1}^{N} D_m(i)\,\mathbb{I}\big[G_m(\mathbf{x}_i)\ne y_i\big]
```

(b) 计算该分类器的系数：

```math
\boxed{\;\alpha_m = \frac{1}{2}\ln\frac{1-\varepsilon_m}{\varepsilon_m}\;}
```

(c) 更新样本权重，分对的缩小、分错的放大，然后归一化：

```math
\boxed{\;D_{m+1}(i) = \frac{D_m(i)\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)}{Z_m}\;},\qquad
Z_m = \sum_{i=1}^{N} D_m(i)\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)
```

即

```math
D_{m+1}(i) \propto D_m(i)\times\begin{cases} e^{-\alpha_m}, & G_m(\mathbf{x}_i) = y_i \\ e^{+\alpha_m}, & G_m(\mathbf{x}_i) \ne y_i \end{cases}
```

(d) 累加得分 $`F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \alpha_m G_m(\mathbf{x})`$（$`F_0 = 0`$）。如果 $`\mathrm{sign}(F_m)`$ 在训练集上已经全对，提前结束。

**第 3 步**：输出 $`H(\mathbf{x}) = \mathrm{sign}\big(F_M(\mathbf{x})\big)`$。

关于系数 $`\alpha_m`$ 的几点观察：

| 加权错误率 $`\varepsilon_m`$ | 系数 $`\alpha_m`$ | 含义 |
|---|---|---|
| $`\to 0`$ | $`\to +\infty`$ | 几乎不犯错的分类器话语权极大（代码用 `max(error, 1e-16)` 防止除零） |
| $`0.2`$ | $`\tfrac12\ln 4 \approx 0.693`$ | |
| $`0.4`$ | $`\tfrac12\ln 1.5 \approx 0.203`$ | |
| $`0.5`$ | $`0`$ | 等同随机猜测，没有话语权，权重也不再变化 |

这两个带框的公式为什么长这样？下一节给出推导。

## 4. 数学推导：前向分步算法与指数损失

AdaBoost 等价于：**用前向分步算法（forward stagewise additive modeling）最小化指数损失**。$`\alpha_m`$ 的公式和权重更新公式都是这个优化问题的直接结果，没有任何人为设定的成分。

### 4.1 加法模型与指数损失

模型是弱分类器的线性组合 $`F_M(\mathbf{x}) = \sum_{m}\alpha_m G_m(\mathbf{x})`$，损失函数取**指数损失**

```math
L\big(y, F(\mathbf{x})\big) = \exp\big(-y\,F(\mathbf{x})\big)
```

乘积 $`y F(\mathbf{x})`$ 称为**间隔**（margin）：分对时为正，分错时为负。分对且 $`\lvert F\rvert`$ 很大时损失接近 0；分错时损失大于 1，并且随 $`\lvert F\rvert`$ 指数增长。指数损失是 0-1 损失的一个光滑上界：

```math
\mathbb{I}\big[\mathrm{sign}(F(\mathbf{x})) \ne y\big] \;\le\; \exp\big(-y\,F(\mathbf{x})\big)
```

同时优化所有的 $`(\alpha_m, G_m)`$ 太难。前向分步算法采用贪心策略：**每一轮只新增一项，前面的保持不动**。

```math
(\alpha_m, G_m) = \arg\min_{\alpha,\,G}\;\sum_{i=1}^{N}\exp\Big(-y_i\big[F_{m-1}(\mathbf{x}_i) + \alpha\,G(\mathbf{x}_i)\big]\Big)
```

### 4.2 样本权重从哪来

把指数拆开：

```math
\exp\Big(-y_i\big[F_{m-1}(\mathbf{x}_i) + \alpha\,G(\mathbf{x}_i)\big]\Big)
= \underbrace{\exp\big(-y_i F_{m-1}(\mathbf{x}_i)\big)}_{\bar{w}_{mi}}\cdot\exp\big(-\alpha\,y_i G(\mathbf{x}_i)\big)
```

第一个因子 $`\bar{w}_{mi}`$ 与本轮要求的 $`\alpha`$、$`G`$ 无关，是个常数。把它归一化：

```math
D_m(i) = \frac{\bar{w}_{mi}}{W_m},\qquad W_m = \sum_{j=1}^{N}\bar{w}_{mj}
```

这就是样本权重。它的含义很直接：**样本的权重 = 该样本在当前模型 $`F_{m-1}`$ 下的指数损失**。被分得越错，权重越大。由 $`F_0 = 0`$ 得 $`\bar{w}_{1i} = 1`$，所以 $`D_1(i) = 1/N`$，正是算法的初始化。

于是本轮的目标变成

```math
(\alpha_m, G_m) = \arg\min_{\alpha,\,G}\; W_m\sum_{i=1}^{N} D_m(i)\,\exp\big(-\alpha\,y_i G(\mathbf{x}_i)\big)
```

### 4.3 最优的 G：最小化加权错误率

由于 $`y_i G(\mathbf{x}_i)`$ 只取 $`+1`$（分对）或 $`-1`$（分错），求和可以按"分对 / 分错"拆成两组：

```math
\sum_{i=1}^{N} D_m(i)\,e^{-\alpha y_i G(\mathbf{x}_i)}
= e^{-\alpha}\!\!\sum_{G(\mathbf{x}_i) = y_i}\!\! D_m(i) \;+\; e^{\alpha}\!\!\sum_{G(\mathbf{x}_i)\ne y_i}\!\! D_m(i)
= (1-\varepsilon)\,e^{-\alpha} + \varepsilon\,e^{\alpha}
```

其中 $`\varepsilon = \sum_i D_m(i)\,\mathbb{I}[G(\mathbf{x}_i)\ne y_i]`$ 是 $`G`$ 的加权错误率。整理成

```math
(1-\varepsilon)\,e^{-\alpha} + \varepsilon\,e^{\alpha} = e^{-\alpha} + \big(e^{\alpha} - e^{-\alpha}\big)\,\varepsilon
```

对任意 $`\alpha > 0`$ 都有 $`e^{\alpha} - e^{-\alpha} > 0`$，所以**不管 $`\alpha`$ 取多少，最优的 $`G`$ 都是加权错误率最小的那个**。这正是 `buildStump` 做的事。

### 4.4 最优的 α

把 $`G_m`$ 和它的错误率 $`\varepsilon_m`$ 代入，剩下一个关于 $`\alpha`$ 的一元函数：

```math
g(\alpha) = (1-\varepsilon_m)\,e^{-\alpha} + \varepsilon_m\,e^{\alpha}
```

令导数为零：

```math
g'(\alpha) = -(1-\varepsilon_m)\,e^{-\alpha} + \varepsilon_m\,e^{\alpha} = 0
\;\;\Longrightarrow\;\; e^{2\alpha} = \frac{1-\varepsilon_m}{\varepsilon_m}
\;\;\Longrightarrow\;\; \boxed{\;\alpha_m = \frac{1}{2}\ln\frac{1-\varepsilon_m}{\varepsilon_m}\;}
```

二阶导 $`g''(\alpha) = g(\alpha) > 0`$，所以这是最小值点。把 $`e^{\alpha_m} = \sqrt{(1-\varepsilon_m)/\varepsilon_m}`$ 代回，得到最小值

```math
g(\alpha_m) = (1-\varepsilon_m)\sqrt{\frac{\varepsilon_m}{1-\varepsilon_m}} + \varepsilon_m\sqrt{\frac{1-\varepsilon_m}{\varepsilon_m}} = 2\sqrt{\varepsilon_m(1-\varepsilon_m)}
```

### 4.5 权重更新公式

下一轮的未归一化权重按定义是

```math
\bar{w}_{m+1,i} = \exp\big(-y_i F_m(\mathbf{x}_i)\big) = \exp\big(-y_i F_{m-1}(\mathbf{x}_i)\big)\cdot\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big) = \bar{w}_{mi}\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)
```

两边归一化就得到算法中的更新公式，其中归一化因子

```math
Z_m = \frac{W_{m+1}}{W_m} = \sum_{i=1}^{N} D_m(i)\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big) = g(\alpha_m) = 2\sqrt{\varepsilon_m(1-\varepsilon_m)}
```

把 $`e^{\pm\alpha_m}`$ 和 $`Z_m`$ 的表达式代进去，更新公式可以写成不含指数的形式：

```math
D_{m+1}(i) = \begin{cases}
\dfrac{D_m(i)}{2\,(1-\varepsilon_m)}, & G_m(\mathbf{x}_i) = y_i \\[2ex]
\dfrac{D_m(i)}{2\,\varepsilon_m}, & G_m(\mathbf{x}_i) \ne y_i
\end{cases}
```

由此得到一个重要性质。更新之后，被 $`G_m`$ 分错的样本的权重总和是

```math
\sum_{G_m(\mathbf{x}_i)\ne y_i} D_{m+1}(i) = \frac{1}{2\,\varepsilon_m}\sum_{G_m(\mathbf{x}_i)\ne y_i} D_m(i) = \frac{\varepsilon_m}{2\,\varepsilon_m} = \frac{1}{2}
```

也就是说，**在新权重 $`D_{m+1}`$ 下，刚训练好的 $`G_m`$ 的加权错误率恰好是 $`\tfrac12`$**，等同于随机猜测。这迫使下一轮必须找一个与 $`G_m`$ 不同的分类器，这就是"互补"的数学含义。

## 5. 训练误差上界

把权重更新公式从第 1 轮连乘到第 $`M`$ 轮：

```math
D_{M+1}(i) = D_1(i)\prod_{m=1}^{M}\frac{\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)}{Z_m}
= \frac{\exp\big(-y_i F_M(\mathbf{x}_i)\big)}{N\prod_{m=1}^{M} Z_m}
```

对 $`i`$ 求和，左边等于 1，于是

```math
\frac{1}{N}\sum_{i=1}^{N}\exp\big(-y_i F_M(\mathbf{x}_i)\big) = \prod_{m=1}^{M} Z_m
```

再利用"0-1 损失不超过指数损失"，得到最终分类器的训练错误率上界：

```math
\frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\big[H(\mathbf{x}_i)\ne y_i\big] \;\le\; \frac{1}{N}\sum_{i=1}^{N}\exp\big(-y_i F_M(\mathbf{x}_i)\big) = \prod_{m=1}^{M} Z_m = \prod_{m=1}^{M} 2\sqrt{\varepsilon_m(1-\varepsilon_m)}
```

记 $`\gamma_m = \tfrac12 - \varepsilon_m`$，表示第 $`m`$ 个弱分类器比随机猜测好多少。由 $`4\varepsilon_m(1-\varepsilon_m) = 1 - 4\gamma_m^2`$ 和不等式 $`1 - x \le e^{-x}`$：

```math
\prod_{m=1}^{M} Z_m = \prod_{m=1}^{M}\sqrt{1 - 4\gamma_m^2} \;\le\; \exp\Big(-2\sum_{m=1}^{M}\gamma_m^2\Big)
```

这个结论说明了三件事：

1. **弱可以提升为强**：只要每个弱分类器都比随机猜测好一点（$`\gamma_m \ge \gamma > 0`$），训练错误率就不超过 $`e^{-2\gamma^2 M}`$，随轮数**指数下降**。
2. **$`\alpha_m`$ 的选择是在贪心地压低这个上界**：第 4.4 节求的正是让 $`Z_m`$ 最小的 $`\alpha`$。
3. **自适应**：算法不需要事先知道 $`\gamma`$，每一轮根据实际的 $`\varepsilon_m`$ 自动调整，这就是名字里 "Adaptive" 的含义。

需要注意，这只是**训练**误差的结论。实际数据上，越往后 $`\varepsilon_m`$ 越接近 $`\tfrac12`$，下降会越来越慢，而测试误差可能反而上升（见第 10.2 节）。

## 6. 手算例子：五个点三轮迭代

`loadSimpData` 给出 5 个二维样本：

| 样本 | P0 | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|
| $`(x_1, x_2)`$ | (1.0, 2.1) | (2.0, 1.1) | (1.3, 1.0) | (1.0, 1.0) | (2.0, 1.0) |
| 标签 $`y`$ | +1 | +1 | −1 | −1 | +1 |

任何单个树桩都至少分错 1 个点（错误率 0.2），但三个树桩加权组合后可以全部分对。`adaBoostTrainDS(datMat, classLabels, 9)` 运行 3 轮后因训练错误率为 0 提前停止：

![rounds](images/adaboost_rounds.png)

| 轮 | 选中的树桩 | 分错的点 | $`\varepsilon_m`$ | $`\alpha_m`$ | $`Z_m`$ | 训练错误率 |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| 1 | $`x_1 \le 1.3`$ 判 −1 | P0 | 0.200 | 0.693 | 0.800 | 1/5 |
| 2 | $`x_2 \le 1.0`$ 判 −1 | P4 | 0.125 | 0.973 | 0.661 | 1/5 |
| 3 | $`x_1 \le 0.9`$ 判 −1（即全判 +1） | P2、P3 | 0.143 | 0.896 | 0.700 | 0 |

每个点的权重和累加得分的变化：

| | P0 | P1 | P2 | P3 | P4 |
|---|:---:|:---:|:---:|:---:|:---:|
| 初始权重 $`D_1`$ | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| 第 1 轮后 $`D_2`$ | **0.5** | 0.125 | 0.125 | 0.125 | 0.125 |
| 第 2 轮后 $`D_3`$ | 0.286 | 0.071 | 0.071 | 0.071 | **0.5** |
| 第 3 轮后 $`D_4`$ | 0.167 | 0.042 | **0.25** | **0.25** | 0.292 |
| 累加得分 $`F_1`$ | **−0.69** | +0.69 | −0.69 | −0.69 | +0.69 |
| 累加得分 $`F_2`$ | +0.28 | +1.67 | −1.67 | −1.67 | **−0.28** |
| 累加得分 $`F_3`$ | +1.18 | +2.56 | −0.77 | −0.77 | +0.62 |

权重行中加粗的是该轮被分错的点（权重被放大）；得分行中加粗的是取符号后仍然分错的点。

**第 1 轮**逐步验算。初始权重都是 0.2，树桩只分错 P0：

```math
\varepsilon_1 = 0.2,\qquad \alpha_1 = \frac12\ln\frac{0.8}{0.2} = \frac12\ln 4 \approx 0.693
```

用第 4.5 节不含指数的更新公式：

```math
D_2(\mathrm{P0}) = \frac{0.2}{2\times 0.2} = 0.5,\qquad D_2(\mathrm{P1..P4}) = \frac{0.2}{2\times 0.8} = 0.125
```

分错的 P0 独占一半权重，验证了"$`G_1`$ 在新权重下错误率恰为 $`\tfrac12`$"。

**第 2 轮**为了照顾权重最大的 P0，选了 $`x_2 \le 1.0`$ 这一刀，代价是分错权重只有 0.125 的 P4，所以 $`\varepsilon_2 = 0.125`$，$`\alpha_2 = \tfrac12\ln 7 \approx 0.973`$。

**第 3 轮**选中的是常数分类器"全判 +1"，分错两个反例（各 $`\tfrac1{14}`$），$`\varepsilon_3 = \tfrac17`$，$`\alpha_3 = \tfrac12\ln 6 \approx 0.896`$。它相当于给所有点的得分加一个偏置 $`+0.896`$，把 P4 从 $`-0.28`$ 拉回正数。

最终分类器为

```math
H(\mathbf{x}) = \mathrm{sign}\big(0.693\,G_1(\mathbf{x}) + 0.973\,G_2(\mathbf{x}) + 0.896\,G_3(\mathbf{x})\big)
```

三条"一刀切"的直线组合出了阶梯形的决策边界（见页首左图）。

**验证第 5 节的上界**：$`\prod Z_m`$ 依次为 0.800、0.529、0.370，对应的实际训练错误率为 0.2、0.2、0，上界每一轮都成立。

## 7. 统计视角：累加得分是对数几率

指数损失最小化时，$`F(\mathbf{x})`$ 会收敛到什么？固定 $`\mathbf{x}`$，记 $`p = P(y=+1\mid\mathbf{x})`$，期望损失为

```math
\mathbb{E}\big[e^{-yF(\mathbf{x})}\mid\mathbf{x}\big] = p\,e^{-F(\mathbf{x})} + (1-p)\,e^{F(\mathbf{x})}
```

对 $`F`$ 求导并令其为零：

```math
-p\,e^{-F} + (1-p)\,e^{F} = 0\;\;\Longrightarrow\;\; \boxed{\;F^{\star}(\mathbf{x}) = \frac12\ln\frac{P(y=+1\mid\mathbf{x})}{P(y=-1\mid\mathbf{x})}\;}
```

即 **$`F`$ 是对数几率（log-odds）的一半**。由此可以得出：

- $`\mathrm{sign}(F^{\star}) = +1`$ 当且仅当 $`p > \tfrac12`$，所以取符号得到的就是贝叶斯最优分类器。
- 反解得 $`P(y=+1\mid\mathbf{x}) = \dfrac{1}{1 + e^{-2F(\mathbf{x})}}`$，与第 5 章逻辑回归的 sigmoid 形式相同。区别在于逻辑回归假设对数几率是特征的线性函数，而 AdaBoost 用一堆树桩的和去拟合它。
- $`\lvert F(\mathbf{x})\rvert`$ 越大表示越有把握。这就是代码把 `aggClassEst` 称为"预测强度"的原因，也是可以**用 0 以外的阈值去切它、画出 ROC 曲线**的依据。

两点提醒：

- 上面是总体意义下的最优解。有限样本上训练出的 $`F`$ 直接换算成概率往往校准得不好，但作为排序用的分数已经足够。
- 指数损失对分错的样本惩罚呈指数增长，噪声点、标错的点会获得越来越大的权重，因此 AdaBoost **对噪声和离群点比较敏感**。马疝病数据约有 30% 的缺失值（用 0 填充），第 10.2 节可以看到弱分类器超过 50 个后测试错误率开始上升。

## 8. ROC 曲线与 AUC

错误率把两种错误混为一谈。当两类样本数量不均衡、或两种错误的代价不同时，需要更细的评价工具。

### 8.1 混淆矩阵与两个比率

| | 预测为 +1 | 预测为 −1 | 合计 |
|---|---|---|---|
| **真实为 +1** | TP（真阳） | FN（假阴） | $`N_+`$ |
| **真实为 −1** | FP（假阳） | TN（真阴） | $`N_-`$ |

```math
\mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}} = \frac{\mathrm{TP}}{N_+},\qquad
\mathrm{FPR} = \frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}} = \frac{\mathrm{FP}}{N_-}
```

- **真阳率 TPR**（召回率）：所有真实正例中，被找出来的比例。
- **假阳率 FPR**：所有真实反例中，被冤枉成正例的比例。

两个比率的分母分别是各自类别的总数，互不相干。注意 FPR 不是"判为正的样本里有多少是错的"，那是 $`\mathrm{FP}/(\mathrm{TP}+\mathrm{FP})`$，即 1 − 精确率。

### 8.2 阈值扫描得到 ROC 曲线

分类器输出的是得分 $`s_i = F(\mathbf{x}_i)`$。选一个阈值 $`\tau`$，规定 $`s_i > \tau`$ 判正，否则判负（$`\mathrm{sign}`$ 对应 $`\tau = 0`$）。每个阈值对应一对比率：

```math
\mathrm{TPR}(\tau) = \frac{1}{N_+}\sum_{i:\,y_i=+1}\mathbb{I}[s_i > \tau],\qquad
\mathrm{FPR}(\tau) = \frac{1}{N_-}\sum_{j:\,y_j=-1}\mathbb{I}[s_j > \tau]
```

让 $`\tau`$ 从 $`-\infty`$ 变到 $`+\infty`$，点 $`\big(\mathrm{FPR}(\tau), \mathrm{TPR}(\tau)\big)`$ 画出的轨迹就是 **ROC 曲线**：

- $`\tau = -\infty`$：全部判正。正例全部命中（TPR = 1），反例全部被冤枉（FPR = 1），对应右上角 $`(1, 1)`$。
- $`\tau = +\infty`$：全部判负，对应左下角 $`(0, 0)`$。
- 理想分类器经过左上角 $`(0, 1)`$；随机猜测对应对角线。

### 8.3 plotROC 的画法

`plotROC` 从 $`(1,1)`$ 出发往 $`(0,0)`$ 倒着画。先把样本按得分**从小到大**排序（`argsort`，只按得分排，不看标签），然后阈值逐个越过样本。每越过一个样本，它就从"判正"变成"判负"：

| 被越过的样本的真实标签 | 变化 | 游标移动 |
|---|---|---|
| +1（正例） | TP 减 1，TPR 减 $`1/N_+`$ | 向下一步 `yStep` |
| −1（反例） | FP 减 1，FPR 减 $`1/N_-`$ | 向左一步 `xStep` |

向左是好事（少一个误报），向下是坏事（少一个命中）。好的分类器让反例得分低、正例得分高，所以会先一路向左、再一路向下，曲线贴近左上角。

下图用 9 个样本（4 正 5 反）演示了完整过程，由 `roc_auc_demo.py` 生成：

![roc demo](images/roc_auc_demo.png)

### 8.4 AUC 的计算

**AUC**（Area Under the Curve）是 ROC 曲线下方的面积。只有向左走时才扫出面积，每次是一个宽 $`1/N_-`$、高为当前 TPR 的小矩形。`plotROC` 先把这些高度累加到 `ySum`，最后统一乘宽度：

```math
\mathrm{AUC} = \sum_{j:\,y_j=-1}\frac{1}{N_-}\cdot\mathrm{TPR}_j = \mathtt{xStep}\times\mathtt{ySum}
```

其中 $`\mathrm{TPR}_j`$ 是越过第 $`j`$ 个反例时游标的高度。上图的例子里 `ySum` $`= 1 + 1 + 0.75 + 0.75 + 0.5 = 4`$，所以 AUC $`= 4 \times 0.2 = 0.8`$。

### 8.5 AUC 的概率含义

越过反例 $`j`$ 时，还没被越过的正例正是得分比它高的那些，所以当时的高度是

```math
\mathrm{TPR}_j = \frac{1}{N_+}\sum_{i:\,y_i=+1}\mathbb{I}[s_i > s_j]
```

代入上式：

```math
\boxed{\;\mathrm{AUC} = \frac{1}{N_+ N_-}\sum_{i:\,y_i=+1}\;\sum_{j:\,y_j=-1}\mathbb{I}[s_i > s_j] = P\big(s_+ > s_-\big)\;}
```

**AUC 等于"随机取一个正例和一个反例，正例得分更高"的概率**（即 Wilcoxon-Mann-Whitney 统计量）。例子中 4 × 5 = 20 个正反例对里有 16 对排序正确，$`16/20 = 0.8`$，与面积法一致。

由这个含义可以看出 AUC 的几个性质：

- AUC = 1 表示排序完美，AUC = 0.5 相当于随机打分。
- AUC 只依赖得分的**相对顺序**，对得分做任何单调递增变换都不改变它。
- AUC 不依赖具体阈值，也不受正反例比例的影响，适合类别不均衡的场合。

### 8.6 得分相同的情况

如果一个正例和一个反例得分相同，标准定义按半对计算（ROC 曲线上对应一小段斜线）：

```math
\mathrm{AUC} = \frac{1}{N_+ N_-}\sum_{i:\,y_i=+1}\;\sum_{j:\,y_j=-1}\Big(\mathbb{I}[s_i > s_j] + \tfrac12\,\mathbb{I}[s_i = s_j]\Big)
```

`plotROC` 没有处理这种情况，得分相同的样本按 `argsort` 给出的先后顺序走，结果会有偏差。弱分类器很少时影响明显：只有 1 个树桩时得分只有 $`\pm\alpha_1`$ 两种取值，`plotROC` 在马疝病训练集上给出 0.650，而按标准定义是 0.678。弱分类器达到 10 个以后，得分相同的正反例对很少，两种算法在小数点后 3 位内一致。

## 9. 公式与代码对照表

| 数学对象 | 公式 | 代码位置（`adaboost.py`） |
|---|---|---|
| 样本权重 | $`D_m(i)`$，初始 $`1/N`$ | `D = mat(ones((m,1))/m)` |
| 单层决策树 | $`G(\mathbf{x};\, j, \theta, \cdot)`$ | `stumpClassify(dataMatrix, dimen, threshVal, threshIneq)` |
| 候选阈值 | $`\theta = a_j + k\,(b_j - a_j)/10`$ | `buildStump` 中的 `threshVal` |
| 加权错误率 | $`\varepsilon = \sum_i D(i)\,\mathbb{I}[G(\mathbf{x}_i)\ne y_i]`$ | `weightedError = (D.T*errArr).item()` |
| 最优树桩 | $`\arg\min_G \varepsilon(G)`$ | `buildStump` 的三重循环，返回 `bestStump, minError, bestClasEst` |
| 分类器系数 | $`\alpha_m = \tfrac12\ln\frac{1-\varepsilon_m}{\varepsilon_m}`$ | `alpha = float(0.5*log((1.0-error)/max(error,1e-16)))` |
| 更新指数 | $`-\alpha_m y_i G_m(\mathbf{x}_i)`$ | `expon = multiply(-1*alpha*mat(classLabels).T, classEst)` |
| 权重更新 | $`D_m(i)\,e^{-\alpha_m y_i G_m(\mathbf{x}_i)}`$ | `D = multiply(D, exp(expon))` |
| 归一化 | 除以 $`Z_m`$ | `D = D/D.sum()` |
| 累加得分 | $`F_m = F_{m-1} + \alpha_m G_m`$ | `aggClassEst += alpha*classEst` |
| 训练错误率 | $`\tfrac1N\sum_i\mathbb{I}[\mathrm{sign}(F_m(\mathbf{x}_i))\ne y_i]`$ | `aggErrors`、`errorRate`（为 0 时 `break`） |
| 最终分类器 | $`H(\mathbf{x}) = \mathrm{sign}(F_M(\mathbf{x}))`$ | `adaClassify` |
| ROC 步长 | $`1/N_+`$、$`1/N_-`$ | `plotROC` 中的 `yStep`、`xStep` |
| AUC | $`\mathtt{xStep}\times\mathtt{ySum}`$ | `ySum*xStep` |

`adaBoostTrainDS` 返回 `(weakClassArr, aggClassEst)`：前者是树桩列表，每个树桩是一个字典 `{'dim', 'thresh', 'ineq', 'alpha'}`；后者是训练集上的累加得分 $`F_M(\mathbf{x}_i)`$，用来画 ROC。

## 10. 实验结果

### 10.1 玩具数据（`loadSimpData`）

逐轮结果见第 6 节。训练得到 3 个树桩，系数分别为 0.693、0.973、0.896，训练错误率为 0。`adaClassify([[5, 5], [0, 0]], classifierArr)` 的输出是 `[[1.], [-1.]]`。

### 10.2 马疝病数据（`horseColicTraining2.txt` / `horseColicTest2.txt`）

与第 5 章相同的数据，只是标签由 0/1 改成了 −1/+1。训练集 299 条（178 正 121 反），测试集 67 条（47 正 20 反），21 个特征。

| 弱分类器个数 $`M`$ | 训练错误率 | 测试错误率 | 训练集 AUC（`plotROC` 输出） |
|:---:|:---:|:---:|:---:|
| 1 | 0.284 | 0.269 | 0.650 |
| 10 | 0.231 | 0.239 | 0.859 |
| **50** | 0.187 | **0.209** | 0.895 |
| 100 | 0.191 | 0.224 | 0.907 |
| 500 | 0.157 | 0.254 | 0.935 |
| 1000 | 0.140 | 0.313 | 0.946 |

错误率与书中表 7-1 一致。可以看到：

- **训练错误率和训练集 AUC 随 $`M`$ 持续改善**，与第 5 节的结论相符。
- **测试错误率在 $`M = 50`$ 附近最低，之后反而上升**，这是过拟合。第 7 节提到的噪声敏感性是原因之一。
- $`M = 1`$ 时 AUC 一栏的数值受得分相同的影响，见第 8.6 节。

从每轮的系数也能看出"越往后越难"：第 1 轮的树桩 $`\varepsilon_1 = 0.284`$、$`\alpha_1 = 0.462`$；到第 50 轮 $`\varepsilon_{50} = 0.473`$、$`\alpha_{50} = 0.054`$，已经非常接近随机猜测。取消 `adaboost.py` 末尾 `#print(classifierArr)` 的注释可以看到每个树桩的 `alpha`。

50 个弱分类器时训练集上的 ROC 曲线见页首右图，AUC = 0.895。

## 11. 项目结构与运行方法

```
.
├── adaboost.py              # 全部算法：单层决策树、AdaBoost 训练与预测、ROC 曲线
├── roc_auc_demo.py          # 用 9 个样本分步演示 ROC / AUC 的计算，生成 images/roc_auc_demo.png
├── Ch07.ipynb               # 交互式 notebook
├── horseColicTraining2.txt  # 马疝病训练集（299 条，21 个特征，标签 ±1）
├── horseColicTest2.txt      # 马疝病测试集（67 条）
├── EXTRAS/                  # 书中画示意图的辅助脚本
├── images/                  # README 用图（images/math/ 为自动生成的公式 SVG）
├── README.src.md            # README 源文件（公式为 LaTeX，修改请编辑此文件）
└── tools/
    └── render_math.mjs      # 把 README.src.md 中的公式渲染成 SVG 并生成 README.md
```

README 中的公式是用 MathJax 在本地渲染好的 SVG 图片，这样浏览器的网页翻译不会破坏公式。修改 README 时编辑 `README.src.md`，然后运行：

```bash
cd tools && npm install && node render_math.mjs
```

**依赖**：Python 3、NumPy（已兼容 NumPy 2）、Matplotlib。

```bash
pip install numpy matplotlib
```

**运行**：

```bash
# 在马疝病数据上训练 50 个树桩，打印测试错误率，然后弹出训练集 ROC 曲线并打印 AUC
python adaboost.py

# 生成 ROC / AUC 分步演示图
python roc_auc_demo.py
```

- 修改弱分类器个数：改 `adaboost.py` 末尾 `adaBoostTrainDS(datArr, labelArr, 50)` 的第三个参数。
- 运行玩具数据：取消 `adaboost.py` 末尾 `loadSimpData` 那一段的注释。
- `buildStump` 会打印每一个候选树桩的加权错误率，输出很长；$`M`$ 较大时建议先注释掉其中的 `print`。
- 数据路径相对于脚本所在目录解析，可以从任意工作目录运行。

## 12. 参考资料与致谢

- Peter Harrington. *Machine Learning in Action*. Manning, 2012. 第 7 章。本项目代码基于该书的配套源码（Python 3 移植版），并做了 NumPy 2 兼容、路径修复和 ROC / AUC 演示等改动。
- Yoav Freund, Robert E. Schapire. *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*. Journal of Computer and System Sciences, 55(1): 119–139, 1997.
- Robert E. Schapire, Yoram Singer. *Improved Boosting Algorithms Using Confidence-rated Predictions*. Machine Learning, 37(3): 297–336, 1999.
- Jerome Friedman, Trevor Hastie, Robert Tibshirani. *Additive Logistic Regression: A Statistical View of Boosting*. The Annals of Statistics, 28(2): 337–407, 2000.
- Tom Fawcett. *An Introduction to ROC Analysis*. Pattern Recognition Letters, 27(8): 861–874, 2006.
- 李航.《统计学习方法》第 8 章「提升方法」。
