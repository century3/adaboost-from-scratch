<!-- 本文件由 tools/render_math.mjs 根据 README.src.md 自动生成，请编辑 README.src.md -->

# AdaBoost from Scratch —— AdaBoost 的数学原理、实现与 ROC/AUC 图解

本项目是《机器学习实战》(*Machine Learning in Action*, Peter Harrington) 第 7 章「利用 AdaBoost 元算法提高分类性能」的 Python 3 实现与扩展：

- 用纯 NumPy 从零实现 **单层决策树（decision stump）** 和 **AdaBoost**；
- 在 5 个点的玩具数据上逐轮手算，在马疝病数据上观察弱分类器个数对训练 / 测试错误率的影响；
- 实现 **ROC 曲线** 的绘制与 **AUC** 的计算，并用 9 个样本的小例子把每一步画出来；
- 本 README 推导 AdaBoost 的数学原理：算法流程 → 指数损失下的前向分步推导（<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/29ab8b950533-dark.svg"><img src="images/math/29ab8b950533.svg" alt="\alpha" align="middle"></picture> 和权重更新公式从哪来）→ 训练误差上界 → 对数几率解释 → ROC / AUC，并把每个公式对应到代码。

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

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/90a35064d22c-dark.svg"><img src="images/math/90a35064d22c.svg" alt="\mathcal{D} = \{(\mathbf{x}_1, y_1), \dots, (\mathbf{x}_N, y_N)\},\qquad \mathbf{x}_i \in \mathbb{R}^n,\; y_i \in \{-1, +1\}"></picture></p>

**集成学习**（书中称"元算法"）不去寻找一个很强的分类器，而是把多个分类器组合起来。主要有两条路线：

| | Bagging | Boosting |
|---|---|---|
| 训练方式 | 有放回抽样得到多份数据，**并行**训练 | **串行**训练，每个新分类器重点关注之前分错的样本 |
| 组合方式 | 等权投票 | **加权**投票，权重取决于各分类器的表现 |
| 主要作用 | 降低方差 | 降低偏差 |
| 代表算法 | 随机森林 | AdaBoost、梯度提升树 |

**弱分类器**指只比随机猜测好一点的分类器（二分类错误率略低于 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/681bbd8c47b9-dark.svg"><img src="images/math/681bbd8c47b9.svg" alt="\tfrac12" align="middle"></picture>）。Boosting 要回答的问题是：能不能把一堆弱分类器"提升"成一个强分类器？AdaBoost（Adaptive Boosting，Freund 与 Schapire 提出）给出了第一个实用的肯定答案。它的最终分类器是弱分类器的加权和再取符号：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/d9ce04a58d8a-dark.svg"><img src="images/math/d9ce04a58d8a.svg" alt="F_M(\mathbf{x}) = \sum_{m=1}^{M}\alpha_m G_m(\mathbf{x}),\qquad H(\mathbf{x}) = \mathrm{sign}\big(F_M(\mathbf{x})\big)"></picture></p>

其中 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/436dbfa1ae24-dark.svg"><img src="images/math/436dbfa1ae24.svg" alt="G_m(\mathbf{x}) \in \{-1,+1\}" align="middle"></picture> 是第 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/40febc1184c2-dark.svg"><img src="images/math/40febc1184c2.svg" alt="m" align="middle"></picture> 个弱分类器，<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> 是它的话语权。整个算法只需要回答两个问题：

1. 每一轮怎么训练 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8083850948cc-dark.svg"><img src="images/math/8083850948cc.svg" alt="G_m" align="middle"></picture>，才能让它和前面的分类器**互补**？—— 给样本加权重，分错的样本权重变大。
2. 系数 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> 怎么定？—— 错误率越低，<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> 越大。

标签取 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/298dfbd4a3f8-dark.svg"><img src="images/math/298dfbd4a3f8.svg" alt="\pm1" align="middle"></picture> 而不是 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2c446791b22f-dark.svg"><img src="images/math/2c446791b22f.svg" alt="0/1" align="middle"></picture>，是为了让"分类正确"可以统一写成 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8d7840d51f9b-dark.svg"><img src="images/math/8d7840d51f9b.svg" alt="y_i G(\mathbf{x}_i) = +1" align="middle"></picture>、"分类错误"写成 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/809692653a47-dark.svg"><img src="images/math/809692653a47.svg" alt="y_i G(\mathbf{x}_i) = -1" align="middle"></picture>，后面的推导全靠这一点。

> **记号**：本文用 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/65c23de62a61-dark.svg"><img src="images/math/65c23de62a61.svg" alt="N" align="middle"></picture> 表示样本数、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4e82dfb0e54b-dark.svg"><img src="images/math/4e82dfb0e54b.svg" alt="n" align="middle"></picture> 表示特征数、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/82b1bc1911ae-dark.svg"><img src="images/math/82b1bc1911ae.svg" alt="M" align="middle"></picture> 表示弱分类器个数、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/40febc1184c2-dark.svg"><img src="images/math/40febc1184c2.svg" alt="m" align="middle"></picture> 表示第几轮。注意代码里样本数叫 `m`、轮数叫 `numIt`。

## 2. 弱分类器：单层决策树

单层决策树（decision stump，树桩）只看**一个特征**、只切**一刀**：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c6785938171b-dark.svg"><img src="images/math/c6785938171b.svg" alt="G(\mathbf{x};\, j, \theta, \mathtt{lt}) = \begin{cases} -1, &amp; x_j \le \theta \\ +1, &amp; x_j &gt; \theta \end{cases} \qquad\qquad G(\mathbf{x};\, j, \theta, \mathtt{gt}) = \begin{cases} -1, &amp; x_j &gt; \theta \\ +1, &amp; x_j \le \theta \end{cases}"></picture></p>

它有三个参数：用哪个特征 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/176386157f95-dark.svg"><img src="images/math/176386157f95.svg" alt="j" align="middle"></picture>（代码中的 `dim`）、阈值 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/a84d5b123878-dark.svg"><img src="images/math/a84d5b123878.svg" alt="\theta" align="middle"></picture>（`thresh`）、哪一侧判为 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6f5552bc6101-dark.svg"><img src="images/math/6f5552bc6101.svg" alt="-1" align="middle"></picture>（`ineq`，取 `'lt'` 或 `'gt'`）。

**带权重的训练。** 给定样本上的一个权重分布 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/9b05f2a7c9fb-dark.svg"><img src="images/math/9b05f2a7c9fb.svg" alt="D(i)" align="middle"></picture>（<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/52eda6cbdd4c-dark.svg"><img src="images/math/52eda6cbdd4c.svg" alt="D(i)\ge 0" align="middle"></picture>，<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/dcf89533fbb8-dark.svg"><img src="images/math/dcf89533fbb8.svg" alt="\sum_i D(i) = 1" align="middle"></picture>），树桩的**加权错误率**是分错样本的权重之和：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/87d9c9d6e380-dark.svg"><img src="images/math/87d9c9d6e380.svg" alt="\varepsilon(G) = \sum_{i=1}^{N} D(i)\,\mathbb{I}\big[G(\mathbf{x}_i) \ne y_i\big]"></picture></p>

其中 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/22b67df571df-dark.svg"><img src="images/math/22b67df571df.svg" alt="\mathbb{I}[\cdot]" align="middle"></picture> 是指示函数（条件成立取 1，否则取 0）。`buildStump` 用穷举法寻找加权错误率最小的树桩：对每个特征 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/176386157f95-dark.svg"><img src="images/math/176386157f95.svg" alt="j" align="middle"></picture>，记它在训练集上的最小值和最大值为 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/eaa1c3781ae7-dark.svg"><img src="images/math/eaa1c3781ae7.svg" alt="a_j" align="middle"></picture>、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/02cc41d3df5a-dark.svg"><img src="images/math/02cc41d3df5a.svg" alt="b_j" align="middle"></picture>，把取值范围等分成 10 份，

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/0bdd278e5193-dark.svg"><img src="images/math/0bdd278e5193.svg" alt="\theta = a_j + k\cdot\frac{b_j - a_j}{10},\qquad k = -1, 0, 1, \dots, 10"></picture></p>

每个阈值再试 `lt`、`gt` 两个方向，一共 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/47f223b11923-dark.svg"><img src="images/math/47f223b11923.svg" alt="n \times 12 \times 2" align="middle"></picture> 个候选（玩具数据 48 个，马疝病数据 504 个）。两点说明：

- <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/7f52f1d4a783-dark.svg"><img src="images/math/7f52f1d4a783.svg" alt="k=-1" align="middle"></picture> 时阈值低于所有样本，树桩退化成**常数分类器**（`lt` 全判 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/205acddc9750-dark.svg"><img src="images/math/205acddc9750.svg" alt="+1" align="middle"></picture>，`gt` 全判 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6f5552bc6101-dark.svg"><img src="images/math/6f5552bc6101.svg" alt="-1" align="middle"></picture>）。第 6 节的第三轮选中的就是这样一个树桩。
- 同一组 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/92f54fabe0e4-dark.svg"><img src="images/math/92f54fabe0e4.svg" alt="(j, \theta)" align="middle"></picture> 下，`lt` 和 `gt` 的输出恰好相反，错误率分别是 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6eb36daebcaa-dark.svg"><img src="images/math/6eb36daebcaa.svg" alt="\varepsilon" align="middle"></picture> 和 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2c5655170722-dark.svg"><img src="images/math/2c5655170722.svg" alt="1-\varepsilon" align="middle"></picture>。所以搜索到的最小加权错误率一定满足 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6d9e6532a81b-dark.svg"><img src="images/math/6d9e6532a81b.svg" alt="\varepsilon \le \tfrac12" align="middle"></picture>。

## 3. AdaBoost 算法流程

**输入**：训练集 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/a6b88da88c28-dark.svg"><img src="images/math/a6b88da88c28.svg" alt="\mathcal{D}" align="middle"></picture>，轮数 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/82b1bc1911ae-dark.svg"><img src="images/math/82b1bc1911ae.svg" alt="M" align="middle"></picture>。

**第 1 步**：初始化样本权重为均匀分布

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/36620912f4e5-dark.svg"><img src="images/math/36620912f4e5.svg" alt="D_1(i) = \frac{1}{N},\qquad i = 1,\dots,N"></picture></p>

**第 2 步**：对 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c7b08c8ed3eb-dark.svg"><img src="images/math/c7b08c8ed3eb.svg" alt="m = 1, 2, \dots, M" align="middle"></picture> 依次执行

(a) 在权重 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/9f0a458f63b9-dark.svg"><img src="images/math/9f0a458f63b9.svg" alt="D_m" align="middle"></picture> 下训练弱分类器，并计算它的加权错误率：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/7fe4a0579b68-dark.svg"><img src="images/math/7fe4a0579b68.svg" alt="G_m = \arg\min_{G}\sum_{i=1}^{N} D_m(i)\,\mathbb{I}\big[G(\mathbf{x}_i)\ne y_i\big],\qquad \varepsilon_m = \sum_{i=1}^{N} D_m(i)\,\mathbb{I}\big[G_m(\mathbf{x}_i)\ne y_i\big]"></picture></p>

(b) 计算该分类器的系数：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/0231f613b023-dark.svg"><img src="images/math/0231f613b023.svg" alt="\boxed{\;\alpha_m = \frac{1}{2}\ln\frac{1-\varepsilon_m}{\varepsilon_m}\;}"></picture></p>

(c) 更新样本权重，分对的缩小、分错的放大，然后归一化：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/98d58ffe0f1f-dark.svg"><img src="images/math/98d58ffe0f1f.svg" alt="\boxed{\;D_{m+1}(i) = \frac{D_m(i)\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)}{Z_m}\;},\qquad Z_m = \sum_{i=1}^{N} D_m(i)\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)"></picture></p>

即

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/55e29a04b06f-dark.svg"><img src="images/math/55e29a04b06f.svg" alt="D_{m+1}(i) \propto D_m(i)\times\begin{cases} e^{-\alpha_m}, &amp; G_m(\mathbf{x}_i) = y_i \\ e^{+\alpha_m}, &amp; G_m(\mathbf{x}_i) \ne y_i \end{cases}"></picture></p>

(d) 累加得分 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/f590fe6073c9-dark.svg"><img src="images/math/f590fe6073c9.svg" alt="F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \alpha_m G_m(\mathbf{x})" align="middle"></picture>（<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c27a0af59905-dark.svg"><img src="images/math/c27a0af59905.svg" alt="F_0 = 0" align="middle"></picture>）。如果 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/bd6e77266740-dark.svg"><img src="images/math/bd6e77266740.svg" alt="\mathrm{sign}(F_m)" align="middle"></picture> 在训练集上已经全对，提前结束。

**第 3 步**：输出 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/727229c9dc75-dark.svg"><img src="images/math/727229c9dc75.svg" alt="H(\mathbf{x}) = \mathrm{sign}\big(F_M(\mathbf{x})\big)" align="middle"></picture>。

关于系数 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> 的几点观察：

| 加权错误率 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8da57a4dc3ce-dark.svg"><img src="images/math/8da57a4dc3ce.svg" alt="\varepsilon_m" align="middle"></picture> | 系数 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> | 含义 |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/9fb790311dbc-dark.svg"><img src="images/math/9fb790311dbc.svg" alt="\to 0" align="middle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/555e8b1d1b3f-dark.svg"><img src="images/math/555e8b1d1b3f.svg" alt="\to +\infty" align="middle"></picture> | 几乎不犯错的分类器话语权极大（代码用 `max(error, 1e-16)` 防止除零） |
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/520883e94e95-dark.svg"><img src="images/math/520883e94e95.svg" alt="0.2" align="middle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6a8085c82a34-dark.svg"><img src="images/math/6a8085c82a34.svg" alt="\tfrac12\ln 4 \approx 0.693" align="middle"></picture> | |
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/50ac038af00d-dark.svg"><img src="images/math/50ac038af00d.svg" alt="0.4" align="middle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/fc15ed3a6451-dark.svg"><img src="images/math/fc15ed3a6451.svg" alt="\tfrac12\ln 1.5 \approx 0.203" align="middle"></picture> | |
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/641016d8bef6-dark.svg"><img src="images/math/641016d8bef6.svg" alt="0.5" align="middle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/34ada2c0f15b-dark.svg"><img src="images/math/34ada2c0f15b.svg" alt="0" align="middle"></picture> | 等同随机猜测，没有话语权，权重也不再变化 |

这两个带框的公式为什么长这样？下一节给出推导。

## 4. 数学推导：前向分步算法与指数损失

AdaBoost 等价于：**用前向分步算法（forward stagewise additive modeling）最小化指数损失**。<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> 的公式和权重更新公式都是这个优化问题的直接结果，没有任何人为设定的成分。

### 4.1 加法模型与指数损失

模型是弱分类器的线性组合 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/5c60f4d79659-dark.svg"><img src="images/math/5c60f4d79659.svg" alt="F_M(\mathbf{x}) = \sum_{m}\alpha_m G_m(\mathbf{x})" align="middle"></picture>，损失函数取**指数损失**

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/616286ba1082-dark.svg"><img src="images/math/616286ba1082.svg" alt="L\big(y, F(\mathbf{x})\big) = \exp\big(-y\,F(\mathbf{x})\big)"></picture></p>

乘积 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/11dcc05438b2-dark.svg"><img src="images/math/11dcc05438b2.svg" alt="y F(\mathbf{x})" align="middle"></picture> 称为**间隔**（margin）：分对时为正，分错时为负。分对且 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/b8a04b554e07-dark.svg"><img src="images/math/b8a04b554e07.svg" alt="\lvert F\rvert" align="middle"></picture> 很大时损失接近 0；分错时损失大于 1，并且随 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/b8a04b554e07-dark.svg"><img src="images/math/b8a04b554e07.svg" alt="\lvert F\rvert" align="middle"></picture> 指数增长。指数损失是 0-1 损失的一个光滑上界：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/905db3254a18-dark.svg"><img src="images/math/905db3254a18.svg" alt="\mathbb{I}\big[\mathrm{sign}(F(\mathbf{x})) \ne y\big] \;\le\; \exp\big(-y\,F(\mathbf{x})\big)"></picture></p>

同时优化所有的 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8c73384a5689-dark.svg"><img src="images/math/8c73384a5689.svg" alt="(\alpha_m, G_m)" align="middle"></picture> 太难。前向分步算法采用贪心策略：**每一轮只新增一项，前面的保持不动**。

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/417878a77fbb-dark.svg"><img src="images/math/417878a77fbb.svg" alt="(\alpha_m, G_m) = \arg\min_{\alpha,\,G}\;\sum_{i=1}^{N}\exp\Big(-y_i\big[F_{m-1}(\mathbf{x}_i) + \alpha\,G(\mathbf{x}_i)\big]\Big)"></picture></p>

### 4.2 样本权重从哪来

把指数拆开：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2bcdfe5f4e6e-dark.svg"><img src="images/math/2bcdfe5f4e6e.svg" alt="\exp\Big(-y_i\big[F_{m-1}(\mathbf{x}_i) + \alpha\,G(\mathbf{x}_i)\big]\Big) = \underbrace{\exp\big(-y_i F_{m-1}(\mathbf{x}_i)\big)}_{\bar{w}_{mi}}\cdot\exp\big(-\alpha\,y_i G(\mathbf{x}_i)\big)"></picture></p>

第一个因子 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/dc6d8850fc5f-dark.svg"><img src="images/math/dc6d8850fc5f.svg" alt="\bar{w}_{mi}" align="middle"></picture> 与本轮要求的 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/29ab8b950533-dark.svg"><img src="images/math/29ab8b950533.svg" alt="\alpha" align="middle"></picture>、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2af1c9aa3fdb-dark.svg"><img src="images/math/2af1c9aa3fdb.svg" alt="G" align="middle"></picture> 无关，是个常数。把它归一化：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/e0fbfba5aaad-dark.svg"><img src="images/math/e0fbfba5aaad.svg" alt="D_m(i) = \frac{\bar{w}_{mi}}{W_m},\qquad W_m = \sum_{j=1}^{N}\bar{w}_{mj}"></picture></p>

这就是样本权重。它的含义很直接：**样本的权重 = 该样本在当前模型 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/06e4616ae494-dark.svg"><img src="images/math/06e4616ae494.svg" alt="F_{m-1}" align="middle"></picture> 下的指数损失**。被分得越错，权重越大。由 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c27a0af59905-dark.svg"><img src="images/math/c27a0af59905.svg" alt="F_0 = 0" align="middle"></picture> 得 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/425fd646ae17-dark.svg"><img src="images/math/425fd646ae17.svg" alt="\bar{w}_{1i} = 1" align="middle"></picture>，所以 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/884a99196bb4-dark.svg"><img src="images/math/884a99196bb4.svg" alt="D_1(i) = 1/N" align="middle"></picture>，正是算法的初始化。

于是本轮的目标变成

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/3cc5a1e9fdc1-dark.svg"><img src="images/math/3cc5a1e9fdc1.svg" alt="(\alpha_m, G_m) = \arg\min_{\alpha,\,G}\; W_m\sum_{i=1}^{N} D_m(i)\,\exp\big(-\alpha\,y_i G(\mathbf{x}_i)\big)"></picture></p>

### 4.3 最优的 G：最小化加权错误率

由于 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/05e78e086b5e-dark.svg"><img src="images/math/05e78e086b5e.svg" alt="y_i G(\mathbf{x}_i)" align="middle"></picture> 只取 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/205acddc9750-dark.svg"><img src="images/math/205acddc9750.svg" alt="+1" align="middle"></picture>（分对）或 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6f5552bc6101-dark.svg"><img src="images/math/6f5552bc6101.svg" alt="-1" align="middle"></picture>（分错），求和可以按"分对 / 分错"拆成两组：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6e93ed1cbb96-dark.svg"><img src="images/math/6e93ed1cbb96.svg" alt="\sum_{i=1}^{N} D_m(i)\,e^{-\alpha y_i G(\mathbf{x}_i)} = e^{-\alpha}\!\!\sum_{G(\mathbf{x}_i) = y_i}\!\! D_m(i) \;+\; e^{\alpha}\!\!\sum_{G(\mathbf{x}_i)\ne y_i}\!\! D_m(i) = (1-\varepsilon)\,e^{-\alpha} + \varepsilon\,e^{\alpha}"></picture></p>

其中 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/b895c43a33c1-dark.svg"><img src="images/math/b895c43a33c1.svg" alt="\varepsilon = \sum_i D_m(i)\,\mathbb{I}[G(\mathbf{x}_i)\ne y_i]" align="middle"></picture> 是 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2af1c9aa3fdb-dark.svg"><img src="images/math/2af1c9aa3fdb.svg" alt="G" align="middle"></picture> 的加权错误率。整理成

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/f7008e549ba4-dark.svg"><img src="images/math/f7008e549ba4.svg" alt="(1-\varepsilon)\,e^{-\alpha} + \varepsilon\,e^{\alpha} = e^{-\alpha} + \big(e^{\alpha} - e^{-\alpha}\big)\,\varepsilon"></picture></p>

对任意 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/9937bdc4e595-dark.svg"><img src="images/math/9937bdc4e595.svg" alt="\alpha &gt; 0" align="middle"></picture> 都有 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/0b7ad0184d8d-dark.svg"><img src="images/math/0b7ad0184d8d.svg" alt="e^{\alpha} - e^{-\alpha} &gt; 0" align="middle"></picture>，所以**不管 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/29ab8b950533-dark.svg"><img src="images/math/29ab8b950533.svg" alt="\alpha" align="middle"></picture> 取多少，最优的 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2af1c9aa3fdb-dark.svg"><img src="images/math/2af1c9aa3fdb.svg" alt="G" align="middle"></picture> 都是加权错误率最小的那个**。这正是 `buildStump` 做的事。

### 4.4 最优的 α

把 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8083850948cc-dark.svg"><img src="images/math/8083850948cc.svg" alt="G_m" align="middle"></picture> 和它的错误率 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8da57a4dc3ce-dark.svg"><img src="images/math/8da57a4dc3ce.svg" alt="\varepsilon_m" align="middle"></picture> 代入，剩下一个关于 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/29ab8b950533-dark.svg"><img src="images/math/29ab8b950533.svg" alt="\alpha" align="middle"></picture> 的一元函数：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c2092b879f15-dark.svg"><img src="images/math/c2092b879f15.svg" alt="g(\alpha) = (1-\varepsilon_m)\,e^{-\alpha} + \varepsilon_m\,e^{\alpha}"></picture></p>

令导数为零：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/badc57eaa66f-dark.svg"><img src="images/math/badc57eaa66f.svg" alt="g'(\alpha) = -(1-\varepsilon_m)\,e^{-\alpha} + \varepsilon_m\,e^{\alpha} = 0 \;\;\Longrightarrow\;\; e^{2\alpha} = \frac{1-\varepsilon_m}{\varepsilon_m} \;\;\Longrightarrow\;\; \boxed{\;\alpha_m = \frac{1}{2}\ln\frac{1-\varepsilon_m}{\varepsilon_m}\;}"></picture></p>

二阶导 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ccad5b157f10-dark.svg"><img src="images/math/ccad5b157f10.svg" alt="g''(\alpha) = g(\alpha) &gt; 0" align="middle"></picture>，所以这是最小值点。把 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/d4c020c1491a-dark.svg"><img src="images/math/d4c020c1491a.svg" alt="e^{\alpha_m} = \sqrt{(1-\varepsilon_m)/\varepsilon_m}" align="middle"></picture> 代回，得到最小值

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/5c9a18ce22c2-dark.svg"><img src="images/math/5c9a18ce22c2.svg" alt="g(\alpha_m) = (1-\varepsilon_m)\sqrt{\frac{\varepsilon_m}{1-\varepsilon_m}} + \varepsilon_m\sqrt{\frac{1-\varepsilon_m}{\varepsilon_m}} = 2\sqrt{\varepsilon_m(1-\varepsilon_m)}"></picture></p>

### 4.5 权重更新公式

下一轮的未归一化权重按定义是

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/f410bf6dbeff-dark.svg"><img src="images/math/f410bf6dbeff.svg" alt="\bar{w}_{m+1,i} = \exp\big(-y_i F_m(\mathbf{x}_i)\big) = \exp\big(-y_i F_{m-1}(\mathbf{x}_i)\big)\cdot\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big) = \bar{w}_{mi}\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)"></picture></p>

两边归一化就得到算法中的更新公式，其中归一化因子

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/29ba47f2fce3-dark.svg"><img src="images/math/29ba47f2fce3.svg" alt="Z_m = \frac{W_{m+1}}{W_m} = \sum_{i=1}^{N} D_m(i)\,\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big) = g(\alpha_m) = 2\sqrt{\varepsilon_m(1-\varepsilon_m)}"></picture></p>

把 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6cea45f01aef-dark.svg"><img src="images/math/6cea45f01aef.svg" alt="e^{\pm\alpha_m}" align="middle"></picture> 和 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/57289010b82c-dark.svg"><img src="images/math/57289010b82c.svg" alt="Z_m" align="middle"></picture> 的表达式代进去，更新公式可以写成不含指数的形式：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/363026e8afcc-dark.svg"><img src="images/math/363026e8afcc.svg" alt="D_{m+1}(i) = \begin{cases} \dfrac{D_m(i)}{2\,(1-\varepsilon_m)}, &amp; G_m(\mathbf{x}_i) = y_i \\[2ex] \dfrac{D_m(i)}{2\,\varepsilon_m}, &amp; G_m(\mathbf{x}_i) \ne y_i \end{cases}"></picture></p>

由此得到一个重要性质。更新之后，被 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8083850948cc-dark.svg"><img src="images/math/8083850948cc.svg" alt="G_m" align="middle"></picture> 分错的样本的权重总和是

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/73e9db852e9f-dark.svg"><img src="images/math/73e9db852e9f.svg" alt="\sum_{G_m(\mathbf{x}_i)\ne y_i} D_{m+1}(i) = \frac{1}{2\,\varepsilon_m}\sum_{G_m(\mathbf{x}_i)\ne y_i} D_m(i) = \frac{\varepsilon_m}{2\,\varepsilon_m} = \frac{1}{2}"></picture></p>

也就是说，**在新权重 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/fe68cf1e3e1e-dark.svg"><img src="images/math/fe68cf1e3e1e.svg" alt="D_{m+1}" align="middle"></picture> 下，刚训练好的 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8083850948cc-dark.svg"><img src="images/math/8083850948cc.svg" alt="G_m" align="middle"></picture> 的加权错误率恰好是 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/681bbd8c47b9-dark.svg"><img src="images/math/681bbd8c47b9.svg" alt="\tfrac12" align="middle"></picture>**，等同于随机猜测。这迫使下一轮必须找一个与 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8083850948cc-dark.svg"><img src="images/math/8083850948cc.svg" alt="G_m" align="middle"></picture> 不同的分类器，这就是"互补"的数学含义。

## 5. 训练误差上界

把权重更新公式从第 1 轮连乘到第 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/82b1bc1911ae-dark.svg"><img src="images/math/82b1bc1911ae.svg" alt="M" align="middle"></picture> 轮：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/cf81484d7348-dark.svg"><img src="images/math/cf81484d7348.svg" alt="D_{M+1}(i) = D_1(i)\prod_{m=1}^{M}\frac{\exp\big(-\alpha_m y_i G_m(\mathbf{x}_i)\big)}{Z_m} = \frac{\exp\big(-y_i F_M(\mathbf{x}_i)\big)}{N\prod_{m=1}^{M} Z_m}"></picture></p>

对 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/9743da3722b5-dark.svg"><img src="images/math/9743da3722b5.svg" alt="i" align="middle"></picture> 求和，左边等于 1，于是

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/bca4ea16457a-dark.svg"><img src="images/math/bca4ea16457a.svg" alt="\frac{1}{N}\sum_{i=1}^{N}\exp\big(-y_i F_M(\mathbf{x}_i)\big) = \prod_{m=1}^{M} Z_m"></picture></p>

再利用"0-1 损失不超过指数损失"，得到最终分类器的训练错误率上界：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/cfbaa0744d73-dark.svg"><img src="images/math/cfbaa0744d73.svg" alt="\frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\big[H(\mathbf{x}_i)\ne y_i\big] \;\le\; \frac{1}{N}\sum_{i=1}^{N}\exp\big(-y_i F_M(\mathbf{x}_i)\big) = \prod_{m=1}^{M} Z_m = \prod_{m=1}^{M} 2\sqrt{\varepsilon_m(1-\varepsilon_m)}"></picture></p>

记 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/760fcad501c6-dark.svg"><img src="images/math/760fcad501c6.svg" alt="\gamma_m = \tfrac12 - \varepsilon_m" align="middle"></picture>，表示第 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/40febc1184c2-dark.svg"><img src="images/math/40febc1184c2.svg" alt="m" align="middle"></picture> 个弱分类器比随机猜测好多少。由 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/f277da19387b-dark.svg"><img src="images/math/f277da19387b.svg" alt="4\varepsilon_m(1-\varepsilon_m) = 1 - 4\gamma_m^2" align="middle"></picture> 和不等式 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ed49bb3ecf05-dark.svg"><img src="images/math/ed49bb3ecf05.svg" alt="1 - x \le e^{-x}" align="middle"></picture>：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/06b109b5e0ce-dark.svg"><img src="images/math/06b109b5e0ce.svg" alt="\prod_{m=1}^{M} Z_m = \prod_{m=1}^{M}\sqrt{1 - 4\gamma_m^2} \;\le\; \exp\Big(-2\sum_{m=1}^{M}\gamma_m^2\Big)"></picture></p>

这个结论说明了三件事：

1. **弱可以提升为强**：只要每个弱分类器都比随机猜测好一点（<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/a3853516f796-dark.svg"><img src="images/math/a3853516f796.svg" alt="\gamma_m \ge \gamma &gt; 0" align="middle"></picture>），训练错误率就不超过 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/3f207b84530e-dark.svg"><img src="images/math/3f207b84530e.svg" alt="e^{-2\gamma^2 M}" align="middle"></picture>，随轮数**指数下降**。
2. **<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> 的选择是在贪心地压低这个上界**：第 4.4 节求的正是让 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/57289010b82c-dark.svg"><img src="images/math/57289010b82c.svg" alt="Z_m" align="middle"></picture> 最小的 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/29ab8b950533-dark.svg"><img src="images/math/29ab8b950533.svg" alt="\alpha" align="middle"></picture>。
3. **自适应**：算法不需要事先知道 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/aabfd6fd61cf-dark.svg"><img src="images/math/aabfd6fd61cf.svg" alt="\gamma" align="middle"></picture>，每一轮根据实际的 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8da57a4dc3ce-dark.svg"><img src="images/math/8da57a4dc3ce.svg" alt="\varepsilon_m" align="middle"></picture> 自动调整，这就是名字里 "Adaptive" 的含义。

需要注意，这只是**训练**误差的结论。实际数据上，越往后 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8da57a4dc3ce-dark.svg"><img src="images/math/8da57a4dc3ce.svg" alt="\varepsilon_m" align="middle"></picture> 越接近 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/681bbd8c47b9-dark.svg"><img src="images/math/681bbd8c47b9.svg" alt="\tfrac12" align="middle"></picture>，下降会越来越慢，而测试误差可能反而上升（见第 10.2 节）。

## 6. 手算例子：五个点三轮迭代

`loadSimpData` 给出 5 个二维样本：

| 样本 | P0 | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/77ff7648cfde-dark.svg"><img src="images/math/77ff7648cfde.svg" alt="(x_1, x_2)" align="middle"></picture> | (1.0, 2.1) | (2.0, 1.1) | (1.3, 1.0) | (1.0, 1.0) | (2.0, 1.0) |
| 标签 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4aabca154c99-dark.svg"><img src="images/math/4aabca154c99.svg" alt="y" align="middle"></picture> | +1 | +1 | −1 | −1 | +1 |

任何单个树桩都至少分错 1 个点（错误率 0.2），但三个树桩加权组合后可以全部分对。`adaBoostTrainDS(datMat, classLabels, 9)` 运行 3 轮后因训练错误率为 0 提前停止：

![rounds](images/adaboost_rounds.png)

| 轮 | 选中的树桩 | 分错的点 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8da57a4dc3ce-dark.svg"><img src="images/math/8da57a4dc3ce.svg" alt="\varepsilon_m" align="middle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4687c441b007-dark.svg"><img src="images/math/4687c441b007.svg" alt="\alpha_m" align="middle"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/57289010b82c-dark.svg"><img src="images/math/57289010b82c.svg" alt="Z_m" align="middle"></picture> | 训练错误率 |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| 1 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/3dd2ab6b1bb8-dark.svg"><img src="images/math/3dd2ab6b1bb8.svg" alt="x_1 \le 1.3" align="middle"></picture> 判 −1 | P0 | 0.200 | 0.693 | 0.800 | 1/5 |
| 2 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/fbc85cd4f503-dark.svg"><img src="images/math/fbc85cd4f503.svg" alt="x_2 \le 1.0" align="middle"></picture> 判 −1 | P4 | 0.125 | 0.973 | 0.661 | 1/5 |
| 3 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8c6e651bd7eb-dark.svg"><img src="images/math/8c6e651bd7eb.svg" alt="x_1 \le 0.9" align="middle"></picture> 判 −1（即全判 +1） | P2、P3 | 0.143 | 0.896 | 0.700 | 0 |

每个点的权重和累加得分的变化：

| | P0 | P1 | P2 | P3 | P4 |
|---|:---:|:---:|:---:|:---:|:---:|
| 初始权重 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c2d1ebda0548-dark.svg"><img src="images/math/c2d1ebda0548.svg" alt="D_1" align="middle"></picture> | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| 第 1 轮后 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/975390598a71-dark.svg"><img src="images/math/975390598a71.svg" alt="D_2" align="middle"></picture> | **0.5** | 0.125 | 0.125 | 0.125 | 0.125 |
| 第 2 轮后 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ff45a35a079d-dark.svg"><img src="images/math/ff45a35a079d.svg" alt="D_3" align="middle"></picture> | 0.286 | 0.071 | 0.071 | 0.071 | **0.5** |
| 第 3 轮后 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/82254befa055-dark.svg"><img src="images/math/82254befa055.svg" alt="D_4" align="middle"></picture> | 0.167 | 0.042 | **0.25** | **0.25** | 0.292 |
| 累加得分 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8e83c8a9e3ac-dark.svg"><img src="images/math/8e83c8a9e3ac.svg" alt="F_1" align="middle"></picture> | **−0.69** | +0.69 | −0.69 | −0.69 | +0.69 |
| 累加得分 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2a5a7bcc02c1-dark.svg"><img src="images/math/2a5a7bcc02c1.svg" alt="F_2" align="middle"></picture> | +0.28 | +1.67 | −1.67 | −1.67 | **−0.28** |
| 累加得分 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/7a24b555ccd5-dark.svg"><img src="images/math/7a24b555ccd5.svg" alt="F_3" align="middle"></picture> | +1.18 | +2.56 | −0.77 | −0.77 | +0.62 |

权重行中加粗的是该轮被分错的点（权重被放大）；得分行中加粗的是取符号后仍然分错的点。

**第 1 轮**逐步验算。初始权重都是 0.2，树桩只分错 P0：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ad3cac54a05e-dark.svg"><img src="images/math/ad3cac54a05e.svg" alt="\varepsilon_1 = 0.2,\qquad \alpha_1 = \frac12\ln\frac{0.8}{0.2} = \frac12\ln 4 \approx 0.693"></picture></p>

用第 4.5 节不含指数的更新公式：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/f1634be0090c-dark.svg"><img src="images/math/f1634be0090c.svg" alt="D_2(\mathrm{P0}) = \frac{0.2}{2\times 0.2} = 0.5,\qquad D_2(\mathrm{P1..P4}) = \frac{0.2}{2\times 0.8} = 0.125"></picture></p>

分错的 P0 独占一半权重，验证了"<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/5e0c31968c50-dark.svg"><img src="images/math/5e0c31968c50.svg" alt="G_1" align="middle"></picture> 在新权重下错误率恰为 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/681bbd8c47b9-dark.svg"><img src="images/math/681bbd8c47b9.svg" alt="\tfrac12" align="middle"></picture>"。

**第 2 轮**为了照顾权重最大的 P0，选了 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/fbc85cd4f503-dark.svg"><img src="images/math/fbc85cd4f503.svg" alt="x_2 \le 1.0" align="middle"></picture> 这一刀，代价是分错权重只有 0.125 的 P4，所以 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/225a2a1604c7-dark.svg"><img src="images/math/225a2a1604c7.svg" alt="\varepsilon_2 = 0.125" align="middle"></picture>，<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/5734d9481fb1-dark.svg"><img src="images/math/5734d9481fb1.svg" alt="\alpha_2 = \tfrac12\ln 7 \approx 0.973" align="middle"></picture>。

**第 3 轮**选中的是常数分类器"全判 +1"，分错两个反例（各 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/d2cc222ed0ce-dark.svg"><img src="images/math/d2cc222ed0ce.svg" alt="\tfrac1{14}" align="middle"></picture>），<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/00f25e6980b2-dark.svg"><img src="images/math/00f25e6980b2.svg" alt="\varepsilon_3 = \tfrac17" align="middle"></picture>，<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/d465a020247c-dark.svg"><img src="images/math/d465a020247c.svg" alt="\alpha_3 = \tfrac12\ln 6 \approx 0.896" align="middle"></picture>。它相当于给所有点的得分加一个偏置 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/83842909a4f0-dark.svg"><img src="images/math/83842909a4f0.svg" alt="+0.896" align="middle"></picture>，把 P4 从 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/22df0e0447e3-dark.svg"><img src="images/math/22df0e0447e3.svg" alt="-0.28" align="middle"></picture> 拉回正数。

最终分类器为

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/79a0e49bd302-dark.svg"><img src="images/math/79a0e49bd302.svg" alt="H(\mathbf{x}) = \mathrm{sign}\big(0.693\,G_1(\mathbf{x}) + 0.973\,G_2(\mathbf{x}) + 0.896\,G_3(\mathbf{x})\big)"></picture></p>

三条"一刀切"的直线组合出了阶梯形的决策边界（见页首左图）。

**验证第 5 节的上界**：<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/21a23b0a779e-dark.svg"><img src="images/math/21a23b0a779e.svg" alt="\prod Z_m" align="middle"></picture> 依次为 0.800、0.529、0.370，对应的实际训练错误率为 0.2、0.2、0，上界每一轮都成立。

## 7. 统计视角：累加得分是对数几率

指数损失最小化时，<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/3fd9ce4886c2-dark.svg"><img src="images/math/3fd9ce4886c2.svg" alt="F(\mathbf{x})" align="middle"></picture> 会收敛到什么？固定 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/86b13f147901-dark.svg"><img src="images/math/86b13f147901.svg" alt="\mathbf{x}" align="middle"></picture>，记 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/55615a039927-dark.svg"><img src="images/math/55615a039927.svg" alt="p = P(y=+1\mid\mathbf{x})" align="middle"></picture>，期望损失为

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/f6d06d1c99cf-dark.svg"><img src="images/math/f6d06d1c99cf.svg" alt="\mathbb{E}\big[e^{-yF(\mathbf{x})}\mid\mathbf{x}\big] = p\,e^{-F(\mathbf{x})} + (1-p)\,e^{F(\mathbf{x})}"></picture></p>

对 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ccf00516129d-dark.svg"><img src="images/math/ccf00516129d.svg" alt="F" align="middle"></picture> 求导并令其为零：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ad18a3fa6da2-dark.svg"><img src="images/math/ad18a3fa6da2.svg" alt="-p\,e^{-F} + (1-p)\,e^{F} = 0\;\;\Longrightarrow\;\; \boxed{\;F^{\star}(\mathbf{x}) = \frac12\ln\frac{P(y=+1\mid\mathbf{x})}{P(y=-1\mid\mathbf{x})}\;}"></picture></p>

即 **<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ccf00516129d-dark.svg"><img src="images/math/ccf00516129d.svg" alt="F" align="middle"></picture> 是对数几率（log-odds）的一半**。由此可以得出：

- <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ee520bd0dc1c-dark.svg"><img src="images/math/ee520bd0dc1c.svg" alt="\mathrm{sign}(F^{\star}) = +1" align="middle"></picture> 当且仅当 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/b7a26d8ed1e6-dark.svg"><img src="images/math/b7a26d8ed1e6.svg" alt="p &gt; \tfrac12" align="middle"></picture>，所以取符号得到的就是贝叶斯最优分类器。
- 反解得 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/291f24145ee3-dark.svg"><img src="images/math/291f24145ee3.svg" alt="P(y=+1\mid\mathbf{x}) = \dfrac{1}{1 + e^{-2F(\mathbf{x})}}" align="middle"></picture>，与第 5 章逻辑回归的 sigmoid 形式相同。区别在于逻辑回归假设对数几率是特征的线性函数，而 AdaBoost 用一堆树桩的和去拟合它。
- <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6dce43d2c85d-dark.svg"><img src="images/math/6dce43d2c85d.svg" alt="\lvert F(\mathbf{x})\rvert" align="middle"></picture> 越大表示越有把握。这就是代码把 `aggClassEst` 称为"预测强度"的原因，也是可以**用 0 以外的阈值去切它、画出 ROC 曲线**的依据。

两点提醒：

- 上面是总体意义下的最优解。有限样本上训练出的 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ccf00516129d-dark.svg"><img src="images/math/ccf00516129d.svg" alt="F" align="middle"></picture> 直接换算成概率往往校准得不好，但作为排序用的分数已经足够。
- 指数损失对分错的样本惩罚呈指数增长，噪声点、标错的点会获得越来越大的权重，因此 AdaBoost **对噪声和离群点比较敏感**。马疝病数据约有 30% 的缺失值（用 0 填充），第 10.2 节可以看到弱分类器超过 50 个后测试错误率开始上升。

## 8. ROC 曲线与 AUC

错误率把两种错误混为一谈。当两类样本数量不均衡、或两种错误的代价不同时，需要更细的评价工具。

### 8.1 混淆矩阵与两个比率

| | 预测为 +1 | 预测为 −1 | 合计 |
|---|---|---|---|
| **真实为 +1** | TP（真阳） | FN（假阴） | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/bea5c73b7712-dark.svg"><img src="images/math/bea5c73b7712.svg" alt="N_+" align="middle"></picture> |
| **真实为 −1** | FP（假阳） | TN（真阴） | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6e9ad389f5ba-dark.svg"><img src="images/math/6e9ad389f5ba.svg" alt="N_-" align="middle"></picture> |

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/bee85fb02e58-dark.svg"><img src="images/math/bee85fb02e58.svg" alt="\mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}} = \frac{\mathrm{TP}}{N_+},\qquad \mathrm{FPR} = \frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}} = \frac{\mathrm{FP}}{N_-}"></picture></p>

- **真阳率 TPR**（召回率）：所有真实正例中，被找出来的比例。
- **假阳率 FPR**：所有真实反例中，被冤枉成正例的比例。

两个比率的分母分别是各自类别的总数，互不相干。注意 FPR 不是"判为正的样本里有多少是错的"，那是 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/91f6bbf78100-dark.svg"><img src="images/math/91f6bbf78100.svg" alt="\mathrm{FP}/(\mathrm{TP}+\mathrm{FP})" align="middle"></picture>，即 1 − 精确率。

### 8.2 阈值扫描得到 ROC 曲线

分类器输出的是得分 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/931a29387693-dark.svg"><img src="images/math/931a29387693.svg" alt="s_i = F(\mathbf{x}_i)" align="middle"></picture>。选一个阈值 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/547217757219-dark.svg"><img src="images/math/547217757219.svg" alt="\tau" align="middle"></picture>，规定 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/340e1e3cf0b8-dark.svg"><img src="images/math/340e1e3cf0b8.svg" alt="s_i &gt; \tau" align="middle"></picture> 判正，否则判负（<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ccda7ae1f8fa-dark.svg"><img src="images/math/ccda7ae1f8fa.svg" alt="\mathrm{sign}" align="middle"></picture> 对应 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/a59fcc4eae0a-dark.svg"><img src="images/math/a59fcc4eae0a.svg" alt="\tau = 0" align="middle"></picture>）。每个阈值对应一对比率：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6daa33db56d0-dark.svg"><img src="images/math/6daa33db56d0.svg" alt="\mathrm{TPR}(\tau) = \frac{1}{N_+}\sum_{i:\,y_i=+1}\mathbb{I}[s_i &gt; \tau],\qquad \mathrm{FPR}(\tau) = \frac{1}{N_-}\sum_{j:\,y_j=-1}\mathbb{I}[s_j &gt; \tau]"></picture></p>

让 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/547217757219-dark.svg"><img src="images/math/547217757219.svg" alt="\tau" align="middle"></picture> 从 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/7dcb2d039066-dark.svg"><img src="images/math/7dcb2d039066.svg" alt="-\infty" align="middle"></picture> 变到 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/5ea2cdccd5c0-dark.svg"><img src="images/math/5ea2cdccd5c0.svg" alt="+\infty" align="middle"></picture>，点 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/aff3ca299a48-dark.svg"><img src="images/math/aff3ca299a48.svg" alt="\big(\mathrm{FPR}(\tau), \mathrm{TPR}(\tau)\big)" align="middle"></picture> 画出的轨迹就是 **ROC 曲线**：

- <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/7ef6fdb6a95c-dark.svg"><img src="images/math/7ef6fdb6a95c.svg" alt="\tau = -\infty" align="middle"></picture>：全部判正。正例全部命中（TPR = 1），反例全部被冤枉（FPR = 1），对应右上角 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2b68c70e3eb9-dark.svg"><img src="images/math/2b68c70e3eb9.svg" alt="(1, 1)" align="middle"></picture>。
- <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/de494775eaca-dark.svg"><img src="images/math/de494775eaca.svg" alt="\tau = +\infty" align="middle"></picture>：全部判负，对应左下角 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/908691679089-dark.svg"><img src="images/math/908691679089.svg" alt="(0, 0)" align="middle"></picture>。
- 理想分类器经过左上角 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/374868d58eae-dark.svg"><img src="images/math/374868d58eae.svg" alt="(0, 1)" align="middle"></picture>；随机猜测对应对角线。

### 8.3 plotROC 的画法

`plotROC` 从 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/24da50e2345c-dark.svg"><img src="images/math/24da50e2345c.svg" alt="(1,1)" align="middle"></picture> 出发往 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/305011a56c86-dark.svg"><img src="images/math/305011a56c86.svg" alt="(0,0)" align="middle"></picture> 倒着画。先把样本按得分**从小到大**排序（`argsort`，只按得分排，不看标签），然后阈值逐个越过样本。每越过一个样本，它就从"判正"变成"判负"：

| 被越过的样本的真实标签 | 变化 | 游标移动 |
|---|---|---|
| +1（正例） | TP 减 1，TPR 减 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/53188aba4484-dark.svg"><img src="images/math/53188aba4484.svg" alt="1/N_+" align="middle"></picture> | 向下一步 `yStep` |
| −1（反例） | FP 减 1，FPR 减 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/128fe2a5d12c-dark.svg"><img src="images/math/128fe2a5d12c.svg" alt="1/N_-" align="middle"></picture> | 向左一步 `xStep` |

向左是好事（少一个误报），向下是坏事（少一个命中）。好的分类器让反例得分低、正例得分高，所以会先一路向左、再一路向下，曲线贴近左上角。

下图用 9 个样本（4 正 5 反）演示了完整过程，由 `roc_auc_demo.py` 生成：

![roc demo](images/roc_auc_demo.png)

### 8.4 AUC 的计算

**AUC**（Area Under the Curve）是 ROC 曲线下方的面积。只有向左走时才扫出面积，每次是一个宽 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/128fe2a5d12c-dark.svg"><img src="images/math/128fe2a5d12c.svg" alt="1/N_-" align="middle"></picture>、高为当前 TPR 的小矩形。`plotROC` 先把这些高度累加到 `ySum`，最后统一乘宽度：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/a8f6305c5515-dark.svg"><img src="images/math/a8f6305c5515.svg" alt="\mathrm{AUC} = \sum_{j:\,y_j=-1}\frac{1}{N_-}\cdot\mathrm{TPR}_j = \mathtt{xStep}\times\mathtt{ySum}"></picture></p>

其中 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/cdf59330625b-dark.svg"><img src="images/math/cdf59330625b.svg" alt="\mathrm{TPR}_j" align="middle"></picture> 是越过第 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/176386157f95-dark.svg"><img src="images/math/176386157f95.svg" alt="j" align="middle"></picture> 个反例时游标的高度。上图的例子里 `ySum` <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/aaf59a8147f0-dark.svg"><img src="images/math/aaf59a8147f0.svg" alt="= 1 + 1 + 0.75 + 0.75 + 0.5 = 4" align="middle"></picture>，所以 AUC <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/46aaf7edf0f1-dark.svg"><img src="images/math/46aaf7edf0f1.svg" alt="= 4 \times 0.2 = 0.8" align="middle"></picture>。

### 8.5 AUC 的概率含义

越过反例 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/176386157f95-dark.svg"><img src="images/math/176386157f95.svg" alt="j" align="middle"></picture> 时，还没被越过的正例正是得分比它高的那些，所以当时的高度是

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/72d94ebfeda3-dark.svg"><img src="images/math/72d94ebfeda3.svg" alt="\mathrm{TPR}_j = \frac{1}{N_+}\sum_{i:\,y_i=+1}\mathbb{I}[s_i &gt; s_j]"></picture></p>

代入上式：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/983b0a878e8b-dark.svg"><img src="images/math/983b0a878e8b.svg" alt="\boxed{\;\mathrm{AUC} = \frac{1}{N_+ N_-}\sum_{i:\,y_i=+1}\;\sum_{j:\,y_j=-1}\mathbb{I}[s_i &gt; s_j] = P\big(s_+ &gt; s_-\big)\;}"></picture></p>

**AUC 等于"随机取一个正例和一个反例，正例得分更高"的概率**（即 Wilcoxon-Mann-Whitney 统计量）。例子中 4 × 5 = 20 个正反例对里有 16 对排序正确，<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/340cfb0ad5a5-dark.svg"><img src="images/math/340cfb0ad5a5.svg" alt="16/20 = 0.8" align="middle"></picture>，与面积法一致。

由这个含义可以看出 AUC 的几个性质：

- AUC = 1 表示排序完美，AUC = 0.5 相当于随机打分。
- AUC 只依赖得分的**相对顺序**，对得分做任何单调递增变换都不改变它。
- AUC 不依赖具体阈值，也不受正反例比例的影响，适合类别不均衡的场合。

### 8.6 得分相同的情况

如果一个正例和一个反例得分相同，标准定义按半对计算（ROC 曲线上对应一小段斜线）：

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="images/math/124495fa09dd-dark.svg"><img src="images/math/124495fa09dd.svg" alt="\mathrm{AUC} = \frac{1}{N_+ N_-}\sum_{i:\,y_i=+1}\;\sum_{j:\,y_j=-1}\Big(\mathbb{I}[s_i &gt; s_j] + \tfrac12\,\mathbb{I}[s_i = s_j]\Big)"></picture></p>

`plotROC` 没有处理这种情况，得分相同的样本按 `argsort` 给出的先后顺序走，结果会有偏差。弱分类器很少时影响明显：只有 1 个树桩时得分只有 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/baf8ee5f7884-dark.svg"><img src="images/math/baf8ee5f7884.svg" alt="\pm\alpha_1" align="middle"></picture> 两种取值，`plotROC` 在马疝病训练集上给出 0.650，而按标准定义是 0.678。弱分类器达到 10 个以后，得分相同的正反例对很少，两种算法在小数点后 3 位内一致。

## 9. 公式与代码对照表

| 数学对象 | 公式 | 代码位置（`adaboost.py`） |
|---|---|---|
| 样本权重 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c586920ac162-dark.svg"><img src="images/math/c586920ac162.svg" alt="D_m(i)" align="middle"></picture>，初始 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4ba7ebfb4324-dark.svg"><img src="images/math/4ba7ebfb4324.svg" alt="1/N" align="middle"></picture> | `D = mat(ones((m,1))/m)` |
| 单层决策树 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/18b4259cad06-dark.svg"><img src="images/math/18b4259cad06.svg" alt="G(\mathbf{x};\, j, \theta, \cdot)" align="middle"></picture> | `stumpClassify(dataMatrix, dimen, threshVal, threshIneq)` |
| 候选阈值 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c4fe30a99b44-dark.svg"><img src="images/math/c4fe30a99b44.svg" alt="\theta = a_j + k\,(b_j - a_j)/10" align="middle"></picture> | `buildStump` 中的 `threshVal` |
| 加权错误率 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/7fe6b8463867-dark.svg"><img src="images/math/7fe6b8463867.svg" alt="\varepsilon = \sum_i D(i)\,\mathbb{I}[G(\mathbf{x}_i)\ne y_i]" align="middle"></picture> | `weightedError = (D.T*errArr).item()` |
| 最优树桩 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/8b11f85f4758-dark.svg"><img src="images/math/8b11f85f4758.svg" alt="\arg\min_G \varepsilon(G)" align="middle"></picture> | `buildStump` 的三重循环，返回 `bestStump, minError, bestClasEst` |
| 分类器系数 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/7b681e5bbd7c-dark.svg"><img src="images/math/7b681e5bbd7c.svg" alt="\alpha_m = \tfrac12\ln\frac{1-\varepsilon_m}{\varepsilon_m}" align="middle"></picture> | `alpha = float(0.5*log((1.0-error)/max(error,1e-16)))` |
| 更新指数 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c418056c7dda-dark.svg"><img src="images/math/c418056c7dda.svg" alt="-\alpha_m y_i G_m(\mathbf{x}_i)" align="middle"></picture> | `expon = multiply(-1*alpha*mat(classLabels).T, classEst)` |
| 权重更新 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/74ce12c78b3a-dark.svg"><img src="images/math/74ce12c78b3a.svg" alt="D_m(i)\,e^{-\alpha_m y_i G_m(\mathbf{x}_i)}" align="middle"></picture> | `D = multiply(D, exp(expon))` |
| 归一化 | 除以 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/57289010b82c-dark.svg"><img src="images/math/57289010b82c.svg" alt="Z_m" align="middle"></picture> | `D = D/D.sum()` |
| 累加得分 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/3c4e2e56051b-dark.svg"><img src="images/math/3c4e2e56051b.svg" alt="F_m = F_{m-1} + \alpha_m G_m" align="middle"></picture> | `aggClassEst += alpha*classEst` |
| 训练错误率 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/cae3c8133ce6-dark.svg"><img src="images/math/cae3c8133ce6.svg" alt="\tfrac1N\sum_i\mathbb{I}[\mathrm{sign}(F_m(\mathbf{x}_i))\ne y_i]" align="middle"></picture> | `aggErrors`、`errorRate`（为 0 时 `break`） |
| 最终分类器 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/4bcb3c65250e-dark.svg"><img src="images/math/4bcb3c65250e.svg" alt="H(\mathbf{x}) = \mathrm{sign}(F_M(\mathbf{x}))" align="middle"></picture> | `adaClassify` |
| ROC 步长 | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/53188aba4484-dark.svg"><img src="images/math/53188aba4484.svg" alt="1/N_+" align="middle"></picture>、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/128fe2a5d12c-dark.svg"><img src="images/math/128fe2a5d12c.svg" alt="1/N_-" align="middle"></picture> | `plotROC` 中的 `yStep`、`xStep` |
| AUC | <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/6db1c8f5755d-dark.svg"><img src="images/math/6db1c8f5755d.svg" alt="\mathtt{xStep}\times\mathtt{ySum}" align="middle"></picture> | `ySum*xStep` |

`adaBoostTrainDS` 返回 `(weakClassArr, aggClassEst)`：前者是树桩列表，每个树桩是一个字典 `{'dim', 'thresh', 'ineq', 'alpha'}`；后者是训练集上的累加得分 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/65e36e0c7b24-dark.svg"><img src="images/math/65e36e0c7b24.svg" alt="F_M(\mathbf{x}_i)" align="middle"></picture>，用来画 ROC。

## 10. 实验结果

### 10.1 玩具数据（`loadSimpData`）

逐轮结果见第 6 节。训练得到 3 个树桩，系数分别为 0.693、0.973、0.896，训练错误率为 0。`adaClassify([[5, 5], [0, 0]], classifierArr)` 的输出是 `[[1.], [-1.]]`。

### 10.2 马疝病数据（`horseColicTraining2.txt` / `horseColicTest2.txt`）

与第 5 章相同的数据，只是标签由 0/1 改成了 −1/+1。训练集 299 条（178 正 121 反），测试集 67 条（47 正 20 反），21 个特征。

| 弱分类器个数 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/82b1bc1911ae-dark.svg"><img src="images/math/82b1bc1911ae.svg" alt="M" align="middle"></picture> | 训练错误率 | 测试错误率 | 训练集 AUC（`plotROC` 输出） |
|:---:|:---:|:---:|:---:|
| 1 | 0.284 | 0.269 | 0.650 |
| 10 | 0.231 | 0.239 | 0.859 |
| **50** | 0.187 | **0.209** | 0.895 |
| 100 | 0.191 | 0.224 | 0.907 |
| 500 | 0.157 | 0.254 | 0.935 |
| 1000 | 0.140 | 0.313 | 0.946 |

错误率与书中表 7-1 一致。可以看到：

- **训练错误率和训练集 AUC 随 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/82b1bc1911ae-dark.svg"><img src="images/math/82b1bc1911ae.svg" alt="M" align="middle"></picture> 持续改善**，与第 5 节的结论相符。
- **测试错误率在 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/e42ea5b52b3d-dark.svg"><img src="images/math/e42ea5b52b3d.svg" alt="M = 50" align="middle"></picture> 附近最低，之后反而上升**，这是过拟合。第 7 节提到的噪声敏感性是原因之一。
- <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/c5dc4b4cf282-dark.svg"><img src="images/math/c5dc4b4cf282.svg" alt="M = 1" align="middle"></picture> 时 AUC 一栏的数值受得分相同的影响，见第 8.6 节。

从每轮的系数也能看出"越往后越难"：第 1 轮的树桩 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/2a24d5050dba-dark.svg"><img src="images/math/2a24d5050dba.svg" alt="\varepsilon_1 = 0.284" align="middle"></picture>、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/ea74492c5002-dark.svg"><img src="images/math/ea74492c5002.svg" alt="\alpha_1 = 0.462" align="middle"></picture>；到第 50 轮 <picture><source media="(prefers-color-scheme: dark)" srcset="images/math/24b14fa49d38-dark.svg"><img src="images/math/24b14fa49d38.svg" alt="\varepsilon_{50} = 0.473" align="middle"></picture>、<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/be52c63ce46d-dark.svg"><img src="images/math/be52c63ce46d.svg" alt="\alpha_{50} = 0.054" align="middle"></picture>，已经非常接近随机猜测。取消 `adaboost.py` 末尾 `#print(classifierArr)` 的注释可以看到每个树桩的 `alpha`。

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
- `buildStump` 会打印每一个候选树桩的加权错误率，输出很长；<picture><source media="(prefers-color-scheme: dark)" srcset="images/math/82b1bc1911ae-dark.svg"><img src="images/math/82b1bc1911ae.svg" alt="M" align="middle"></picture> 较大时建议先注释掉其中的 `print`。
- 数据路径相对于脚本所在目录解析，可以从任意工作目录运行。

## 12. 参考资料与致谢

- Peter Harrington. *Machine Learning in Action*. Manning, 2012. 第 7 章。本项目代码基于该书的配套源码（Python 3 移植版），并做了 NumPy 2 兼容、路径修复和 ROC / AUC 演示等改动。
- Yoav Freund, Robert E. Schapire. *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*. Journal of Computer and System Sciences, 55(1): 119–139, 1997.
- Robert E. Schapire, Yoram Singer. *Improved Boosting Algorithms Using Confidence-rated Predictions*. Machine Learning, 37(3): 297–336, 1999.
- Jerome Friedman, Trevor Hastie, Robert Tibshirani. *Additive Logistic Regression: A Statistical View of Boosting*. The Annals of Statistics, 28(2): 337–407, 2000.
- Tom Fawcett. *An Introduction to ROC Analysis*. Pattern Recognition Letters, 27(8): 861–874, 2006.
- 李航.《统计学习方法》第 8 章「提升方法」。
