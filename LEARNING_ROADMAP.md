# AI 算法系统学习路线

这是一份面向通用学习者的知识地图与验收参考，不是固定日程，也不表示仓库已实现全部内容。先选一套主资源，再按问题补充原论文或官方文档。当前材料状态见 [LEARNING_PROGRESS.md](LEARNING_PROGRESS.md)，来源及许可见 [Resources/README.md](Resources/README.md)。

## 优先级与知识依赖

- **P0**：形成共同基础，需要能解释并完成指定核心推导/实现。
- **P1**：在共同基础上深化，需要能分析关键设计并选择代表实现。
- **P2**：按具体问题选择的深入方向，不要求全覆盖。
- 掌握证据依次包括：能解释、能推导/手算、能独立实现、能验证并分析误差、能复习后回答追问。材料存在不提升掌握等级。

Python/数组工具与基础数学 → 统计建模/传统 ML → 深度学习与训练 → Transformer → LLM 与多模态；概率与优化 → RL → 模型后训练。计算机基础、数值精度与并行计算支持训练理解。AI 综合编程贯穿全过程，论文阅读同步进行，Vibe Coding 独立实践。

本路线不安排数据结构题、竞赛编程、个人科研或具体求职事项，也不要求先学完所有模块才推进下一阶段。不新增大模型数据工程方向；Tokenizer、Dataset/DataLoader、Padding、Attention Mask、Chat Template 与 Label Mask 只作为训练必需基础。

增量依赖：PyTorch 执行机制 + GPU/集合通信基础 → 分布式训练与效率 → 训练框架实践；Transformer/LLM + KV Cache → 推理优化与框架 → 压缩与性能对照。LLM/VLM 评测贯穿模型训练与后训练。CS336 为大模型系统学习的重要主线，跳过数据工程专项；第 14—23 节细化新增训练、推理及工程能力，不替代前面的数学与算法基础。

## 1. Python、NumPy 与 PyTorch 基础

目录：[Python_Basis](Python_Basis/)。

PyTorch 采用独立任务驱动路线：[模块首页](Python_Basis/PyTorch/README.md)、[六阶段专项规划](Python_Basis/PyTorch/LEARNING_ROADMAP.md)、[专项进度](Python_Basis/PyTorch/LEARNING_PROGRESS.md)。先推导 Shape，再做 API 实验和独立练习，不重复其他学科的模型手撕。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 能解释语言对象机制，并独立完成可读的数组、张量和文件操作。 |
| 核心知识与优先级 | P0：基本语法、内置类型、控制流、函数、引用/拷贝、异常、模块、NumPy 广播/索引/向量化、PyTorch tensor/dtype/device/autograd。<br>P1：OOP、迭代器与生成器、装饰器、类型提示、标准库。<br>P2：按实际问题深入对象协议和性能分析。 |
| 理论与推导 | 手算切片、广播和矩阵形状；解释可变对象、别名、浅拷贝/深拷贝及计算图。 |
| 独立实现 | 独立实现数组变换、统计量、批处理索引和简单 autograd 例子；不以语言专题管理刷题。 |
| 数学计算与综合练习 | 同一数值任务比较循环与向量化，分析 dtype、内存视图和原地操作；给出输入/输出约定。 |
| 掌握标准 | 不依赖 AI 写出小型数值程序，能解释对象共享、张量维度、梯度和错误信息。 |
| 主资源与补充 | 主：[Python 官方教程](https://docs.python.org/3/tutorial/)、[NumPy User Guide](https://numpy.org/doc/stable/user/)；工具实践：[PyTorch Tutorials](https://docs.pytorch.org/tutorials/)。 |

## 2. 数学、数值分析与最优化

目录：[Mathematics](Mathematics/)。目标是把概念、几何、公式、手算和数值程序连起来，能说明结果成立的条件及算法失败的原因。

| 分支与目录 | P0 核心 | P1 深化 / P2 选学 | 推导、手算与数值实现要求 |
|---|---|---|---|
| [线性代数](Mathematics/Linear_Algebra/) | 向量/矩阵运算、线性方程、空间、秩、范数/距离、余弦、正交投影、最小二乘 | P1：特征分解、正定、SVD/QR/LU/Cholesky；P2：按应用深入谱性质与低秩误差 | 手算小线性系统、投影和分解；推导最小二乘目标与正规方程；实现余弦、投影、分解步骤或重建，比较残差与条件数 |
| [微积分与矩阵微分](Mathematics/Calculus/) | 极限/连续、导数/偏导、梯度、链式法则、矩阵微分 | P1：Taylor、Jacobian、Hessian、积分；P2：按模型深入高阶性质 | 推导线性层、复合函数及损失梯度；手算 Jacobian/Hessian、小网络反向；数值差分对照并分析步长误差 |
| [概率统计](Mathematics/Probability_and_Statistics/) | 条件概率、Bayes、随机变量/分布、期望/方差、协方差/相关、MLE/MAP | P1：大数定律、CLT、假设检验、置信区间；P2：按问题深入估计性质 | 手算后验、矩、似然与 MAP；推导分类/回归损失的统计来源；实现估计、采样统计与区间模拟，解释不确定性 |
| [数值分析](Mathematics/Numerical_Analysis/) | 数值误差、稳定性、条件数、二分、Newton 求根、收敛基础 | P1：不动点、割线、收敛阶和数值积分；P2：按问题深入误差界 | 从 Taylor 推导求根迭代；手算数次迭代与误差比；实现停止条件、残差和异常输入处理，比较收敛域、速度及精度 |
| [最优化](Mathematics/Optimization/) | 目标/约束、梯度下降、凸性基础、一阶/二阶条件、线搜索思想 | P1：Newton 优化、拟 Newton、共轭梯度、Lagrange、KKT、对偶；P2：深入约束算法与收敛理论 | 推导梯度/Hessian 更新与最优性条件；手算二次函数迭代或小型约束问题；实现简化下降/线搜索并分析尺度、步长、停止条件 |
| [信息论](Mathematics/Information_Theory/) | 熵、交叉熵、KL 及方向 | P1：条件熵、互信息；P2：按表征学习问题深化 | 手算离散分布的熵/KL/互信息，解释与似然、压缩、蒸馏/对比目标的关系；实现零概率约定与稳定计算 |

**必须区分两种 Newton 方法**：[Newton_Method](Mathematics/Numerical_Analysis/Newton_Method/) 解决方程求根；[Newton_Optimization](Mathematics/Optimization/Newton_Optimization/) 利用梯度/Hessian 求优化问题。比较求解对象、局部近似、线性系统和收敛条件，不能只记同一个迭代名字。

共同综合要求：把至少一个手算结果与小规模数值结果对应，记录绝对/相对误差、病态与不稳定的区别、dtype、退化输入、残差与停止判据。综合练习可组合“线性系统/最小二乘—概率目标—梯度—优化迭代”，不直接调用待考查的求解器完成核心步骤。

掌握标准：能说明定义与成立条件，独立完成代表性推导和手算，写出小输入实现并解释数值差异；对于高级分解允许使用官方实现作对照，明确哪些步骤独立完成。

主资源按分支选择一套：[MML](https://mml-book.github.io/)（总体数学）、[MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)（线代）、[MIT 多元微积分](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/)、[MIT 18.05](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/)（概率统计）、[MIT 18.330](https://ocw.mit.edu/courses/18-330-introduction-to-numerical-analysis-spring-2012/)（数值分析）、[EE364A](https://web.stanford.edu/class/ee364a/)（凸优化）、[MIT 6.441](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/)（信息论）。数值实现参考 [NumPy](https://numpy.org/doc/stable/user/)，不要求同时完整学习所有课程。

## 3. 计算机基础与并行计算原理

目录：[Computer_Science_Basics](Computer_Science_Basics/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 能从硬件、精度、并行和通信角度理解训练行为与资源需求。 |
| 核心知识与优先级 | P0：CPU/GPU、内存/缓存、浮点与有效精度、进程/线程、并发/并行、Amdahl 定律、collectives 数学含义、FLOPs 与存储计算。<br>P1：SIMD/SIMT、GPU 架构、互连、Roofline 与计算/访存瓶颈。<br>P2：CUDA kernel 编程；不扩展内核或底层硬件开发。分布式策略与训练效率统一归 LLM_Engineering，第 16、18 节展开。 |
| 理论与推导 | 推导加速比上界、有效 batch、参数/梯度/优化器状态内存和简单通信量；区分并行维度。 |
| 独立实现 | 用小型纯 Python/张量示例说明分块、累积和精度；模拟 collective 的数学含义，不把多卡运行列为默认要求。 |
| 数学计算与综合练习 | 手算 FP32/FP16/BF16 存储、显存预算和不同并行切分；分析通信成为瓶颈的条件。 |
| 掌握标准 | 能画单机/多卡训练数据流，解释精度、速度、内存取舍和理论上界的限制。 |
| 主资源与补充 | 主：[PyTorch DDP 教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)、[D2L](https://d2l.ai/)；补充：[multiprocessing 官方文档](https://docs.python.org/3/library/multiprocessing.html)、[训练性能指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)。 |

## 4. 传统机器学习

目录：[Machine_Learning](Machine_Learning/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 从统计假设、优化目标和评估协议理解模型，避免只背库接口。 |
| 核心知识与优先级 | P0：线性/逻辑回归、K-Means、PCA、正则化、泛化、交叉验证、数据泄漏和评价指标。<br>P1：KNN、朴素贝叶斯、SVM、树、随机森林、集成、GBDT/XGBoost、GMM/EM、特征工程。<br>P2：按问题深入学习理论与算法变体。 |
| 理论与推导 | 从似然得到回归/分类损失；推导回归梯度、PCA 目标和聚类分配/更新，说明偏差方差。 |
| 独立实现 | NumPy 实现回归、分类、K-Means、PCA 和评价指标；P1 选择距离投票、树单层划分或 EM，不重写完整工业库。 |
| 数学计算与综合练习 | 手算一次梯度更新、聚类迭代、PCA 投影或混淆矩阵；综合处理不平衡、域偏移和阈值选择。 |
| 掌握标准 | 能独立实现核心算法，处理退化输入，解释模型选择及训练/验证曲线，给出公平评估协议。 |
| 主资源与补充 | 主：[CS229](https://cs229.stanford.edu/)；数学补充：[MML](https://mml-book.github.io/)。 |

## 5. 深度学习组件与经典模型

目录：[Deep_Learning](Deep_Learning/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 理解前向、反向、优化与训练诊断，并能用基础运算实现核心组件。 |
| 核心知识与优先级 | P0：Linear/MLP/反向传播、主要激活、稳定 Softmax、MSE/BCE/CE/KL/InfoNCE、BN/LN/RMSNorm、SGD/Momentum/Adam/AdamW、初始化、Dropout、残差、CNN/ResNet、ViT 和训练循环。<br>P1：其他归一化/优化器、Huber/Focal/Dice/Triplet/KD、U-Net、RNN/LSTM/GRU、AE/VAE/GAN/Diffusion。<br>P2：针对任务深入生成模型和训练技巧。 |
| 理论与推导 | 推导链式法则、MLP/激活/损失梯度、归一化统计轴、参数量、感受野及优化器更新；生成模型说明目标函数假设。 |
| 独立实现 | 手写核心前向/反向、损失、归一化与优化更新；完整训练/验证小闭环。正在考查的组件不直接调用对应高级 API。 |
| 数学计算与综合练习 | 手算小网络传播、卷积尺寸、一次优化更新和损失；综合诊断 NaN、过拟合失败、梯度及 train/eval 差异。 |
| 掌握标准 | 能解释数值稳定性和梯度流，比较框架值/梯度，覆盖边界；完整训练实践需在后续任务单独授权执行。 |
| 主资源与补充 | 主：[D2L](https://d2l.ai/)、[PyTorch Tutorials](https://docs.pytorch.org/tutorials/)；补充：[Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)、[CS231n](https://cs231n.stanford.edu/)。 |

## 6. Transformer

目录：[Transformer](Transformer/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 从矩阵计算和序列建模理解注意力、位置机制及架构。 |
| 核心知识与优先级 | P0：Scaled Dot-Product、Self/Cross/Multi-Head Attention、causal/padding mask、正弦/RoPE、FFN、Pre/Post-Norm、Encoder/Decoder、GQA、KV Cache、FlashAttention 的 Online Softmax/分块/IO-aware 原理。<br>P1：MQA/MLA、learnable/relative/ALiBi、Linear/Sparse/Sliding Window Attention、QK Normalization、长上下文与缓存实现。<br>P2：针对问题深入高效注意力；CUDA/Triton kernel 归 LLM_Engineering/Kernel_Optimization 选学。 |
| 理论与推导 | 标注 B/H/L/D 维度；说明缩放因子、mask 语义和位置关系；分开计算投影成本、注意力成本和缓存空间。 |
| 独立实现 | 基础运算实现 Attention、MHA、mask、位置编码、Block；缓存实现对照无缓存输出，保留已有综合 Notebook。 |
| 数学计算与综合练习 | 手算小 Q/K/V 注意力和 mask；比较不同序列长度、全 mask 约定、prefill/decode、KV 头数与内存。 |
| 掌握标准 | 闭卷画架构并完成核心实现，验证参考值、梯度、因果性与缓存等价，能解释复杂度。 |
| 主资源与补充 | 主：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)、[CS224N](https://web.stanford.edu/class/cs224n/)；实现思路补充：[CS336](https://cs336.stanford.edu/)。 |

## 7. 大语言模型

目录：[LLM](LLM/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 连贯理解分词、模型架构、训练、适配、后训练、生成与评估。 |
| 核心知识与优先级 | P0：BPE/Tokenizer、BERT/GPT/LLaMA、NTP/MLM、SFT 与 label mask、LoRA、MoE 路由、Scaling Law 基础、文本采样、Reward Model、RLHF/PPO/DPO/GRPO 和评测。<br>P1：WordPiece/SentencePiece、T5/Qwen/DeepSeek、Multi-Token Prediction、Continued Pretraining、其他 PEFT、负载均衡、RLVR、蒸馏、Chain of Thought、Test-Time Scaling、Verifier。<br>P2：按具体任务深入推理、规划、记忆与 Agentic RL。 |
| 理论与推导 | 推导 token 似然与 shifted CE、LoRA 低秩参数量、路由归一化、偏好目标和 reference policy 的作用。 |
| 独立实现 | 小型 GPT、BPE、LoRA Linear、Top-K Router、SFT mask、采样和后训练核心目标；不搭工业级 RLHF 或 Agent 应用框架。 |
| 数学计算与综合练习 | 手算 tokenizer 合并、有效 loss token、LoRA 参数量、MoE 加权与采样分布；设计数据污染、评估与消融分析。 |
| 掌握标准 | 能解释完整生命周期并独立完成核心组件，验证冻结/初始化、mask、梯度及停止条件，不背参数排行榜。 |
| 主资源与补充 | 主：[CS336](https://cs336.stanford.edu/)、[HF LLM Course](https://huggingface.co/learn/llm-course/)；原论文：[LoRA](https://arxiv.org/abs/2106.09685)、[DPO](https://arxiv.org/abs/2305.18290)、[DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)。 |

LLM 后训练专项归 [Post_Training](LLM/Post_Training/)：区分 Policy、Reference、Reward、Value Model；画出 Rollout → Reward → Advantage/GAE → Policy Update，手算 Importance Sampling、Clipping 与 KL 项，推导 PPO/DPO/GRPO 的核心目标并比较监督信号、参考策略、优势估计及适用条件。RLVR 侧重可验证奖励，不能直接当作与 PPO/GRPO 互斥的优化器；分析奖励归一化、长度偏差、训练稳定性与 Reward Hacking。通用 PPO 推导引用 [RL/PPO](Reinforcement_Learning/PPO/)，LLM 应用放 [LLM/PPO](LLM/Post_Training/PPO/)。蒸馏基础损失引用 [Knowledge_Distillation](Deep_Learning/Loss_Function/Knowledge_Distillation/)，LLM 蒸馏放 [Distillation](LLM/Post_Training/Distillation/)。

## 8. 多模态与视觉基础模型

目录：[Multimodal](Multimodal/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 理解不同模态的 token、表征、对齐、融合、监督信号及任务评估。 |
| 核心知识与优先级 | P0：多模态基础、表征/对比学习、CLIP、MAE、projector、跨模态对齐与融合、LLaVA 和评价。<br>P1：DINO、JEPA、BLIP/BLIP2、Flamingo、Qwen-VL、视觉推理、Stable Diffusion/DiT。<br>P2：按任务深入视频、生成和复杂跨模态机制。 |
| 理论与推导 | 解释相似度矩阵、双向对比目标、温度、掩码重建、教师学生及视觉到语言的维度衔接。 |
| 独立实现 | 实现 CLIP 相似度/双向损失、mask reconstruction、projector、cross-attention 等核心部分；ViT 引用已有专题。 |
| 数学计算与综合练习 | 手算 B×B 对齐损失、小型视觉 token 数和融合形状；比较检索、问答、生成、幻觉与跨域评价协议。 |
| 掌握标准 | 能画模型和训练流程，区分冻结/联合训练、监督信号与评估；需要数据实验时另行指定小规模任务。 |
| 主资源与补充 | 主：[CS231n](https://cs231n.stanford.edu/)、[CLIP 原论文](https://arxiv.org/abs/2103.00020)；语言桥接参考 [CS224N](https://web.stanford.edu/class/cs224n/)。其他具体模型原论文按专题核验后补录。 |

## 9. 强化学习

目录：[Reinforcement_Learning](Reinforcement_Learning/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 掌握序列决策的概率建模、价值与策略优化及训练目标。 |
| 核心知识与优先级 | P0：MDP、return、Bellman、动态规划、MC/TD、Q-Learning、策略梯度和 advantage 基础。<br>P1：SARSA/DQN、REINFORCE、Actor-Critic、GAE、TRPO/PPO、Offline RL。<br>P2：按任务深入稳定性、离线分布偏移及算法变体；LLM 专用后训练归 LLM/Post_Training。 |
| 理论与推导 | 推导 Bellman、TD 更新、log-prob 策略梯度、baseline/advantage 与 PPO clipping，区分 on/off-policy。 |
| 独立实现 | 小状态空间迭代、return、Q/SARSA、REINFORCE loss、优势估计和 PPO 核心目标；不重写通用 RL 平台。 |
| 数学计算与综合练习 | 手算状态价值、一步 TD、折扣回报、优势和 clipped objective；分析 bias/variance、探索及奖励设计。 |
| 掌握标准 | 能从采样与目标解释算法，区分环境终止/截断和策略分布，验证小型确定环境或公式对照。 |
| 主资源与补充 | 主：[HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/)；原论文：[PPO](https://arxiv.org/abs/1707.06347)。本地教材包仅供本地参考，公开许可见资源索引。 |

## 10. AI 独立编程与综合训练

目录：[AI_Programming](AI_Programming/)。

| 维度 | 学习要求 |
|---|---|
| 学习目标 | 独立把数学问题、输入数据、模型计算、评估和错误排查组织成可验证的小程序。 |
| 核心知识与优先级 | P0：数值/统计/矩阵/张量计算、稳定性、指标、基础 ML/DL/Attention 综合题、训练评估和调试。<br>P1：LLM/多模态练习、梯度验证、完整小规模模型闭环、跨模块综合问题。<br>P2：针对具体问题深入精度/效率权衡和综合实验。 |
| 理论与推导 | 先写数学模型、形状、不变量和复杂度；推导关键梯度或迭代关系，不把调用封装当作推导。 |
| 独立实现 | 选择纯 Python、NumPy 或 PyTorch 基础运算；从接口与 TODO 开始独立完成，不为同一题机械保存三套重复答案。 |
| 数学计算与综合练习 | 距离/相似度与检索、稳定 Softmax/LogSumExp、概率估计、数值求解、评价指标、前向/反向、Attention/mask、训练验证及故障定位的组合练习。 |
| 掌握标准 | 在无 AI 代写核心逻辑的条件下完成问题，给出手算/参考值、边界、数值误差、必要梯度及错误复盘。 |
| 主资源与补充 | 主：[NumPy](https://numpy.org/doc/stable/user/)、[PyTorch Tutorials](https://docs.pytorch.org/tutorials/)；综合实现参考 [Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)。参考仅在独立尝试之后使用。 |

## 11. 论文学习

目录：[Paper](Paper/)。

| 维度 | 学习要求 |
|---|---|
| 目标与核心 | 从问题、假设、方法、实验与局限形成可复述的理解，区分原文结论和个人分析 |
| 优先级 | P0：读摘要/引言、方法、关键实验与局限；P1：关键公式复推、基线/消融和简化复现；P2：按主题深入比较与技术讨论 |
| 理论与推导 | 抽取目标、公式、形状、复杂度和适用条件；需要时补手算或简化证明，不以结论摘录代替推导 |
| 独立实现 | 选择关键小组件而非无解释地复制完整仓库；明确独立部分、参考部分与未复现部分 |
| 综合练习 | 用小数值例子说明方法，设计公平对照并分析失败；实际实验与纯假设明确区分 |
| 掌握标准 | 闭卷说明问题、取舍、证据、局限及可迁移范围，来源和实验状态可追溯 |
| 资源 | 主资源为各模型专题已核验的原始论文，例如 [Attention](https://arxiv.org/abs/1706.03762)、[CLIP](https://arxiv.org/abs/2103.00020)；PDF 许可与本地公开状态见资源索引 |

## 12. Vibe Coding 实践

目录：[Vibe_Coding](Vibe_Coding/)。

| 维度 | 学习要求 |
|---|---|
| 目标与核心 | 学会需求拆解、给 AI 提供约束、阅读生成改动、验证行为并复盘，保留独立实践定位 |
| 优先级 | P0：小任务、边界、来源记录、最小验证和隐私；P1：渐进修改、调试与测试；P2：按项目需要深入工具和工作流 |
| 理论与推导 | 涉及数学/模型时引用原专题并自行解释关键计算；纯界面或工具任务不虚构数学推导要求 |
| 独立实现 | 保留自己完成和 AI 辅助的边界，不将生成项目计为无辅助手撕；不扩展为 AI Infra 学习主线 |
| 综合练习 | 从需求到可审查结果，说明输入、预期、实际验证、失败及改进；不为展示堆叠无关框架 |
| 掌握标准 | 能阅读并解释关键代码、复现行为、定位问题，记录素材和依赖来源；现有本地项目未自动获得公开许可 |
| 资源 | 根据项目选官方文档：[Python](https://docs.python.org/3/tutorial/)、[React](https://react.dev/learn)、[Vite](https://vite.dev/guide/)，不要求全学这些技术栈 |

## 13. 资源与来源维护

目录：[Resources](Resources/)。

| 维度 | 学习要求 |
|---|---|
| 目标与核心 | 建立官方入口、作者/机构、版本、用途、许可和公开资格的轻量索引 |
| 优先级 | P0：原始出处、隐私、第三方许可和公开排除；P1：版本/变更/署名记录；P2：按主题补充资源比较 |
| 理论与推导 | 资源索引不代替知识推导；涉及的数学内容引用对应专题，不制造学习成果 |
| 独立实现 | 不要求为资源管理写下载器或复杂工具；只维护必要 Markdown，不批量抓取或复制材料 |
| 综合练习 | 核对一份代码/论文/教材/数据的来源与分发范围，区分可阅读、可修改、可再分发和来源未知 |
| 掌握标准 | 能追溯资源、保留应有署名/许可，未确认内容保持本地，不用根许可证重新授权第三方 |
| 资源 | [资源与许可证索引](Resources/README.md) 提供已核验官方入口与许可文件；缺失出处标待核验 |

<a id="pytorch-advanced"></a>
## 14. PyTorch 专项编程与执行机制

目录：[Python_Basis/PyTorch](Python_Basis/PyTorch/README.md)。按 01 张量基础 → 02 张量计算 → 03 Autograd → 04 模型与训练 → 05 进阶机制组织，06 综合练习穿插进行，共 49 个专题。逐专题 API、练习、错误与验收标准集中于 [专项路线](Python_Basis/PyTorch/LEARNING_ROADMAP.md)，学习证据写入 [专项进度](Python_Basis/PyTorch/LEARNING_PROGRESS.md)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 能解释张量布局、计算图、模块状态与训练执行过程，并定位梯度、精度、device 和显存问题。 |
| 核心知识与优先级 | P0：Tensor Shape/Stride/Device/Dtype、广播、einsum、view/reshape/transpose/contiguous、Autograd、Module/Parameter/Buffer/state_dict、Dataset/DataLoader、训练循环与 checkpoint。P1：Custom Autograd、CUDA Memory、GPU 异步执行、Profiler、torch.compile 基础。P2：复杂计算图、编译器与底层源码。 |
| 理论要求 | 区分 view 与复制、叶子张量与计算图、梯度累积与清零、train/eval 与 no_grad；解释同步点、allocated/reserved memory 与编译边界。 |
| 数学与推导 | 手算 stride/索引偏移、广播后形状、链式求导和梯度归约；估算张量字节与中间激活存储。 |
| 独立实现与实践 | 独立完成张量布局、最小前反向、自定义梯度的小例子和原生训练流程；框架实践比较 state_dict 保存/恢复。只在后续任务授权时执行。 |
| 验收标准 | 能解释非 contiguous 报错与梯度缺失；小输入值/梯度与参考一致，恢复后输出与优化器状态可核对，不用 shape 正确代替数值验证。 |
| 推荐资源 | 主：PyTorch Tutorials；分布式接口按安装版本查阅。入口集中见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 15. GPU 与高性能计算基础

目录：[GPU_Architecture](Computer_Science_Basics/GPU_Architecture/)、[CUDA_Basics](Computer_Science_Basics/CUDA_Basics/)、[Performance_Analysis](Computer_Science_Basics/Performance_Analysis/)、[Collective_Communication](Computer_Science_Basics/Parallel_Computing/Collective_Communication/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 从执行、访存、通信和计算量解释模型瓶颈，先形成计算原理，再选学底层优化。 |
| 核心知识与优先级 | P0：FLOPs、带宽、字节数、AllReduce/AllGather/ReduceScatter/All-to-All 的语义。P1：SM/Warp、SIMD/SIMT、Tensor Core、HBM/SRAM/Cache、NVLink/PCIe、线程/块/网格、算术强度与 Roofline。P2：CUDA kernel 编程。 |
| 理论要求 | 解释计算受限、访存受限和通信瓶颈；区分硬件峰值、有效利用率与端到端加速比。集合通信基础不复制到工程目录。 |
| 数学与推导 | 手算矩阵乘 FLOPs/读写字节、算术强度、Roofline 上界与 Amdahl 上界；在明确算法/拓扑假设下估算 collective 通信量。 |
| 独立实现与实践 | 用小数组模拟集合通信与分块，标注每个 rank 的输入/输出；GPU kernel 仅 P2，不能将 CPU 模拟记为 GPU 性能实验。 |
| 验收标准 | 给定矩阵/硬件带宽与峰值，能做有单位的成本估算并解释假设；能画 collective 数据流及模型性能瓶颈。 |
| 推荐资源 | 主：CS336 系统部分、NVIDIA CUDA Programming Guide；补充：How to Scale Your Model（TPU 视角需核对 GPU 假设）。见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 16. 分布式训练

目录：[LLM_Engineering/Distributed_Training](LLM_Engineering/Distributed_Training/)。通信原理引用 [计算机基础](Computer_Science_Basics/Parallel_Computing/Collective_Communication/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 理解模型、数据、梯度和优化器状态如何分布，能选择小规模任务的并行方案。 |
| 核心知识与优先级 | P0：DP/DDP、TP/PP、FSDP、ZeRO 1/2/3、Rank/Local Rank/World Size/Process Group、梯度同步、采样与 checkpoint。P1：EP/SP/CP、Hybrid Parallelism、Micro-batch/Pipeline Bubble、通信计算重叠。P2：深入 NCCL 机制和框架底层。 |
| 理论要求 | 比较复制、切分与分片，各阶段数据流/通信模式及适用条件；区分 SP/CP 的框架定义、FSDP 的具体实现版本。 |
| 数学与推导 | 手算有效 batch、梯度平均、各类状态的分片显存、TP 张量形状、简化 PP bubble 与通信成本；明确假设及额外 buffer。 |
| 独立实现与实践 | 后续使用原生 PyTorch 写最小 DDP，并做 FSDP/DeepSpeed 对照；独立写同步/归约核心示例，框架使用不等于从零实现框架。 |
| 验收标准 | 与单卡基准匹配全局 batch、初始化和损失口径，比较参数/梯度容差，检查重复采样、rank 日志与恢复；硬件不足记未执行，不默认启动多卡。 |
| 推荐资源 | 主：PyTorch Distributed、CS336；进阶：Megatron-LM、DeepSpeed。见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 17. 大模型训练框架

目录：[Training_Frameworks](LLM_Engineering/Training_Frameworks/)。算法原理仍归 [LLM](LLM/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 能把训练目标映射到框架配置，理解框架职责和组合边界，而不是只运行脚本。 |
| 核心知识与优先级 | P0：Transformers、PEFT、TRL、DeepSpeed 基础。P1：Accelerate、Megatron-LM、verl、LLaMA-Factory、OpenRLHF。P2：复杂框架底层源码与执行调度。 |
| 理论要求 | 解释模型加载、优化器、分布式包装、训练器、checkpoint/adapter 与 rollout 的关系；保留 Chat Template、Padding、Mask、Dataset/DataLoader 基础。 |
| 数学与推导 | 核对 shifted labels、有效 loss token、序列/样本/全局 loss 归约、LoRA 参数量及后训练 log-prob；说明框架默认值对目标的影响。 |
| 独立实现与实践 | 先建立原生训练小基准，再用 Transformers+PEFT 做 LoRA SFT，TRL 做 DPO 或 GRPO；选一种分片框架复核显存。版本与依赖后续任务再选，不本次安装。 |
| 验收标准 | 能解释关键配置与冻结参数，核对 loss mask、保存恢复和模型合并；区分独立组件、框架调用和参考代码，不把“脚本启动成功”记为算法正确。 |
| 推荐资源 | 主：HF LLM Course、Transformers/PEFT/TRL 官方文档；进阶：DeepSpeed、Megatron-LM、verl。见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 18. 大模型训练优化

目录：[Training_Optimization](LLM_Engineering/Training_Optimization/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 在数值行为可解释的前提下分析训练速度、显存和稳定性的取舍。 |
| 核心知识与优先级 | P0：Mixed Precision、Gradient Accumulation、Gradient Checkpointing、Memory Estimation、Training Stability。P1：Training Throughput、重计算策略、性能对照。P2：底层算子与复杂图优化。 |
| 理论要求 | 区分 FP16/BF16、loss scaling、激活重计算、参数/梯度/优化器/激活/临时 buffer；理解 NaN、梯度爆炸、溢出和恢复策略。 |
| 数学与推导 | 计算参数和训练 FLOPs、优化器状态字节、累积后的 loss 缩放与有效 batch；按精度/分片/激活生命周期估算峰值显存，区分理论下界与实测。 |
| 独立实现与实践 | 先写训练循环，再逐项加入混合精度、累积、重计算；固定目标与有效 batch 做对照；性能结果归实验记录，不复制算法专题。 |
| 验收标准 | 报告梯度/损失偏差、峰值显存、tokens/s 及完整测试条件，解释速度/内存变化；checkpoint 恢复后状态可核对。 |
| 推荐资源 | 主：PyTorch Tutorials 与 CS336；框架补充：DeepSpeed。见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 19. 大模型推理机制与优化

目录：[Inference_Optimization](LLM_Engineering/Inference_Optimization/)、[Inference_Frameworks](LLM_Engineering/Inference_Frameworks/)。采样原理归 [LLM/Inference](LLM/Inference/)，缓存算法归 [Transformer/KV_Cache](Transformer/KV_Cache/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 理解自回归生成的执行成本，分析缓存、调度和并发下的延迟/吞吐量取舍。 |
| 核心知识与优先级 | P0：Prefill/Decode、KV Cache 管理、vLLM 基本使用。P1：PagedAttention、Continuous Batching、Prefix Caching、Speculative Decoding、Distributed Inference、SGLang；llama.cpp 作为可选框架对照。P2：TensorRT-LLM 与引擎底层。 |
| 理论要求 | 区分 prefill/decode 的计算特征，解释分页、缓存复用/失效、调度公平性与推测接受机制；FlashAttention 算法在 Transformer，kernel 优化在工程模块。 |
| 数学与推导 | 手算 KV Cache 字节与 GQA/MLA 的影响、token 步进成本；分析 prefill/decode FLOPs、显存带宽及并发限制，解释推测解码保持目标分布所需条件。 |
| 独立实现与实践 | 先验证缓存与无缓存输出、greedy/采样与停止条件，再用 vLLM 测试；P1 对照调度/缓存策略，不要求重写完整引擎。 |
| 验收标准 | 固定模型、精度、长度分布和并发，先核对生成行为，再记录吞吐、TTFT/TPOT、尾延迟与显存；不能只报单请求最高速度。 |
| 推荐资源 | 主：CS336、vLLM 官方文档；进阶：SGLang、How to Scale Your Model。见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 20. 模型压缩与量化

目录：[Model_Compression](LLM_Engineering/Model_Compression/)。蒸馏方法归 [LLM/Post_Training/Distillation](LLM/Post_Training/Distillation/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 解释模型体积、精度、访存、硬件支持和实际速度之间的关系。 |
| 核心知识与优先级 | P0：量化基础、scale/zero-point、weight-only 与 weight/activation 区别、PTQ/QAT 概念。P1：INT8/INT4/FP8、分组/逐通道、GPTQ/AWQ、剪枝基础。P2：压缩 kernel 与底层实现。 |
| 理论要求 | 比较整数与浮点低精度、校准误差、离群值、剪枝结构和精度退化；只保留必要校准概念，不扩展数据工程。 |
| 数学与推导 | 推导量化/反量化、舍入与饱和误差，估算含 scales/zero-points 的存储成本；解释低位宽不保证端到端加速。 |
| 独立实现与实践 | 基础运算实现小张量量化/反量化；后续选择一个真实框架做精度与性能对照，不能直接调用待考查的高级量化 API 完成手撕。 |
| 验收标准 | 同时记录误差/任务指标、模型存储、显存、延迟与吞吐；报告校准条件、硬件与 kernel 支持，不只比较文件大小。 |
| 推荐资源 | 主：CS336、相关推理框架官方量化文档；GPTQ/AWQ 原论文及特定后端入口后续核验补录，见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 21. 性能分析与 Benchmark

目录：[Profiling_and_Benchmarking](LLM_Engineering/Profiling_and_Benchmarking/)。理论成本引用 [Performance_Analysis](Computer_Science_Basics/Performance_Analysis/)，算子优化选学归 [Kernel_Optimization](LLM_Engineering/Kernel_Optimization/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 能定义公平测量协议，用证据定位计算、访存、通信或调度瓶颈。 |
| 核心知识与优先级 | P0：训练/推理 FLOPs、参数量/显存估算、延迟/吞吐与计时边界。P1：PyTorch Profiler、训练/推理/显存 profiling、TTFT/TPOT、MFU。P2：Triton/CUDA kernel profiling、融合与 tiling 深入。 |
| 理论要求 | 区分异步提交和 GPU 完成、warm-up/编译与稳态、峰值与持续值；定义 TTFT/TPOT、分位数、并发、MFU 分子/分母口径。 |
| 数学与推导 | 根据公开假设计算训练/推理 FLOPs、tokens/s、MFU 与 Roofline，区分前向/反向、重计算及稀疏激活参数；分析误差来源。 |
| 独立实现与实践 | 后续编写最小基准，加入预热、同步与重复测量，读取 timeline 定位候选瓶颈，再一次只改变一个因素。 |
| 验收标准 | 记录硬件/卡数、系统和软件版本、模型、精度、batch、输入/输出长度、并发、测试边界、预热与波动；保留失败结果，不虚构加速比。 |
| 推荐资源 | 主：PyTorch Tutorials 的 profiler、CS336；分析补充：How to Scale Your Model，P2：CUDA/Triton。见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 22. LLM 与 VLM 模型评测

目录：[LLM/Evaluation](LLM/Evaluation/)、[Multimodal/Evaluation](Multimodal/Evaluation/)。VLM 架构与训练归 [Vision_Language_Training](Multimodal/Vision_Language_Training/)，视频归 [Video_Understanding](Multimodal/Video_Understanding/)。

| 维度 | 要求 |
|---|---|
| 学习目标 | 建立可复核的评测协议，区分模型质量、推理性能与评估器偏差。 |
| 核心知识与优先级 | P0：Perplexity、知识/推理/代码评测、幻觉、VQA、MMMU/MMBench/MathVista、视觉幻觉、LLM-as-a-Judge 基础。P1：judge 偏差、一致性、跨域和多样本统计。P2：针对研究问题深入鲁棒评测。 |
| 理论要求 | 解释 prompt/template、few-shot、解码、输出解析、样本过滤与任务版本对结果的影响；VLM 关联视觉编码器、projector、视觉 token 化、预训练/SFT/RL。 |
| 数学与推导 | 推导 token NLL 到 perplexity、序列/样本加权与有效 mask；手算 accuracy、pass@k 口径，分析样本数和不确定性。 |
| 独立实现与实践 | 独立实现指标和小样本解析；框架实践使用 LM Evaluation Harness/VLMEvalKit，检查 chat template/label mask、特殊 token、视觉输入与评分配置。 |
| 验收标准 | 固定模型/任务版本、prompt、精度、采样、种子及评分方式；说明泄漏与污染风险、judge 来源及失败样本。质量与速度分别报告。 |
| 推荐资源 | 主：两个官方评测仓库，模型训练补充：Transformers/TRL、CS336。各 benchmark 原始数据许可与细分入口后续逐项核验，见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

## 23. 综合模型研发实践

目录：[AI_Programming](AI_Programming/)。原有数学、统计、矩阵与模型综合练习继续保留，新实践是组合与验收，不重复复制理论专题的代码。

| 维度 | 要求 |
|---|---|
| 学习目标 | 从核心组件走向可解释、可验证的小规模模型研发闭环，区分手撕能力与框架集成能力。 |
| 核心知识与优先级 | P0：Mini-GPT、原生 PyTorch 单卡训练、LLM 预训练/SFT/后训练、VLM 训练评测、基础推理实践。P1：分布式训练、压缩、profiling 与跨框架对照。P2：按瓶颈选学 kernel/引擎源码。 |
| 理论要求 | 先明确目标、输入输出、张量形状、损失和验证协议；把模型架构、训练策略与运行框架分开解释。 |
| 数学与推导 | 复核关键梯度、有效 loss token、参数量、FLOPs、显存、有效 batch 与推理成本，对照手算和小规模数值结果。 |
| 独立实现与实践 | 从 TODO 独立写核心逻辑；框架实践先读配置与实现原理，再组合训练器和推理引擎。每项实验单独授权，不默认下载模型/数据或占用 GPU。 |
| 验收标准 | 有可复核的正确性基准、边界/梯度、保存恢复、质量与性能记录；写明独立完成范围、引用与未执行项，不以目录或历史输出证明完成。 |
| 推荐资源 | 主：CS336、PyTorch Tutorials；按任务选择 PEFT/TRL、DeepSpeed、vLLM 和评测工具，完整入口见 [资源索引](Resources/README.md#llm-engineering-resources)。 |

| 实践目录 | 后续任务与验收重点 |
|---|---|
| [Mini_GPT](AI_Programming/Mini_GPT/) | 从零实现小型 GPT，验证因果性/梯度并完成最小训练闭环 |
| [PyTorch_Training_Practice](AI_Programming/PyTorch_Training_Practice/) | 单卡训练、验证、优化器与 checkpoint 恢复 |
| [Distributed_Training_Practice](AI_Programming/Distributed_Training_Practice/) | DDP 对照单卡；选择 DeepSpeed 或 FSDP 比较训练优化 |
| [LLM_Pretraining_Practice](AI_Programming/LLM_Pretraining_Practice/) | 最小 NTP 训练与 token loss/计算预算核对 |
| [LLM_SFT_Practice](AI_Programming/LLM_SFT_Practice/) | Transformers+PEFT LoRA SFT，核对冻结、mask 与恢复 |
| [LLM_Post_Training_Practice](AI_Programming/LLM_Post_Training_Practice/) | TRL DPO 或 GRPO，小样本核对目标、reward 与稳定性 |
| [VLM_Training_Practice](AI_Programming/VLM_Training_Practice/) | 小规模开源 VLM 微调，验证视觉 token/projector、冻结策略及评价 |
| [Inference_Practice](AI_Programming/Inference_Practice/) | vLLM 推理与缓存/调度性能测试 |
| [Model_Compression_Practice](AI_Programming/Model_Compression_Practice/) | 不同精度、量化方法的质量、显存和速度对照 |
| [Profiling_Practice](AI_Programming/Profiling_Practice/) | 训练显存/FLOPs/吞吐、推理延迟与瓶颈分析 |
| [Model_Evaluation_Practice](AI_Programming/Model_Evaluation_Practice/) | 固定任务协议完成 LLM/VLM 评测与失败分析 |

## 实施与记录方式

每个实际学习专题按需建立笔记、练习、参考答案和交互实验，不要求同时具备所有文件。新练习先明确公式、输入形状、数值约定与 TODO，由学习者独立完成核心部分；完整参考答案仅在明确需要时提供。

验证依据任务选择手算值、官方 API 对照、边界、必要的梯度/因果性和误差分析。没有实际执行的检查标明“未执行”，不记录为通过。学习结果写入进度表，失败和复习记录保留证据，不用文件数量代替能力。

资源入口已在文档整理时访问核对；这不等于逐项下载内容已经取得再分发许可。未核实的具体论文/代码/材料链接与许可证先记“待核验”，不编造。
