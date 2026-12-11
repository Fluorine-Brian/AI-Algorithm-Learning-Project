<h1 align="center">AI Algorithm Learning</h1>

<p align="center">
  <strong>从数学原理到模型实现，从独立手撕到大模型训练与推理实践</strong>
</p>

<p align="center">
  A structured learning repository for AI theory, mathematical derivations and hands-on implementation.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Focus-AI%20Algorithms-2563eb?style=flat-square" alt="Focus: AI Algorithms">
  <img src="https://img.shields.io/badge/Tools-Python%20%7C%20NumPy%20%7C%20PyTorch-0f766e?style=flat-square" alt="Tools: Python, NumPy and PyTorch">
  <img src="https://img.shields.io/badge/Status-In%20Progress-d97706?style=flat-square" alt="Status: In Progress">
  <img src="https://img.shields.io/badge/License-Pending-64748b?style=flat-square" alt="License: Pending">
</p>

<p align="center">
  <a href="LEARNING_ROADMAP.md"><strong>学习路线</strong></a> ·
  <a href="LEARNING_PROGRESS.md"><strong>学习进度</strong></a> ·
  <a href="Resources/README.md"><strong>学习资源</strong></a> ·
  <a href="PROJECT_OVERVIEW.md"><strong>仓库结构</strong></a> ·
  <a href="AGENTS.md"><strong>协作规范</strong></a>
</p>

---

## 项目简介

**AI Algorithm Learning** 是一个持续维护的 AI 算法学习仓库，以 **原理理解 → 数学推导 → 手算与数值计算 → 独立实现 → 验证与复盘** 为学习主线，连接基础知识、经典模型与现代基础模型。

内容覆盖 Python 与科学计算、数学与优化、计算机基础、机器学习、深度学习、Transformer、大语言模型、多模态和强化学习；通过 LLM Engineering 理解训练、推理和计算效率，通过 AI 综合编程训练跨知识点解决问题的能力。

> **建设状态**：知识专题目录已建立，内容持续补充中。部分目录仅包含 `.gitkeep`；现有代码和 Notebook 是学习材料或草稿，不代表已独立实现、验证通过或完成学习。实际记录见 [学习进度](LEARNING_PROGRESS.md)。

## 快速开始

| 你的目标 | 推荐入口 |
| :--- | :--- |
| 建立完整知识体系 | 阅读 [学习路线](LEARNING_ROADMAP.md)，了解知识依赖、P0/P1/P2 优先级与掌握标准 |
| 系统练习 PyTorch 编程 | 从 [PyTorch 专项模块](Python_Basis/PyTorch/README.md) 按张量、计算、求导、训练、机制和综合练习六阶段推进 |
| 学习某个模型或方法 | 在下方 [知识体系](#知识体系) 中进入相应专题，结合公式、代码和 Notebook 学习 |
| 练习数学推导与计算 | 从 [Mathematics](Mathematics/) 选择专题，完成推导、手算与小规模数值检验 |
| 训练独立 AI 编程 | 进入 [AI_Programming](AI_Programming/)，围绕输入输出、数值稳定性和验证完成综合练习 |
| 学习大模型训练与推理工程 | 从 [LLM_Engineering](LLM_Engineering/) 进入分布式训练、框架实践、推理优化及性能分析 |
| 查找课程、教材与论文 | 使用 [资源索引](Resources/README.md)，查看官方来源与授权状态 |

仓库按专题独立组织，尚无统一运行入口或依赖环境。运行具体文件前请先阅读内容，按该专题实际需要准备 Python、NumPy 或 PyTorch 环境。

## 知识体系

### Foundations · 基础能力

| 模块 | 核心内容 | 目录 |
| :--- | :--- | :--- |
| Python 与科学计算 | 语言机制、对象与引用、NumPy 数组、PyTorch 张量与自动求导基础 | [Python_Basis](Python_Basis/) |
| 数学与数值方法 | 线性代数、微积分、概率统计、数值分析、最优化、信息论 | [Mathematics](Mathematics/) |
| 计算机基础 | GPU 架构、浮点与内存、集合通信、CUDA 执行模型、Roofline 与计算瓶颈 | [Computer_Science_Basics](Computer_Science_Basics/) |

### Models & Algorithms · 模型与算法

| 模块 | 核心内容 | 目录 |
| :--- | :--- | :--- |
| 传统机器学习 | 回归、分类、树与集成、聚类、降维、泛化与模型评估 | [Machine_Learning](Machine_Learning/) |
| 深度学习 | 神经网络、反向传播、损失、归一化、优化器、视觉与生成模型 | [Deep_Learning](Deep_Learning/) |
| Transformer | Attention、位置编码、MQA/GQA/MLA、FlashAttention、KV Cache 与长上下文 | [Transformer](Transformer/) |
| 大语言模型 | Tokenizer、模型架构、预训练、SFT、PEFT、MoE、后训练与推理 | [LLM](LLM/) |
| 多模态基础模型 | 表征学习、对齐与融合、CLIP、JEPA、视觉语言模型与多模态生成 | [Multimodal](Multimodal/) |
| 强化学习 | MDP、Bellman 方程、价值与策略方法、Actor-Critic、PPO | [Reinforcement_Learning](Reinforcement_Learning/) |

### Practice & Reading · 实践与阅读

| 模块 | 核心内容 | 目录 |
| :--- | :--- | :--- |
| LLM Engineering | 分布式训练、训练/推理框架、训练优化、量化压缩、Profiling 与 Benchmark | [LLM_Engineering](LLM_Engineering/) |
| AI 综合编程 | 数学与张量计算、Mini-GPT、LLM/VLM 训练评测、推理与性能实验 | [AI_Programming](AI_Programming/) |
| 论文学习 | 按主题组织论文阅读、方法分析与技术讨论 | [Paper](Paper/) |
| Vibe Coding | AI 辅助编程方法学习与项目实践 | [Vibe_Coding](Vibe_Coding/) |
| 学习资源 | 官方课程、教材、原始论文、来源与许可证索引 | [Resources](Resources/) |

以上为知识组织范围，并非已完成内容清单。数据结构刷题与竞赛编程不在本仓库范围；计算机基础服务于模型研发，Agent 专题侧重推理、规划、记忆与评测等算法知识。

**内容归属**：算法原理放在学科专题，框架与效率机制放在 LLM_Engineering，跨组件实验放在 AI_Programming，通过相对链接关联。保留训练必需的数据接口与 Mask 基础，不新增数据工程路线。CUDA Kernel、Triton 与底层算子优化为进阶选学。

## 学习路线

```mermaid
flowchart TD
    PY["Python · NumPy · PyTorch"] --> ML["机器学习"]
    MA["线性代数 · 微积分 · 概率统计"] --> ML
    MA --> NUM["数值分析 · 最优化 · 信息论"]
    PY --> DL["深度学习"]
    ML --> DL
    NUM --> DL
    CS["计算机基础 · 浮点 · 并行计算"] --> DL
    DL --> TR["Transformer"]
    TR --> LLM["大语言模型"]
    TR --> MM["多模态基础模型"]
    MA --> RL["强化学习"]
    DL --> RL
    RL --> POST["LLM 后训练"]
    LLM --> POST
    ML -.-> AI["AI 综合编程 · 验证与复盘"]
    DL -.-> AI
    TR -.-> AI
    CS --> ENG["LLM Engineering · 训练与推理效率"]
    LLM --> ENG
    ENG -.-> AI

    classDef foundation fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a;
    classDef model fill:#f0fdfa,stroke:#14b8a6,color:#134e4a;
    classDef practice fill:#fffbeb,stroke:#f59e0b,color:#78350f;
    class PY,MA,NUM,CS foundation;
    class ML,DL,TR,LLM,MM,RL,POST model;
    class AI,ENG practice;
```

箭头表示建议的知识依赖，虚线表示可结合对应阶段开展的编程训练。可以围绕具体模型同步补齐数学与计算机基础；论文阅读贯穿学习过程，Vibe Coding 独立开展。详细优先级、推导要求和掌握标准见 [LEARNING_ROADMAP.md](LEARNING_ROADMAP.md)。

## 已有内容入口

以下入口包含现有代码或 Notebook，便于开始浏览。**列出文件仅说明材料存在，未在此声明代码正确性或学习完成状态。**

| 方向 | 代表性学习材料 |
| :--- | :--- |
| 数学与机器学习 | [SVD](Mathematics/Linear_Algebra/Matrix_Decomposition/SVD/SVD.py) · [线性回归](Machine_Learning/Linear_Regression/Linear_Regression.py) · [PCA](Machine_Learning/PCA/PCA.py) |
| 深度学习 | [U-Net](Deep_Learning/UNet/UNet.py) · [ViT](Deep_Learning/ViT/ViT.ipynb) · [Cross Entropy](Deep_Learning/Loss_Function/CrossEntropyLoss/CrossEntropyLoss.ipynb) |
| Transformer | [Attention](Transformer/Attention/Attention.ipynb) · [Transformer](Transformer/Transformer/transformer.py) · [正弦位置编码](<Transformer/Positional_Encoding/Sinusoidal_Encoding/Sinusoidal Positional Encoding.ipynb>) |
| 大语言模型 | [GPT-2](LLM/Model_Architecture/GPT/GPT2.py) · [LoRA](LLM/PEFT/LoRA/lora.ipynb) |
| 强化学习 | [Q-Learning](Reinforcement_Learning/Q_Learning/Q_learning.py) |

## 学习与实践方式

| 环节 | 关注的问题 | 建议产出 |
| :--- | :--- | :--- |
| 理解原理 | 为什么提出该方法？有哪些假设、适用条件和局限？ | 概念、结构与方法对比 |
| 推导与手算 | 公式如何得到？梯度、维度、约束和边界是否明确？ | 推导过程、小矩阵或概率手算例题 |
| 独立实现 | 能否通过基础运算实现核心逻辑？ | 自己完成的核心代码与实现说明 |
| 综合编程 | 能否组合数据处理、模型计算、训练和评估？ | 输入输出明确的完整计算练习 |
| 验证与复盘 | 数值是否稳定？梯度是否正确？复杂度如何？ | 小输入对照、边界检查与错误分析 |

手撕训练默认使用提示、最小框架与 TODO，先独立完成，再按需查看参考实现。评审优先沿原始思路分析，不直接覆盖学习者的代码。学习记录分别标注资料、理论、推导、独立实现、验证与复习，详见 [协作规范](AGENTS.md)。

<details>
<summary><strong>专题文件如何组织？</strong></summary>

每个知识点、模型或方法使用独立目录，按实际需要添加文件：

```text
Deep_Learning/Normalization/LayerNorm/
├── LayerNorm.md             # 原理、推导、例题与复盘
├── LayerNorm.py             # 算法实现
├── LayerNorm_practice.py    # 独立手撕练习
├── LayerNorm_reference.py   # 明确需要时保存的参考实现
├── LayerNorm.ipynb          # 交互实验与可视化
└── Image/                  # 必要配图
```

以上是命名示例，不表示这些文件已经存在。无需为每个专题同时创建所有文件；尚无内容的目录用 `.gitkeep` 保留。跨专题通过相对链接关联，避免重复存储相同实现与资源。

完整目录和维护说明见 [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)。

</details>

## 主要学习资源

按模块选择少量主资源，结合专题练习学习；完整入口与第三方资源状态见 [资源索引](Resources/README.md)。

| 学习方向 | 主资源入口 |
| :--- | :--- |
| Python 与科学计算 | [Python 官方教程](https://docs.python.org/3/tutorial/) · [NumPy 文档](https://numpy.org/doc/) · [PyTorch Tutorials](https://docs.pytorch.org/tutorials/) |
| 数学基础 | [Mathematics for Machine Learning](https://mml-book.github.io/) |
| 机器学习 | [Stanford CS229](https://cs229.stanford.edu/) |
| 深度学习 | [Dive into Deep Learning](https://d2l.ai/) |
| 大模型系统学习 | 以 [CS336 与训练推理资源索引](Resources/README.md#llm-engineering-resources) 为主线，结合官方框架文档；暂跳过数据工程专项 |

## 维护与贡献

欢迎通过 Issue 讨论学习材料、指出问题，或通过 Pull Request 补充推导、示例与验证。提交时请说明修改目的、文件归属、参考来源，以及实际执行过的检查；未验证的内容应明确标注。

新增内容优先沿用已有专题目录，保持实现简洁。请勿提交凭据、私人资料、大型数据、训练产物或未经许可的第三方材料。本地保留的部分资料和项目已由 `.gitignore` 排除，因此本地内容与公开仓库可能不同。

## 许可证与第三方资源

**许可证待确认，当前尚未添加 LICENSE。** 原创代码可考虑 MIT，原创笔记可考虑 CC BY 4.0，最终授权范围需由权利人确认。

第三方代码、教材、论文、语料与图片分别遵循其原始许可；收集或下载不等于获得转载授权。来源或再分发资格未确认的材料保留在本地，公开入口优先使用官方链接。详情见 [资源与许可证索引](Resources/README.md#license-status)。
