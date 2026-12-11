# 项目结构与维护

本仓库围绕数学、算法、独立实现与模型研发实践组织知识。专题目录实际存在，但 `.gitkeep`、资料和代码文件均不代表学习或验证完成；状态以 [LEARNING_PROGRESS.md](LEARNING_PROGRESS.md) 的真实证据为准。完整知识清单与优先级见 [LEARNING_ROADMAP.md](LEARNING_ROADMAP.md)。

## 当前目录

以下为当前一级模块及本次扩充的主要分支，省略已稳定的深层专题和仅本地资源：

```text
Intern/
├── README.md
├── AGENTS.md
├── LEARNING_ROADMAP.md
├── LEARNING_PROGRESS.md
├── PROJECT_OVERVIEW.md
├── .gitignore
├── Python_Basis/
│   └── PyTorch/                     # 6 阶段、49 个专题及模块说明/路线/进度
│       ├── 01_Tensor_Fundamentals/
│       ├── 02_Tensor_Computation/
│       ├── 03_Autograd/
│       ├── 04_Model_and_Training/
│       ├── 05_Advanced_PyTorch/
│       ├── 06_Comprehensive_Exercises/
│       └── nn-zero-to-hero/          # 本地第三方参考，独立 Git 边界待明确
├── Mathematics/
├── Computer_Science_Basics/
│   ├── Computer_Architecture/
│   ├── Floating_Point/
│   ├── Operating_System/
│   ├── Parallel_Computing/
│   │   └── Collective_Communication/
│   │       ├── AllReduce/
│   │       ├── AllGather/
│   │       ├── ReduceScatter/
│   │       └── All_to_All/
│   ├── GPU_Architecture/
│   ├── CUDA_Basics/
│   └── Performance_Analysis/
├── Machine_Learning/
├── Deep_Learning/
├── Transformer/                      # 包含新增 MLA、长上下文等专题
├── LLM/                              # 训练目标、后训练、生成算法与评测
├── LLM_Engineering/
│   ├── Distributed_Training/
│   ├── Training_Frameworks/
│   ├── Training_Optimization/
│   ├── Inference_Optimization/
│   ├── Inference_Frameworks/
│   ├── Model_Compression/
│   │   ├── Quantization/
│   │   └── Pruning/
│   ├── Kernel_Optimization/
│   └── Profiling_and_Benchmarking/
├── Multimodal/
│   ├── Vision_Language_Training/
│   ├── Video_Understanding/
│   └── Evaluation/
├── Reinforcement_Learning/
├── AI_Programming/                   # 原有 14 个 + 新增 11 个综合实践专题
├── Paper/
├── Vibe_Coding/
├── Resources/
│   └── README.md                     # 官方入口、来源与公开状态
└── 实习/                             # 仅本地，不公开
```

## 模块定位与主要归属

采用一个知识点一个主要位置，其他专题用相对链接引用；理论、工程应用与综合实验可以区分，不重复保存同一份代码或笔记。

| 模块 | 主要归属 |
|---|---|
| [Python_Basis](Python_Basis/) | Python/NumPy；[PyTorch 专项](Python_Basis/PyTorch/README.md) 按六阶段组织 API、维度推导、autograd、原生训练与最小执行机制实验，详见 [专项路线](Python_Basis/PyTorch/LEARNING_ROADMAP.md) |
| [Mathematics](Mathematics/) | 数学概念、几何、推导、手算、数值分析、最优化与信息论 |
| [Computer_Science_Basics](Computer_Science_Basics/) | CPU/GPU、浮点、内存、GPU 架构、集合通信基本原理、Roofline |
| [Machine_Learning](Machine_Learning/) | 传统 ML 的模型假设、目标、优化、泛化与评估 |
| [Deep_Learning](Deep_Learning/) | 网络组件、经典模型与生成模型；知识蒸馏基础损失 |
| [Transformer](Transformer/) | Attention、位置编码、现代架构、KV Cache；FlashAttention 的 Online Softmax、分块与 IO-aware 算法 |
| [LLM](LLM/) | 预训练目标、LoRA/PEFT、MoE、SFT、后训练、推理采样、Reasoning 与模型质量评测 |
| [LLM_Engineering](LLM_Engineering/) | 分布式训练策略、框架使用、混合精度/累积/重计算、缓存调度、压缩、profiling；CUDA/Triton kernel 优化仅 P2 |
| [Multimodal](Multimodal/) | 跨模态表征、视觉语言架构与训练、视频理解和 VLM 评测；ViT 引用 DL |
| [Reinforcement_Learning](Reinforcement_Learning/) | 通用 RL 理论与算法，包含通用 PPO；LLM 应用引用 LLM/Post_Training/PPO |
| [AI_Programming](AI_Programming/) | 跨组件的独立编程、单卡/分布式训练、LLM/VLM 训练推理与评测的综合实验 |
| [Paper](Paper/) | 按主题组织论文阅读、原理分析与技术讨论 |
| [Vibe_Coding](Vibe_Coding/) | 独立的 AI 辅助编程学习与项目实践，已有项目结构保留 |
| [Resources](Resources/) | 官方课程、文档及外部资源来源、许可与公开范围索引 |

具体边界：PyTorch 的 Profiler/CUDA Memory/Torch Compile 保存工具机制，工程模块保存测量协议和优化分析，AI_Programming 保存完整实验。LoRA 算法与 PEFT 框架使用分开；蒸馏损失归 DL，LLM 蒸馏方法归 LLM/Post_Training/Distillation；KV Cache 算法归 Transformer，缓存分配/调度及 Prefill/Decode 性能归工程模块。

分布式训练与训练效率已统一到 LLM_Engineering，计算机基础不再保留 Distributed_Training、Training_Efficiency 两套目录。原 ZeRO_and_FSDP 空专题拆分为工程下独立 FSDP、ZeRO；集合通信基础位于 Parallel_Computing/Collective_Communication。上述旧目录仅含占位文件，没有迁移算法或训练内容。

## 已有代表性文件

| 方向 | 文件或入口 |
|---|---|
| Python | [string.py](Python_Basis/Built_in_Types/String/string.py) |
| 数学 / ML | [概率笔记专题](Mathematics/Probability_and_Statistics/)、[SVD.py](Mathematics/Linear_Algebra/Matrix_Decomposition/SVD/SVD.py)、[线性回归](Machine_Learning/Linear_Regression/Linear_Regression.py)、[PCA](Machine_Learning/PCA/PCA.py) |
| 深度学习 | [UNet.py](Deep_Learning/UNet/UNet.py)、[ViT.ipynb](Deep_Learning/ViT/ViT.ipynb)、[CrossEntropyLoss](Deep_Learning/Loss_Function/CrossEntropyLoss/CrossEntropyLoss.ipynb)、[RMSNorm.ipynb](Deep_Learning/Normalization/RMSNorm/RMSNorm.ipynb) |
| Transformer | [Attention.ipynb](Transformer/Attention/Attention.ipynb)、[transformer.py](Transformer/Transformer/transformer.py)、[正弦位置编码](<Transformer/Positional_Encoding/Sinusoidal_Encoding/Sinusoidal Positional Encoding.ipynb>) |
| LLM | [GPT2.py](LLM/Model_Architecture/GPT/GPT2.py)、[lora.ipynb](LLM/PEFT/LoRA/lora.ipynb) |
| RL | [Q_learning.py](Reinforcement_Learning/Q_Learning/Q_learning.py) |
| 本地资源 | JEPA/PPO PDF、数学与 RL 教材、BPE/语料、外部面试库、CNN Notebook/数据及 Vibe Coding 两项目，公开范围见资源索引 |

这里只确认文件存在，不在本次审查或修复算法，也不依据文件推断独立完成程度。

## 文件组织与验证

专题按需使用 `Topic.md`、`Topic.py`、`Topic_practice.py`、明确需要时的 `Topic_reference.py`、`Topic.ipynb` 和 `Image/`、`Papers/`、`Resources/`。保留多专题 Notebook，不强拆；空叶子目录用 `.gitkeep`，不生成空白教程或模型答案。

手撕先给提示与 TODO，由学习者完成核心逻辑；框架实践明确调用范围。分布式验证检查全局 batch、采样、梯度归约和恢复，模拟不等同多卡实测。性能记录必须包含硬件/卡数、软件/模型版本、精度、batch、输入/输出长度、并发、预热、同步与计时口径，不记录未执行的成绩。当前目录建设不授权自动下载或启动 GPU 实验。

## 公开范围与待完善事项

- 官方资源集中维护于 [Resources/README.md](Resources/README.md#llm-engineering-resources)，不在每个文档重复完整资源清单；CS336 为大模型主线，跳过数据工程专项。
- 不建立 LLM_Data、刷题/ACM 或个人科研模块。训练必需的 tokenizer、数据接口和 mask 基础继续保留。
- `.gitignore` 排除私人规划、来源/版权未确认资源、数据、权重、训练日志、profiling 结果、编译缓存及敏感配置；不删除本地资料实现排除，规则不会取消已有跟踪。
- 根仓库已初始化。公开前仍需检查已跟踪文件、第三方项目的独立 Git 边界、Notebook 历史输出中的隐私与图片许可；本次不改 Git 索引、远程或历史。
- 原创代码与笔记的来源、第三方材料许可证仍需逐项补录；本项目 LICENSE 待确认，不自动重授权任何资源。
- 后续框架实验需要单独选择版本、操作系统、CUDA/驱动和硬件。目录存在不承诺当前 Windows/单卡环境能运行所有框架或多卡实验。
- 新增模块均待学习，验收标准见 Roadmap，真实过程与失败结果写入进度。文件移动与整理只在当次任务授权范围内进行。
