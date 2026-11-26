# 项目结构与维护

## 目录定位

本仓库围绕理论、推导、手算、数值实现和独立 AI 编程组织学习。核心知识专题已经实际建立；没有内容的专题以 `.gitkeep` 保留，目录存在不表示学习或实现完成。

```text
Intern/
├── README.md
├── AGENTS.md
├── LEARNING_ROADMAP.md
├── LEARNING_PROGRESS.md
├── PROJECT_OVERVIEW.md
├── .gitignore
├── Python_Basis/
├── Mathematics/
├── Computer_Science_Basics/
├── Machine_Learning/
├── Deep_Learning/
├── Transformer/
├── LLM/
├── Multimodal/
├── Reinforcement_Learning/
├── AI_Programming/
├── Paper/
├── Vibe_Coding/
├── Resources/
└── 实习/                  # 仅本地，已排除；IDE 配置等本地目录亦不发布
```

共有 13 个公开知识/资源模块，303 个规划子目录（包括资源辅助分类 `Resources/External/`）。本轮新增 3 个一级模块、283 个子目录；完整清单的专题已实际存在，不再只是 Markdown 规划。主目录导航如下：

| 模块 | 用途 |
|---|---|
| [Python 基础与科学计算](Python_Basis/) | 语言机制、数组/张量语义及可读的数值编程 |
| [数学](Mathematics/) | 概念、几何、推导、手算、数值分析与优化 |
| [计算机基础](Computer_Science_Basics/) | 服务模型研发的体系结构、浮点、并行与分布式训练原理 |
| [传统机器学习](Machine_Learning/) | 目标函数、统计假设、训练与评估 |
| [深度学习](Deep_Learning/) | 自动求导、训练组件、经典网络及生成模型 |
| [Transformer](Transformer/) | 注意力、位置编码、架构和计算机制 |
| [大语言模型](LLM/) | 分词、架构、预训练、微调、后训练、推理和评估 |
| [多模态](Multimodal/) | 表征学习、跨模态对齐、融合与视觉语言模型 |
| [强化学习](Reinforcement_Learning/) | MDP、价值/策略方法、优势与策略优化 |
| [AI 综合编程](AI_Programming/) | 整合数学、数值计算、模型实现和调试的独立训练 |
| [论文学习](Paper/) | 按主题或论文组织阅读、复盘和技术讨论 |
| [Vibe Coding](Vibe_Coding/) | 独立的 AI 辅助编程学习与项目实践 |
| [公共资源](Resources/) | 来源、官方入口、许可证及本地资源公开状态 |

## 已有代表性文件

| 专题 | 当前路径 |
|---|---|
| Python 字符串练习 | [string.py](Python_Basis/Built_in_Types/String/string.py) |
| 概率综合笔记 | `Mathematics/Probability_and_Statistics/` 下的原有完整笔记 |
| SVD | [SVD.py](Mathematics/Linear_Algebra/Matrix_Decomposition/SVD/SVD.py) |
| 线性回归 / PCA | [Linear_Regression.py](Machine_Learning/Linear_Regression/Linear_Regression.py)、[PCA.py](Machine_Learning/PCA/PCA.py) |
| CNN / U-Net / ViT | [CNN 专题](Deep_Learning/CNN/)（本地 Notebook/数据已排除）、[UNet.py](Deep_Learning/UNet/UNet.py)、[ViT.ipynb](Deep_Learning/ViT/ViT.ipynb) |
| 交叉熵 | [CrossEntropyLoss.ipynb](Deep_Learning/Loss_Function/CrossEntropyLoss/CrossEntropyLoss.ipynb) |
| Attention / Transformer | [Attention.ipynb](Transformer/Attention/Attention.ipynb)、[transformer.py](Transformer/Transformer/transformer.py) |
| 正弦位置编码 | [Notebook](<Transformer/Positional_Encoding/Sinusoidal_Encoding/Sinusoidal Positional Encoding.ipynb>) |
| GPT / LoRA | [GPT2.py](LLM/Model_Architecture/GPT/GPT2.py)、[lora.ipynb](LLM/PEFT/LoRA/lora.ipynb) |
| BPE | `LLM/Tokenizer/BPE/bpe-tokenizer/` 本地完整第三方项目及语料，已排除 |
| Q-Learning / PPO | [Q_learning.py](Reinforcement_Learning/Q_Learning/Q_learning.py)、[PPO 专题](Reinforcement_Learning/PPO/)（PDF 仅本地） |
| 论文、教材和外部资料 | JEPA PDF、RL 教材包、`Resources/External/llm_interview_note/` 均本地保留；见[资源索引](Resources/README.md) |
| Vibe Coding | 原有两项目和内部结构完整保留，待权属与素材复核后再决定公开范围 |

没有检查或修复上述算法实现；SVM 目前只建立专题目录，未从历史资料中恢复缺失实现。真实进度见 [LEARNING_PROGRESS.md](LEARNING_PROGRESS.md)。

## 归属与命名

- 学科 / 专题 / 文件：`Topic.md`、`Topic.py`、`Topic_practice.py`、明确需要时的 `Topic_reference.py` 和交互用 `Topic.ipynb`；资源按需放 `Image/`、`Papers/`、`Resources/`。
- 数学中的 SVD 归 `Linear_Algebra/Matrix_Decomposition/`；PCA 归 ML；ViT 归 DL，多模态通过相对链接引用；复合概率笔记和综合 Attention Notebook 保留整份。
- 通用 RL 归强化学习；LLM 的 DPO/GRPO 归 `LLM/Post_Training/`，通过链接关联，不复制材料。
- 基础专题保存原理与局部实现，AI_Programming 保存完整综合计算问题；Python_Basis 不管理刷题，Vibe Coding 保持独立。
- 不要求每个专题有全部文件；不生成空笔记/占位实现。公开视图中仅含本地排除材料的专题同样以 `.gitkeep` 保留导航。

## 第三方与公开维护

下载不等于可以转载；原始链接、授权、署名及本地排除状态集中维护在 [Resources/README.md](Resources/README.md)。现有 PDF、来源不明配图、数据、外部项目和可能包含隐私的历史输出默认不分发。保留原文件，不通过删除资料实现排除。

根目录当前未初始化 Git；部分模块/资源包自带嵌套仓库，`LLM/.git` 也仍保留。未来建立统一仓库前须单独确定这些 Git 边界，避免误当作 gitlink。`.gitignore` 不取消嵌套仓库已有跟踪，不能据此保证其可直接发布；本次没有改索引、远程或历史。

许可证尚未决定；现有学习代码和笔记的原创/改写来源也需逐项补录。没有新增 LICENSE 或对第三方重新授权。

## 当前待完善事项

- 真实学习证据与复习记录；不据现有文件推断掌握程度。
- 本地历史输出的隐私复核，不清除现有输出。
- 原创文件来源、第三方许可、语料/数据和媒体的公开资格。
- 嵌套 Git 的统一管理方式；发布前重新核对全部候选文件和已跟踪内容。
- 资源链接与相对路径随实际新增内容维护，目录整理授权不延伸为未来自动重构权限。

本轮迁移只调整必要归属：SVD、GPT、LoRA、BPE、正弦位置编码；外部面试库整包归 Resources/External。私人规划整目录更名后仅保留在本地，原规划内容未改。详细本地审查记录已隔离，不在公开文档保存个人背景、科研、求职安排或过去代码错误汇总。
