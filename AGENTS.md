# 仓库协作规范

## 定位与边界

- 面向通用 AI 学习者，连接 Python、数学、数值分析、计算机基础、机器学习、深度学习、基础模型、强化学习、独立编程、论文阅读及 Vibe Coding。
- 学习范围见 [LEARNING_ROADMAP.md](LEARNING_ROADMAP.md)，结构见 [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)。不管理数据结构题、竞赛编程、个人科研履历或具体求职安排；不制定固定日历任务。
- 计算机基础服务模型研发；LLM_Engineering 管理分布式训练、训练/推理框架、效率优化、压缩与性能分析，不扩展为完整 AI Infra/软件工程路线。CUDA/Triton 底层优化为 P2 选学。Agent 以推理、规划、记忆、强化学习及评测为主；Vibe Coding 是独立实践模块。
- 不设大模型数据工程模块；保留训练必需的 Tokenizer、Dataset/DataLoader、Padding、Attention Mask、Chat Template 和 Label Mask 基础，不扩展数据清洗、去重、合成或处理平台。

## 目录与命名

- 一级目录按学科，下面按知识点、方法或模型组织；同专题笔记、代码、Notebook 和资源集中保存。规划专题已实际建立，空专题用 `.gitkeep`，不生成空白笔记或占位实现。
- `<Topic>.md`：概念、公式、推导、例题和复盘；`<Topic>.py`：实现；`<Topic>_practice.py`：独立训练；`<Topic>_reference.py`：明确需要时保存参考答案；`<Topic>.ipynb`：交互实验。
- `Image/`、`Papers/`、`Resources/` 按需使用。保留综合笔记与多专题 Notebook，不为整齐而强拆或重写。新增真实内容后可在授权范围内移除该专题不再需要的 `.gitkeep`。
- SVD 归矩阵分解，PCA 归 ML，ViT 归 DL；跨模块用相对链接。通用 RL 归强化学习，LLM 的 DPO/GRPO 归后训练；既有论文和参考实现不重复复制。
- 数学专题负责原理与局部数值实现；AI_Programming 负责跨知识点的完整计算问题，不重复堆放相同答案。Python_Basis 聚焦语言、NumPy/PyTorch 基础。
- 一个知识点只有一个主要归属：PyTorch 执行机制归 Python_Basis/PyTorch；GPU 与集合通信原理归 Computer_Science_Basics；Attention/KV Cache 原理归 Transformer；LoRA、MoE、SFT、后训练算法归 LLM；分布式训练策略及工程机制归 LLM_Engineering；跨组件训练与评测实践归 AI_Programming。其他位置用相对链接引用，不复制相同笔记或实现。
- 通用 PPO 归 Reinforcement_Learning/PPO，LLM 应用归 LLM/Post_Training/PPO；蒸馏基础损失归 Deep_Learning/Loss_Function/Knowledge_Distillation，大模型蒸馏归 LLM/Post_Training/Distillation。算法 PEFT 与框架 PEFT 分开组织。

## 理论、数学与综合编程

- 默认中文并保留必要英文术语。解释背景、假设、设计动机、原理、推导、结构、训练目标、方法差异及适用范围，不只罗列定义。
- 数学兼顾几何意义、公式推导、手算例题和数值实现；注明条件、误差、收敛性和稳定性。区分求根 Newton Method 与优化 Newton Method。
- AI 模型说明张量维度、广播、归一化轴、mask、梯度和时间/空间复杂度。
- 综合编程先明确输入输出、数据约定、数值精度和验证方式；用 Python、NumPy 或 PyTorch 中适合的一种，不机械提供三份实现。

## 独立手撕与评审

1. 默认提供分层提示、最小框架与 TODO，不直接生成完整答案或提前实现核心考查部分。
2. 学习者提交后，优先沿原始思路检查原因，给最小修改提示；不擅自覆盖、重写或替换实现。
3. 明确要求参考答案时再给完整实现，并与独立练习区分。核心考查逻辑使用基础运算，高层 API 可作参考验证。
4. 检查公式、维度、边界、数值稳定性、必要的梯度及复杂度；使用有意义的小输入与对照，不把 shape 输出当作正确性证明。
5. 存量代码可为参考、改写或草稿；来源和独立完成程度未知时如实记录，不据文件或错误推断能力。
6. 区分基础运算手撕与框架使用实践，分别记录独立部分、框架配置、参考来源和实际执行结果。分布式验证检查采样、梯度同步、有效 batch、loss 归约和 checkpoint 恢复，并与小规模单卡基准按合理容差比较；多进程模拟不等同于多 GPU 验证。
7. 性能测试记录硬件/卡数、系统与框架版本、模型、精度、batch、输入/输出序列长度、并发、预热、同步和计时边界；区分峰值/实际显存、延迟分位数、吞吐量、TTFT/TPOT 与 MFU 口径。不虚构实验或 benchmark，未执行即标未执行。

## 文档、来源与安全

- 区分资料收集、已有代码、理论、推导、独立实现、验证和复习；只按真实证据更新 [LEARNING_PROGRESS.md](LEARNING_PROGRESS.md)，不自动勾选未验证状态。
- 修改已有学习文件须有当次任务明确授权。路径调整仅修改必要源码，保留 Notebook 输出、执行记录和元数据，不顺便修复算法。
- 资源须记录官方来源和逐项许可证；未确认版权/隐私公开资格的内容保留本地并排除。根目录许可不能重新授权第三方；公开文档不写个人身份、绝对本地路径或私人规划。
- `.gitignore` 不会取消已跟踪文件；发现嵌套 Git、敏感内容或版权疑点时报告，不自行改历史或解除跟踪，不打印完整凭据。
- 不擅自删除、移动、重命名、重构或覆盖目标；一次整理授权不延续为未来权限。操作限定任务工作区，先检查冲突和引用，保留现有学习资料。
- 不运行未知脚本/Notebook、不安装依赖、不下载数据、不启动训练/GPU、不进行 Git 写操作，除非相应任务明确授权。大数据与外部包仅做必要检查，避免全仓扫描和过度工程化。
- 完成当前请求后停止，不自行开始下一项学习任务。
