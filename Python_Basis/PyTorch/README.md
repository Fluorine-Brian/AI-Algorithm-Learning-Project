# PyTorch 专项编程学习

通过任务、最小实验与独立练习，建立张量维度分析、向量化、梯度传播、模型构建和执行机制的理解。学习主线为：

**知识理解 → 最小示例 → Shape 推导 → 独立练习 → 测试验证 → 错误分析 → 学习复盘**

[专项学习路线](LEARNING_ROADMAP.md) · [学习进度](LEARNING_PROGRESS.md) · [仓库总路线](../../LEARNING_ROADMAP.md) · [协作规范](../../AGENTS.md)

## 模块与学习顺序

| 阶段 | 目标 | 优先级 |
|---|---|---|
| [01_Tensor_Fundamentals](01_Tensor_Fundamentals/) | 创建、属性、类型、索引、维度变换与拼接 | P0 |
| [02_Tensor_Computation](02_Tensor_Computation/) | 矩阵/批量计算、广播、索引归约、Mask、向量化与稳定性 | P0；复杂组合 P1 |
| [03_Autograd](03_Autograd/) | 观察计算图与梯度，手算验证，理解梯度控制与自定义反向 | P0；高阶/自定义 P1 |
| [04_Model_and_Training](04_Model_and_Training/) | 模块/参数管理、数据接口、原生训练、状态恢复与复现 | P0；Hooks P1 |
| [05_Advanced_PyTorch](05_Advanced_PyTorch/) | 存储、GPU 执行、混合精度、性能与函数变换/编译 API | P1；func/compile 深入 P2 |
| [06_Comprehensive_Exercises](06_Comprehensive_Exercises/) | 按难度组合 API、Shape 推导、梯度与执行行为 | Beginner P0；Intermediate P0/P1；Advanced P1/P2 |

数字表示建议顺序，不是日程。先完成阶段 01—04 的 P0，再按问题进入 P1/P2。综合练习从第一阶段就可穿插：Beginner 对应 01/02 基础，Intermediate 对应 02/03，Advanced 对应 03—05；没有 GPU 也可先做 CPU 可完成的内容，未运行的 GPU 实验记为未执行。

## 实际目录

```text
PyTorch/
├── README.md
├── LEARNING_ROADMAP.md
├── LEARNING_PROGRESS.md
├── 01_Tensor_Fundamentals/
│   ├── Tensor_Creation/
│   ├── Tensor_Attributes/
│   ├── Dtype_and_Device/
│   ├── Type_Conversion/
│   ├── Indexing_and_Slicing/
│   ├── Shape_Manipulation/
│   └── Concatenation_and_Splitting/
├── 02_Tensor_Computation/
│   ├── Elementwise_Operations/
│   ├── Reduction_Operations/
│   ├── Broadcasting/
│   ├── Matrix_Multiplication/
│   ├── Batch_Matrix_Multiplication/
│   ├── Einsum/
│   ├── Masking/
│   ├── Gather_and_Scatter/
│   ├── Sorting_and_TopK/
│   ├── Vectorization/
│   └── Numerical_Stability/
├── 03_Autograd/
│   ├── Computational_Graph/
│   ├── Requires_Grad/
│   ├── Backward/
│   ├── Gradient_Accumulation/
│   ├── Leaf_Tensor/
│   ├── Detach_and_No_Grad/
│   ├── Inplace_Operations/
│   ├── Higher_Order_Gradients/
│   └── Custom_Autograd/
├── 04_Model_and_Training/
│   ├── NN_Module/
│   ├── Parameter_and_Buffer/
│   ├── Module_Containers/
│   ├── Dataset_and_DataLoader/
│   ├── Training_Loop/
│   ├── Optimizer_Usage/
│   ├── Train_and_Eval/
│   ├── Hooks/
│   ├── Checkpoint/
│   └── Reproducibility/
├── 05_Advanced_PyTorch/
│   ├── Tensor_Storage/
│   ├── Stride_and_Contiguous/
│   ├── View_and_Copy/
│   ├── CUDA_Execution/
│   ├── CUDA_Memory/
│   ├── Mixed_Precision/
│   ├── Profiler/
│   ├── Torch_Func/
│   └── Torch_Compile/
├── 06_Comprehensive_Exercises/
│   ├── Beginner/
│   ├── Intermediate/
│   └── Advanced/
└── nn-zero-to-hero/             # 本地第三方参考仓库，非学习阶段
```

六个学习阶段目前只有目录和占位文件，尚未生成课程 Notebook 或题目答案。目录存在不表示掌握，实际状态见进度表。

另有本地第三方参考库 `nn-zero-to-hero/`，本次未移动、复制或修改其内容。该目录带有独立 `.git` 和 MIT LICENSE，应保留上游署名与许可；不把其 Notebook 或代码计为自主完成的课程。GitHub 发布前需明确它与根仓库的管理边界，本次不将其转换为子模块、不解除跟踪或改动 Git 历史。

## 专题文件规范

每个专题按需使用：

```text
Matrix_Multiplication/
├── Matrix_Multiplication.ipynb  # 知识、API、最小示例和形状分析
├── Exercises.ipynb              # 独立题目、TODO 和独立测试单元
└── Notes.md                     # 错误复盘与重要结论
```

上述为未来命名约定，不是本次生成文件。完整训练小程序可另用 Python 文件，不要求每个专题具备全部文件；不按单个 API 建目录。空叶子用 `.gitkeep`，新增实际内容后只在授权范围内清理不再需要的占位文件。

### 知识学习 Notebook

每个专题依次包含：

1. 学习目标。
2. 核心概念及使用场景。
3. API 语法、关键参数及版本约定。
4. 最小可运行示例。
5. 输入/输出的 **Shape、Dtype、Device**；运行前先预测 Shape。
6. 常见错误、触发条件与原因。
7. 易混 API 的区别，例如 view/reshape、expand/repeat、detach/clone。
8. 实际模型中的使用场景，通过链接引用原学科，不重复实现完整模型。

讲解以少量示例支持理解，不复制整篇 API 文档。涉及随机数时说明种子；有副作用、共享存储、梯度中断或设备限制时明确标注。

### 独立编程练习 Notebook

每题包含：

1. 题目编号与名称。
2. 难度。
3. 训练目标。
4. 题目描述。
5. 输入输出要求。
6. 张量形状要求及允许的广播。
7. 示例输入与预期结果。
8. 必要函数签名与 TODO。
9. 测试用例。
10. 可选的分层提示。

题目编号可用 `PT-02-001`，表示阶段 02 的一道题；题目按实际任务逐步设计，不预先批量生成。

**先写函数约定和待完成部分，测试放在单独单元。** TODO、测试辅助代码和提示不得提前实现被考查的核心逻辑。题目可限制或允许特定 API，但必须写明目的；以掌握 PyTorch 操作为目标的练习允许使用对应 API，不把所有练习都变成从零实现数学算子。

默认不提供完整答案；仅在学习者明确要求时提供参考实现。学习者提交后先沿原始思路分析，不覆盖其实现。

### 正确性验证与实验记录

- 同时检查实际数值、Shape、边界、必要的梯度、Dtype 和 Device；不能只验证 Shape。
- 浮点比较使用明确的容差和 `torch.testing.assert_close` 等工具；记录 NaN/Inf、空张量、单元素、非 contiguous、广播和重复索引的约定。
- 梯度题先手算小例子，再比较 Autograd/数值差分；只在所需条件成立时使用 gradcheck，不把不可微点或随机行为误判为实现错误。
- 训练小实验核对参数是否更新、冻结是否正确、train/eval 差异、梯度清零及 checkpoint 恢复；单纯 loss 下降不是充分验证。
- GPU 计时说明预热、同步和计时范围；记录硬件、框架版本、精度、输入大小及显存口径。CPU 模拟不算 GPU 实验，不虚构速度或显存数据。
- 本次不安装依赖、执行 Notebook、训练或 GPU 实验；后续任务明确范围后再运行。Notebook 保留原输出、执行记录与元数据。

## 与其他模块的边界

| 内容 | 主要位置 |
|---|---|
| PyTorch API、执行行为与最小实验 | 本模块 |
| CNN、Transformer、LoRA 等完整模型/算法手撕 | [Deep_Learning](../../Deep_Learning/)、[Transformer](../../Transformer/)、[LLM](../../LLM/) 等原专题 |
| GPU 架构、通信与硬件性能原理 | [Computer_Science_Basics](../../Computer_Science_Basics/) |
| 分布式策略、混合精度/显存优化方案、训练与推理框架 | [LLM_Engineering](../../LLM_Engineering/) |
| 跨组件模型研发与工程对照实验 | [AI_Programming](../../AI_Programming/) |

PyTorch 的 Gradient Accumulation 观察 autograd 梯度如何相加；工程目录讨论有效 batch 与训练策略。Mixed Precision、Profiler 等在此只做对应 API 和最小行为实验。Dataset/DataLoader 只覆盖模型训练基础接口，不扩展数据工程。综合题采用编程题形式，但不引入传统数据结构、LeetCode 或竞赛刷题路线。

<a id="resources"></a>
## 推荐资源

入口核验日期：2026-12-12。基础以 R1 配合 R3，遇到概念问题用 R2/R7，进阶按需查 R5/R6；不要求完整学完所有课程。后续按实际 PyTorch 版本查询 API，不以在线 latest 文档替换当前环境。

| 编号 | 资源 | 在本模块的用法 |
|---|---|---|
| R1 | [Learn PyTorch for Deep Learning](https://www.learnpytorch.io/) | 作者课程：选择张量基础和原生训练流程，练习前先预测输出 |
| R2 | [动手学深度学习](https://zh.d2l.ai/) | 作者教材：结合数据操作、自动微分和训练概念，不重复搬入完整模型章节 |
| R3 | [PyTorch 官方基础教程](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) | 核对张量、模块、数据接口、自动求导和训练基本行为 |
| R4 | [PyTorch 官方视频教程](https://docs.pytorch.org/tutorials/beginner/introyt/introyt_index.html) | 直观入门与实验演示，按薄弱专题选看 |
| R5 | [PyTorch Recipes](https://docs.pytorch.org/tutorials/recipes_index.html) | 按 checkpoint、AMP、profiler 等任务检索短示例 |
| R6 | [PyTorch Deep Dive](https://docs.pytorch.org/tutorials/deep-dive.html) | 官方进阶入口：存储、执行、函数变换和编译等机制按版本选择 |
| R7 | [Karpathy Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) | 从计算图和反向传播建立直觉，不复制整套模型实现 |
| R8 | [Deep-ML](https://www.deep-ml.com/) | 补充编程题形式与任务灵感；不把所有题目视为 PyTorch 专项，也不复制题库或答案 |

官方文档主要作为 API 查询、错误解释与进阶参考；课程用于建立直觉，独立练习必须自己设计与完成。仅链接第三方内容，不下载或复制完整课程、题库和代码。上游源码、文档、图片、题目及数据的授权分别核验；本仓库许可证状态见 [资源与许可索引](../../Resources/README.md#license-status)。

## 学习状态与维护

每次完成具体任务后，根据真实证据更新 [专项进度](LEARNING_PROGRESS.md)，区分理论、示例、独立练习、验证和复习。未验证和失败结果如实记录，存在 Notebook 或能调用 API 不等于掌握。迁移现有文件前先检查冲突、导入与相对路径，保留学习者原始实现和输出。
