# PyTorch 学习进度

[模块首页](README.md) · [学习路线](LEARNING_ROADMAP.md)

初始化日期：2026-12-12。本次仅建立目录与学习规划；整理前 14 个专题只有占位文件，未发现已有 Notebook 或练习代码。以下不推断学习者在其他场景下的实际知识或能力。

检查过程中另发现本地第三方 `nn-zero-to-hero/` 参考库，完整保留且未扫描内部课程；不计入六阶段练习、独立完成或验证记录。

## 状态约定

- **待学习**：尚无本模块学习证据，可理解为本模块记录未开始，不等同于从未接触。
- **理论已学习**：可解释概念与关键行为，并有笔记或口述记录。
- **示例已练习**：实际运行、修改示例，写出 Shape/Dtype/Device 与输出解释。
- **已独立完成练习**：记录独立完成范围、使用的提示与参考。
- **已通过验证**：有数值、边界和必要梯度/设备测试的执行证据。
- **已复习**：复习后能解释、重写或定位同类错误。

各项独立记录，不自动互相推定。表格中的“—”表示待记录/未确认；“未执行”仅描述本次没有执行验证，不表示历史测试失败。后续各列可填日期与证据的相对链接，验证失败则保留失败记录，不勾选通过。

## 专题记录

### 01_Tensor_Fundamentals · 张量基础

| 专题 | 当前状态 | 理论 | 示例 | 独立练习 | 验证 | 复习 |
|---|---|---|---|---|---|---|
| [Tensor_Creation](01_Tensor_Fundamentals/Tensor_Creation/) | 待学习 | — | — | — | 未执行 | — |
| [Tensor_Attributes](01_Tensor_Fundamentals/Tensor_Attributes/) | 待学习 | — | — | — | 未执行 | — |
| [Dtype_and_Device](01_Tensor_Fundamentals/Dtype_and_Device/) | 待学习 | — | — | — | 未执行 | — |
| [Type_Conversion](01_Tensor_Fundamentals/Type_Conversion/) | 待学习 | — | — | — | 未执行 | — |
| [Indexing_and_Slicing](01_Tensor_Fundamentals/Indexing_and_Slicing/) | 待学习 | — | — | — | 未执行 | — |
| [Shape_Manipulation](01_Tensor_Fundamentals/Shape_Manipulation/) | 待学习 | — | — | — | 未执行 | — |
| [Concatenation_and_Splitting](01_Tensor_Fundamentals/Concatenation_and_Splitting/) | 待学习 | — | — | — | 未执行 | — |

### 02_Tensor_Computation · 张量计算

| 专题 | 当前状态 | 理论 | 示例 | 独立练习 | 验证 | 复习 |
|---|---|---|---|---|---|---|
| [Elementwise_Operations](02_Tensor_Computation/Elementwise_Operations/) | 待学习 | — | — | — | 未执行 | — |
| [Reduction_Operations](02_Tensor_Computation/Reduction_Operations/) | 待学习 | — | — | — | 未执行 | — |
| [Broadcasting](02_Tensor_Computation/Broadcasting/) | 待学习 | — | — | — | 未执行 | — |
| [Matrix_Multiplication](02_Tensor_Computation/Matrix_Multiplication/) | 待学习 | — | — | — | 未执行 | — |
| [Batch_Matrix_Multiplication](02_Tensor_Computation/Batch_Matrix_Multiplication/) | 待学习 | — | — | — | 未执行 | — |
| [Einsum](02_Tensor_Computation/Einsum/) | 待学习 | — | — | — | 未执行 | — |
| [Masking](02_Tensor_Computation/Masking/) | 待学习 | — | — | — | 未执行 | — |
| [Gather_and_Scatter](02_Tensor_Computation/Gather_and_Scatter/) | 待学习 | — | — | — | 未执行 | — |
| [Sorting_and_TopK](02_Tensor_Computation/Sorting_and_TopK/) | 待学习 | — | — | — | 未执行 | — |
| [Vectorization](02_Tensor_Computation/Vectorization/) | 待学习 | — | — | — | 未执行 | — |
| [Numerical_Stability](02_Tensor_Computation/Numerical_Stability/) | 待学习 | — | — | — | 未执行 | — |

### 03_Autograd · 自动求导

| 专题 | 当前状态 | 理论 | 示例 | 独立练习 | 验证 | 复习 |
|---|---|---|---|---|---|---|
| [Computational_Graph](03_Autograd/Computational_Graph/) | 待学习 | — | — | — | 未执行 | — |
| [Requires_Grad](03_Autograd/Requires_Grad/) | 待学习 | — | — | — | 未执行 | — |
| [Backward](03_Autograd/Backward/) | 待学习 | — | — | — | 未执行 | — |
| [Gradient_Accumulation](03_Autograd/Gradient_Accumulation/) | 待学习 | — | — | — | 未执行 | — |
| [Leaf_Tensor](03_Autograd/Leaf_Tensor/) | 待学习 | — | — | — | 未执行 | — |
| [Detach_and_No_Grad](03_Autograd/Detach_and_No_Grad/) | 待学习 | — | — | — | 未执行 | — |
| [Inplace_Operations](03_Autograd/Inplace_Operations/) | 待学习 | — | — | — | 未执行 | — |
| [Higher_Order_Gradients](03_Autograd/Higher_Order_Gradients/) | 待学习 | — | — | — | 未执行 | — |
| [Custom_Autograd](03_Autograd/Custom_Autograd/) | 待学习 | — | — | — | 未执行 | — |

### 04_Model_and_Training · 模型构建与训练

| 专题 | 当前状态 | 理论 | 示例 | 独立练习 | 验证 | 复习 |
|---|---|---|---|---|---|---|
| [NN_Module](04_Model_and_Training/NN_Module/) | 待学习 | — | — | — | 未执行 | — |
| [Parameter_and_Buffer](04_Model_and_Training/Parameter_and_Buffer/) | 待学习 | — | — | — | 未执行 | — |
| [Module_Containers](04_Model_and_Training/Module_Containers/) | 待学习 | — | — | — | 未执行 | — |
| [Dataset_and_DataLoader](04_Model_and_Training/Dataset_and_DataLoader/) | 待学习 | — | — | — | 未执行 | — |
| [Training_Loop](04_Model_and_Training/Training_Loop/) | 待学习 | — | — | — | 未执行 | — |
| [Optimizer_Usage](04_Model_and_Training/Optimizer_Usage/) | 待学习 | — | — | — | 未执行 | — |
| [Train_and_Eval](04_Model_and_Training/Train_and_Eval/) | 待学习 | — | — | — | 未执行 | — |
| [Hooks](04_Model_and_Training/Hooks/) | 待学习 | — | — | — | 未执行 | — |
| [Checkpoint](04_Model_and_Training/Checkpoint/) | 待学习 | — | — | — | 未执行 | — |
| [Reproducibility](04_Model_and_Training/Reproducibility/) | 待学习 | — | — | — | 未执行 | — |

### 05_Advanced_PyTorch · 进阶机制

| 专题 | 当前状态 | 理论 | 示例 | 独立练习 | 验证 | 复习 |
|---|---|---|---|---|---|---|
| [Tensor_Storage](05_Advanced_PyTorch/Tensor_Storage/) | 待学习 | — | — | — | 未执行 | — |
| [Stride_and_Contiguous](05_Advanced_PyTorch/Stride_and_Contiguous/) | 待学习 | — | — | — | 未执行 | — |
| [View_and_Copy](05_Advanced_PyTorch/View_and_Copy/) | 待学习 | — | — | — | 未执行 | — |
| [CUDA_Execution](05_Advanced_PyTorch/CUDA_Execution/) | 待学习 | — | — | — | 未执行 | — |
| [CUDA_Memory](05_Advanced_PyTorch/CUDA_Memory/) | 待学习 | — | — | — | 未执行 | — |
| [Mixed_Precision](05_Advanced_PyTorch/Mixed_Precision/) | 待学习 | — | — | — | 未执行 | — |
| [Profiler](05_Advanced_PyTorch/Profiler/) | 待学习 | — | — | — | 未执行 | — |
| [Torch_Func](05_Advanced_PyTorch/Torch_Func/) | 待学习 | — | — | — | 未执行 | — |
| [Torch_Compile](05_Advanced_PyTorch/Torch_Compile/) | 待学习 | — | — | — | 未执行 | — |

### 06_Comprehensive_Exercises · 综合编程练习

| 专题 | 当前状态 | 理论 | 示例 | 独立练习 | 验证 | 复习 |
|---|---|---|---|---|---|---|
| [Beginner](06_Comprehensive_Exercises/Beginner/) | 待学习 | — | — | — | 未执行 | — |
| [Intermediate](06_Comprehensive_Exercises/Intermediate/) | 待学习 | — | — | — | 未执行 | — |
| [Advanced](06_Comprehensive_Exercises/Advanced/) | 待学习 | — | — | — | 未执行 | — |

## 后续记录方式

每次记录题目编号、完成范围、Shape 推导、参考来源、实际运行环境、验证结果与错误复盘，优先链接专题中的 `Exercises.ipynb` 或 `Notes.md`。示例练习与独立实现分开标记；不把第三方答案或其他学科的模型文件自动计为本模块学习成果。GPU 条件不足的任务保留“未执行”，不使用模拟结果填充 GPU 性能结论。
