# PyTorch 专项学习路线

[模块首页与 Notebook 规范](README.md) · [学习进度](LEARNING_PROGRESS.md) · [全仓路线](../../LEARNING_ROADMAP.md)

本路线通过小型实验与独立编程理解 PyTorch，不以 API 名称记忆或照抄教程为目标。下面是任务设计与验收规划，**本次不生成题目答案、课程 Notebook 或训练脚本**。

## 优先级、顺序与共同验收

- **P0**：Tensor 基础、常用张量计算、Autograd、Module/Parameter 与原生训练流程。
- **P1**：复杂批量/索引/向量化、高阶与自定义梯度、张量存储、GPU 执行、AMP 和 Profiler。
- **P2**：torch.func/torch.compile 进阶及复杂性能机制，按具体问题选择，不作为先修门槛。
- 阶段顺序为 01 → 02 → 03 → 04 → 05；每张表从上到下是建议专题顺序，同阶段可按依赖回看，不安排日期。
- 06 的练习穿插进行：01/02 基础对应 Beginner，02/03 对应 Intermediate，03—05 对应 Advanced。梯度实验先具备链式法则和基础计算，复杂性能实验先具备正确性基准。
- 每题先写 Shape/Dtype/Device 与数学预期，再独立实现、执行测试和复盘；结果必须同时覆盖值、形状、边界及必要梯度，不能仅凭无报错或 shape 正确通过。
- API 列是检索与练习范围，不要求一次记住全部参数；同一主题结合最小示例掌握。禁止在 TODO 或测试辅助代码中提前完成被考查的逻辑。
- 资源编号 R1—R8 对应 [README 资源表](README.md#resources)，每行给出主参考与补充。官方查询应匹配实际 PyTorch 版本；遇到环境限制，记录未执行而非虚构通过。

## 01 · Tensor Fundamentals：张量基础

先能描述每个轴的意义，再练习创建、读取、索引与重排。Scalar 的 shape 为零维；一维向量与二维行/列向量分开讨论。存储深入机制在阶段 05，不在入门阶段要求底层源码。

| 专题（按建议顺序） | 学习目标与核心知识 | 重点 API | 优先级 | 建议练习任务 | 常见错误 | 掌握与验收标准 | 资源 |
|---|---|---|---|---|---|---|---|
| [Tensor_Creation](01_Tensor_Fundamentals/Tensor_Creation/) | 区分标量、向量、矩阵与高维张量；按规格构造数据 | tensor/as_tensor/from_numpy；zeros/ones/empty/full/arange/linspace；rand/randn/randint；zeros_like/ones_like | P0 | 按给定 shape、值域、分布构造输入并检查样本 | 把 empty 当作零初始化；浮点 arange 边界误判 | 构造值、形状、类型正确；解释分配与共享的基本差异 | R1/R3 |
| [Tensor_Attributes](01_Tensor_Fundamentals/Tensor_Attributes/) | 读取并解释形状、维数与元素数量 | shape、size()、ndim、dim()、numel()、dtype、device | P0 | 运行前写出零维、1D、行/列向量和高维张量属性 | 把 shape 属性当函数；混淆维度数与维度长度 | 无需运行即可推导属性；用 numel 验证维度变换 | R1/R3 |
| [Dtype_and_Device](01_Tensor_Fundamentals/Dtype_and_Device/) | 选择浮点、整数、布尔类型与 CPU/GPU 位置 | float32/float64/float16/bfloat16/int64/bool；to/cpu/cuda | P0 | 比较不同 dtype 的存储和精度，定位 device 不一致 | 混合设备；整数梯度；把 to 当作必然原地修改 | 说明 dtype/device 转换结果；GPU 不可用时明确跳过 | R3/R4 |
| [Type_Conversion](01_Tensor_Fundamentals/Type_Conversion/) | 理解 Tensor、NumPy、List 与 Python 标量的转换 | tensor/as_tensor/from_numpy；float/long/to；item/tolist/numpy | P0 | 转换后修改一端，预测共享与复制对另一端的影响 | 多元素 item；直接对需梯度或 CUDA 张量调用 numpy | 用值和内存共享实验解释转换条件；说明梯度和设备限制 | R1/R3 |
| [Indexing_and_Slicing](01_Tensor_Fundamentals/Indexing_and_Slicing/) | 按维度读取或选取张量，区分基本与高级索引 | 整数/负索引、切片、布尔索引、切片步长 | P0 | 从小型高维张量提取指定区域并预测形状 | 越界、维度被整数索引消除、布尔 mask 形状错误 | 手算索引值与输出维度；区分选择结果和原数据的关系 | R1/R3 |
| [Shape_Manipulation](01_Tensor_Fundamentals/Shape_Manipulation/) | 保持语义地改变维度排列与形状 | reshape/view/flatten/squeeze/unsqueeze/transpose/permute | P0 | 完成 1D/行/列向量互转和 batch/通道维重排 | 把 reshape 当转置；squeeze 意外删掉 batch=1 维 | 值与位置映射正确；解释 numel 不变及 view 的布局条件 | R1/R3 |
| [Concatenation_and_Splitting](01_Tensor_Fundamentals/Concatenation_and_Splitting/) | 区分沿已有轴拼接与新增轴堆叠 | cat/stack/split/chunk/unbind | P0 | 拼接、拆分并还原不同长度的张量组 | cat/stack 混用；非拼接维不匹配；假定 chunk 总返回指定块数 | 预测每个结果形状，验证拆分重组后数值一致 | R1/R3 |

## 02 · 张量计算

先理解逐元素/归约与广播，再做矩阵和批量计算；einsum、索引聚合与向量化是 P1 深化。欧氏距离、余弦相似度等只作为 PyTorch 操作练习，不扩成完整机器学习模型。

| 专题（按建议顺序） | 学习目标与核心知识 | 重点 API | 优先级 | 建议练习任务 | 常见错误 | 掌握与验收标准 | 资源 |
|---|---|---|---|---|---|---|---|
| [Elementwise_Operations](02_Tensor_Computation/Elementwise_Operations/) | 区分逐元素算术、矩阵乘法与类型提升 | add/sub/mul/div/pow/sqrt/abs；+/-/*// | P0 | 按公式组合运算，比较整数与浮点输入 | 用 * 代替矩阵乘；除零；隐式类型提升 | 手算值与 dtype 对照，说明不合法输入约定 | R1/R3 |
| [Reduction_Operations](02_Tensor_Computation/Reduction_Operations/) | 沿指定轴求统计量并保持所需维度 | sum/mean/max/min/std/var；dim/keepdim/correction | P0 | 对 [B,T,D] 计算多种按轴统计及保维结果 | 轴选错；max 返回值与索引混淆；小样本方差自由度问题 | 值与 shape 均匹配手算，说明空/单元素统计约定 | R1/R3 |
| [Broadcasting](02_Tensor_Computation/Broadcasting/) | 从尾维对齐推导广播与扩展的行为 | 广播规则；expand/repeat/unsqueeze | P0；复杂组合 P1 | 批量按行/列缩放，组合 [B,N,1] 与 [1,N,D] | 只看 numel 判断兼容；把 expand 当独立复制并原地写入 | 运行前判断是否合法；解释输出 shape、共享与分配区别 | R1/R3 |
| [Matrix_Multiplication](02_Tensor_Computation/Matrix_Multiplication/) | 理解向量、矩阵乘的不同签名与维度约束 | dot/mv/mm/matmul/@ | P0 | 矩阵×向量、向量点积、行列向量结果对照 | 1D 转置不变；内维不匹配；标量与 [1] 混淆 | 手算非方阵结果与维度，能选择合适 API | R1/R3 |
| [Batch_Matrix_Multiplication](02_Tensor_Computation/Batch_Matrix_Multiplication/) | 理解 batch 维与矩阵维、隐式广播范围 | bmm/matmul/@ | P0；复杂组合 P1 | 批量向量点积、批量矩阵计算及共享矩阵变换 | 假定 bmm 自动广播；错误转置 batch 轴 | 不同 batch 组合与循环小基准数值一致；标明 shape | R1/R3 |
| [Einsum](02_Tensor_Computation/Einsum/) | 用显式下标描述求和、保留与排列的维度 | einsum | P1 | 把已理解的点积、批量乘法与归约写为等价下标式 | 重复标签含义不明；输出标签遗漏或维度冲突 | 能逐项解释下标并与非 einsum 基准比值/梯度 | R3/R6 |
| [Masking](02_Tensor_Computation/Masking/) | 区分按条件替换、填充与筛选并约定 mask 语义 | where/masked_fill/masked_select；bool mask | P0 | 批量阈值替换、有效位置归约、全 mask 边界实验 | True/False 语义反转；筛选后丢失原 shape；全 mask 除零 | 验证被选/未选元素、广播与全空结果，说明梯度影响 | R3/R5 |
| [Gather_and_Scatter](02_Tensor_Computation/Gather_and_Scatter/) | 理解索引提取、写回与按索引聚合 | gather/scatter/scatter_add/index_select/nonzero | P1 | 按 batch 提取类别分数、索引累加并对照小循环 | 索引 dtype/范围错误；gather 输出形状误解；重复索引覆盖 | 数值对照正确，解释重复索引和 GPU 确定性限制 | R3/R5 |
| [Sorting_and_TopK](02_Tensor_Computation/Sorting_and_TopK/) | 理解排序值、索引、维度与检索结果 | sort/argsort/topk/argmax/argmin/unique/nonzero | P0；组合检索 P1 | 按每个样本提取 Top-K，用索引找回原始特征 | k 越界；排序轴错误；默认并列索引顺序固定 | 验证值、索引与原张量对应，明确并列项与边界策略 | R3/R5 |
| [Vectorization](02_Tensor_Computation/Vectorization/) | 用广播/批量运算替换循环并分析临时张量 | matmul/einsum/归约；norm；F.normalize | P1 | 实现欧氏距离矩阵、余弦相似度矩阵和批量特征检索 | 广播维度混淆；产生巨大中间张量；零范数 | 与小循环基准比数值与必要梯度，解释存储/计算代价 | R1/R3/R8 |
| [Numerical_Stability](02_Tensor_Computation/Numerical_Stability/) | 识别溢出、下溢、无效值与浮点误差 | exp/log/clamp/isfinite/isnan/isinf/allclose/testing.assert_close；logsumexp | P0；复杂分析 P1 | 比较不同精度的指数/对数表达式，定位 NaN/Inf 来源 | 把 clamp 当任意修复；精确相等比较浮点；容差过宽 | 解释极值与零输入行为，给出与参考比较的容差及理由 | R3/R5 |

## 03 · 自动求导

每个实验必须说明梯度为什么变化。先手画依赖并手算简单梯度，再观察 grad_fn、叶子/非叶子、累积、图释放和梯度控制，最后做高阶与自定义反向。

| 专题（按建议顺序） | 学习目标与核心知识 | 重点 API | 优先级 | 建议练习任务 | 常见错误 | 掌握与验收标准 | 资源 |
|---|---|---|---|---|---|---|---|
| [Computational_Graph](03_Autograd/Computational_Graph/) | 理解动态建图、前向依赖与反向链式传播 | grad_fn；backward；计算图观察 | P0 | 手画标量复合函数图，逐项预测梯度 | 把图视为固定结构；误认为每个中间值都保留 grad | 手算与自动求导一致，解释每条梯度路径 | R2/R3/R7 |
| [Requires_Grad](03_Autograd/Requires_Grad/) | 控制哪些浮点张量参与求导与参数冻结 | requires_grad/requires_grad_；parameters | P0 | 冻结部分参数，观察输入、冻结参数与其他参数梯度 | 冻结参数与切断输入梯度混淆；整数 requires_grad | 检查冻结参数不更新且需要的上游梯度仍可传播 | R3/R7 |
| [Backward](03_Autograd/Backward/) | 区分标量反向、向量积与函数式求导 | backward(gradient=...)；autograd.grad；zero_grad | P0 | 比较标量 loss 与向量输出提供种子后的梯度 | 非标量直接 backward；重复使用已释放图；误解返回值 | 手算 VJP，解释 .grad 累积与 autograd.grad 返回行为 | R3/R7 |
| [Gradient_Accumulation](03_Autograd/Gradient_Accumulation/) | 观察多次反向的累积与清零效果 | backward；zero_grad(set_to_none=...)；grad | P0 | 比较分步反向、清零和合并目标的梯度 | 把累积当覆盖；未清零；None 与零张量混淆 | 数值验证梯度可加性，解释何时重建或保留图 | R3/R5 |
| [Leaf_Tensor](03_Autograd/Leaf_Tensor/) | 区分叶子、非叶子与梯度保留 | is_leaf/grad_fn/retain_grad | P0 | 比较原始张量、运算结果及类型/设备转换后的属性 | 把无 .grad 当梯度没传播；混淆 retain_grad 与 retain_graph | 准确预测 .grad 所在位置并解释非叶子梯度观察方法 | R3/R6 |
| [Detach_and_No_Grad](03_Autograd/Detach_and_No_Grad/) | 区分停止梯度、局部禁用建图与推理模式 | detach/no_grad/inference_mode；clone | P0 | 在相同表达式中改变梯度边界并预测结果 | 把 eval 当 no_grad；忽略 detach 共享存储；推理模式限制 | 验证梯度路径，说明输出的图/存储与可复用约束 | R3/R5 |
| [Inplace_Operations](03_Autograd/Inplace_Operations/) | 理解原地更新、别名与反向所需保存值 | add_/copy_ 等原地 API；anomaly detection | P0；深入 P1 | 构造可控原地操作错误，定位哪个保存值被修改 | 叶子需梯度张量原地写；别名修改；用 .data 绕过检查 | 解释报错触发条件，区分合法更新与破坏计算图 | R3/R6 |
| [Higher_Order_Gradients](03_Autograd/Higher_Order_Gradients/) | 区分保留计算图和为梯度建立计算图 | autograd.grad/create_graph/retain_graph；Jacobian/Hessian 接口 | P1 | 手算二阶导和小维 Jacobian/Hessian，比较计算方法 | 把 retain_graph 当 create_graph；维度/可微性假设遗漏 | 解析值与自动求导一致，解释高阶图和计算成本 | R3/R6 |
| [Custom_Autograd](03_Autograd/Custom_Autograd/) | 按链式法则定义自定义前向与反向 | autograd.Function/apply；ctx.save_for_backward；gradcheck | P1 | 为简单可微函数自行写反向并做数值梯度验证 | 漏乘上游梯度；广播反向未归约；在不可微点 gradcheck | 小输入解析/数值/自动参考一致，检查 dtype、边界及上游形状 | R3/R6 |

## 04 · 模型构建与训练

用合成数据和简单模块理解注册、模式、梯度与更新；不重复 CNN、Transformer 或 LLM 手撕。Dataset/DataLoader 仅保留训练接口基础，优化器这里只学使用和状态，推导与手撕仍在原专题。

| 专题（按建议顺序） | 学习目标与核心知识 | 重点 API | 优先级 | 建议练习任务 | 常见错误 | 掌握与验收标准 | 资源 |
|---|---|---|---|---|---|---|---|
| [NN_Module](04_Model_and_Training/NN_Module/) | 理解模块实例、forward 调用与子模块注册 | nn.Module/super().__init__/forward/__call__ | P0 | 构建最小模块，检查嵌套注册与调用流程 | 把类当实例；未初始化父类；直接 forward 绕过 hooks | 说明输入输出、注册层和调用链，用小输入验证 | R1/R3/R4 |
| [Parameter_and_Buffer](04_Model_and_Training/Parameter_and_Buffer/) | 区分可训练状态、持久状态与普通属性 | nn.Parameter/register_buffer；parameters/named_parameters；buffers/named_buffers | P0 | 比较三类属性在设备迁移、优化器和 state_dict 中的表现 | 普通 Tensor 未注册；把 buffer 当可训练参数；冻结未生效 | 检查注册名、梯度、状态和更新，解释 persistent 的影响 | R3/R5 |
| [Module_Containers](04_Model_and_Training/Module_Containers/) | 理解容器对子模块/参数注册和执行的影响 | Sequential/ModuleList/ModuleDict/ParameterList | P0 | 用不同容器组织最小网络并核对参数清单 | 用普通 list 代替注册容器；误认为 ModuleList 自带 forward | 参数完整可见，能区分顺序执行与仅存储注册 | R1/R3 |
| [Dataset_and_DataLoader](04_Model_and_Training/Dataset_and_DataLoader/) | 理解样本、batch、采样与拼接的基础接口 | Dataset/TensorDataset/DataLoader/Sampler/collate_fn；batch_size/shuffle/drop_last/num_workers/pin_memory | P0；工作进程 P1 | 用合成数据检查不同采样、batch 和 collate 结果 | 末批数量误判；样本维与 batch 维混淆；Windows 多进程入口问题 | 样本数、顺序及 batch shape 可核对；先 num_workers=0 验证 | R1/R3/R4 |
| [Training_Loop](04_Model_and_Training/Training_Loop/) | 组织原生前向、损失、反向和更新的最小闭环 | model(...)；loss.backward；optimizer.step/zero_grad；梯度裁剪 | P0 | 用合成数据和简单模块检查每步状态变化 | 漏清零、漏 step、验证阶段建图、输出/label shape 不符 | 比较参数更新、冻结状态和小基准；不只看 loss 降低 | R1/R2/R3 |
| [Optimizer_Usage](04_Model_and_Training/Optimizer_Usage/) | 正确使用优化器，不在此重写优化算法 | optim；param_groups；zero_grad/step；state_dict | P0 | 设置参数组并观察不同学习率、冻结与恢复行为 | 遗漏参数；冻结后仍有历史梯度；学习率与组配置误解 | 核对每组参数与更新；优化器推导引用原学科专题 | R1/R3/R5 |
| [Train_and_Eval](04_Model_and_Training/Train_and_Eval/) | 区分模型模式和梯度记录开关 | train/eval；no_grad/inference_mode；Dropout/BatchNorm 行为 | P0 | 固定输入比较模式切换、随机性和 buffer 更新 | 以为 eval 自动冻结/禁用梯度；验证忘切模式 | 说明输出与状态变化原因，分别验证模式和梯度控制 | R1/R3 |
| [Hooks](04_Model_and_Training/Hooks/) | 观察前向/反向而不改变被观察的计算 | register_forward_hook/register_full_backward_hook；handle.remove | P1 | 记录中间 shape 和梯度，测试移除 hook 后行为 | 重复注册未清理；保存张量保留图；误改返回值 | 验证有/无观察 hook 输出一致，记录触发顺序和生命周期 | R3/R5 |
| [Checkpoint](04_Model_and_Training/Checkpoint/) | 保存和恢复模型、优化器与必要实验状态 | state_dict/load_state_dict；torch.save/load；map_location | P0 | 合成小实验中保存、重建、恢复并核对下一步 | 只保存模型未保存优化器；设备不一致；引用状态未独立保存 | 核对恢复前后值与训练状态；说明安全加载与版本条件 | R3/R5 |
| [Reproducibility](04_Model_and_Training/Reproducibility/) | 理解随机源、数据顺序和可复现性的范围 | manual_seed；Generator；worker_init_fn；确定性设置 | P0；深入 P1 | 固定环境与输入比较初始化、采样与小实验结果 | 只设置一个种子；跨版本/设备要求逐位一致 | 记录种子/环境/采样条件；解释统计可重复与位级一致区别 | R3/R5 |

## 05 · 进阶机制

先理解存储/布局，再观察 CUDA 执行、显存、AMP 与 Profiler；func/compile 先验证语义再讨论性能。这里只研究 API、执行行为与最小实验，硬件原理和工程策略用跨专题引用。

| 专题（按建议顺序） | 学习目标与核心知识 | 重点 API | 优先级 | 建议练习任务 | 常见错误 | 掌握与验收标准 | 资源 |
|---|---|---|---|---|---|---|---|
| [Tensor_Storage](05_Advanced_PyTorch/Tensor_Storage/) | 连接逻辑索引与底层存储、偏移和字节数 | shape/stride/storage_offset/element_size；untyped_storage | P1 | 手算切片和转置的地址偏移，检查共享存储 | 把 numel 字节当底层 storage 全部字节；忽略偏移 | 用小张量验证偏移映射，解释视图与底层容量关系 | R3/R6 |
| [Stride_and_Contiguous](05_Advanced_PyTorch/Stride_and_Contiguous/) | 理解连续布局与维度变换的执行条件 | stride/is_contiguous/contiguous/view/reshape | P1 | 比较 transpose/permute 后连续性与不同 view 请求 | 认为任意非连续张量都不能 view；误认为 contiguous 总复制 | 根据具体 stride 判断请求是否合法，验证值和是否分配 | R3/R6 |
| [View_and_Copy](05_Advanced_PyTorch/View_and_Copy/) | 区分别名、独立存储、梯度切断和数据复制 | view/reshape/clone/detach/copy_；Python copy 的适用边界 | P1 | 修改原张量/视图/克隆并观察值与梯度变化 | 把 clone 当 detach；把 reshape 当必然复制；原地改共享别名 | 分别验证存储共享与梯度路径，解释两者独立 | R3/R6 |
| [CUDA_Execution](05_Advanced_PyTorch/CUDA_Execution/) | 理解设备传输、异步、stream 和计时边界 | to(non_blocking=...)；cuda.Stream/Event/synchronize | P1 | 后续获授权后比较传输与计算、同步前后计时 | 把 CPU 提交时间当 GPU 完成时间；忽略 stream 依赖 | 记录传输/同步口径及设备能力；无 GPU 记未执行 | R5/R6 |
| [CUDA_Memory](05_Advanced_PyTorch/CUDA_Memory/) | 理解 allocated/reserved、缓存与张量生命周期 | cuda.memory_allocated/memory_reserved/max_memory_allocated；reset_peak_memory_stats/empty_cache | P1 | 观察创建、释放和缓存后的统计变化 | 认为 empty_cache 释放活跃张量；把 reserved 当实际活跃占用 | 解释统计变化与测量边界，不把实验扩成工程显存策略 | R5/R6 |
| [Mixed_Precision](05_Advanced_PyTorch/Mixed_Precision/) | 理解 autocast 的局部行为与缩放器使用 | torch.autocast/torch.amp.GradScaler；dtype/device_type | P1 | 在最小计算/训练步骤中观察 dtype、梯度与溢出 | 假定所有运算同精度；对所有设备/类型照搬 scaler 配置 | 与 FP32 基准比值/梯度并解释偏差；按实际版本/硬件选路径 | R3/R5 |
| [Profiler](05_Advanced_PyTorch/Profiler/) | 学会最小计时、算子与内存观察的 API | torch.profiler/profile/record_function；torch.utils.benchmark | P1；深入 P2 | 标注一次小计算的范围，比较 CPU 与 GPU 计时边界 | 未预热同步；把 profiling 开销当正常耗时；混淆峰值 | 记录输入/硬件/版本与重复统计，解释 timeline 和主要开销 | R5/R6 |
| [Torch_Func](05_Advanced_PyTorch/Torch_Func/) | 理解函数变换、向量化求导与纯函数约束 | torch.func.vmap/grad/jacrev/jacfwd/functional_call | P1 入门；P2 进阶 | 对小函数比较逐样本循环梯度、Jacobian 与变换结果 | 副作用/原地更新不兼容；忽略批次与参数维度 | 比值、形状与梯度，说明 transform 限制与额外成本 | R5/R6 |
| [Torch_Compile](05_Advanced_PyTorch/Torch_Compile/) | 区分 eager 与图捕获/编译的执行行为 | torch.compile；graph break/动态形状概念 | P1 入门；P2 深入 | 在支持的环境对简单函数核对 eager/compiled 并分开首轮与稳态 | 把首轮编译时间当稳态；默认所有平台/后端可用 | 先验证值/梯度再测性能，记录版本/后端/shape 和图断裂 | R5/R6 |

## 06 · 综合编程练习

题目必须自主设计；外部平台仅作形式和任务灵感参考。先定义输入输出、形状、数值约定和允许 API，再提供签名/TODO、独立测试及可选分层提示，默认不提供参考答案。

| 专题（按建议顺序） | 学习目标与核心知识 | 重点 API | 优先级 | 建议练习任务 | 常见错误 | 掌握与验收标准 | 资源 |
|---|---|---|---|---|---|---|---|
| [Beginner](06_Comprehensive_Exercises/Beginner/) | 组合创建、属性、切片、拼接与基础统计 | 阶段 01 与阶段 02 的 P0 基础 API | P0 | 自主设计创建→选取→矩阵运算→统计的小型题 | 只测 shape；示例太单一；把答案藏在 TODO | 给出明确值/形状与边界测试，独立完成后记录证据 | R1/R3/R8 |
| [Intermediate](06_Comprehensive_Exercises/Intermediate/) | 组合高维广播、批量乘法、索引归约与梯度 | einsum/gather/scatter/Mask；Autograd；稳定性工具 | P0/P1 | 批量相似度检索、Mask 统计、索引聚合与梯度实验 | 批次语义混乱；重复索引与全 mask 无约定；数值不稳 | 对照手算/小基准，验证数值、边界和必要梯度 | R3/R5/R8 |
| [Advanced](06_Comprehensive_Exercises/Advanced/) | 组合参数管理、训练、存储、梯度与性能观察 | Custom Autograd/gradcheck；Module/checkpoint；storage/AMP/profiler | P1；深入 P2 | 最小训练状态诊断、自定义梯度验证、存储/显存分析题 | 堆叠框架替代理解；未经授权跑 GPU；只报性能无正确性 | 独立说明各组件与验证证据，不重复完整模型/分布式工程项目 | R3/R5/R6/R8 |

## 专题间的依赖与边界

- Shape_Manipulation 给出维度语义；Stride_and_Contiguous 与 View_and_Copy 再分析何时共享/复制及 view 的具体条件。
- Broadcasting → Batch_Matrix_Multiplication/Einsum → Vectorization；数值稳定性贯穿，而不是只在最后修补 NaN。
- Computational_Graph/Backward → Leaf_Tensor/Detach/Inplace → Higher_Order_Gradients/Custom_Autograd → Torch_Func。
- NN_Module/Parameter_and_Buffer → 容器/数据接口 → Training_Loop/Optimizer_Usage/Train_and_Eval → Checkpoint/Reproducibility；Hooks 作为观察工具按需加入。
- GPU 执行与显存实验之前先理解布局、device 和训练状态；只有 correctness baseline 可靠时才分析 AMP、Profiler 和编译结果。

| 此处最小实验 | 其他模块的主要归属 |
|---|---|
| 模块注册与简单前反向 | 完整模型与算法手撕：[Deep_Learning](../../Deep_Learning/)、[Transformer](../../Transformer/)、[LLM](../../LLM/) |
| API 的 CUDA/Stream/显存行为 | 硬件、带宽与通信原理：[Computer_Science_Basics](../../Computer_Science_Basics/) |
| 梯度相加、AMP/Profiler 的 API | 训练策略、分布式、优化与框架：[LLM_Engineering](../../LLM_Engineering/) |
| 小型 API 组合题与原生训练观察 | 跨组件模型研发：[AI_Programming](../../AI_Programming/) |

## 后续任务与验收记录

每次只围绕指定专题生成必要的知识 Notebook、练习与测试；遵守 [Notebook 设计规范](README.md#独立编程练习-notebook)。不批量生成所有课程，不抢先给出答案，也不修改学习者已有实现。

小输入默认先用 CPU，明确随机种子、参考值、容差、shape、dtype 与 device；梯度对照说明上游种子、解析导数或差分条件。GPU 实验、训练、依赖安装和下载均须对应任务明确授权。性能测试记录硬件、软件版本、预热、同步及计时边界，不把 CPU 模拟当 GPU 实测。

验收通过后再更新 [LEARNING_PROGRESS.md](LEARNING_PROGRESS.md) 的对应列；未执行、不支持和失败均如实记录。资源只链接不转载，具体入口与分发边界见 [模块资源表](README.md#resources)。
