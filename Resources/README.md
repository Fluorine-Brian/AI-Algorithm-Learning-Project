# 学习资源、来源与公开状态

> 入口核验日期：2026-11-26。记录官方入口及本地资源的分发边界，不把下载资料、参考代码或课程内容认定为本项目原创。

## 主学习资源

每个模块优先选择一套主资源，其余按问题补充。此处只提供入口，不镜像课程、教材、代码或素材。

| 类别 | 官方入口 | 用途 | 来源与许可说明 |
|---|---|---|---|
| Python 语言 | [Python Tutorial](https://docs.python.org/3/tutorial/) | 语言语法与对象机制 | 官方文档；仅链接，复制内容前核对对应条款 |
| NumPy / PyTorch | [NumPy User Guide](https://numpy.org/doc/stable/user/)；[PyTorch Tutorials](https://docs.pytorch.org/tutorials/) | 数组、张量、自动求导及验证参考 | 官方文档；源码许可不自动等同于所有文档、图片与依赖许可 |
| 综合数学 | [MML](https://mml-book.github.io/) | 线代、微分、概率和优化的主参考 | 作者页标明版权及出版社；可访问 PDF 不代表本仓库取得转载授权 |
| 线代与微积分 | [MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)；[MIT 多元微积分](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) | 几何、矩阵和多元微分 | MIT OCW；遵循其使用条款及具体材料的例外标记 |
| 概率统计 | [MIT 18.05](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) | 概率、推断与统计练习 | MIT OCW；仅链接 |
| 数值分析 | [MIT 18.330](https://ocw.mit.edu/courses/18-330-introduction-to-numerical-analysis-spring-2012/) | 误差、求根、收敛和积分 | MIT OCW；仅链接 |
| 优化 / 信息论 | [EE364A](https://web.stanford.edu/class/ee364a/)；[MIT 6.441](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/) | 凸优化与信息论 | 官方课程；下载材料逐项核对许可 |
| 机器学习 | [CS229](https://cs229.stanford.edu/) | 模型、统计目标与泛化 | 官方课程；仅链接 |
| 深度学习 | [D2L](https://d2l.ai/)；[Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) | 理论、训练与核心独立实现 | Zero to Hero 上游 LICENSE 已确认 MIT；D2L API 未给单一 SPDX 标识，需进一步阅读其 LICENSE |
| 视觉 / NLP / LLM | [CS231n](https://cs231n.stanford.edu/)；[CS224N](https://web.stanford.edu/class/cs224n/)；[CS336](https://cs336.stanford.edu/) | 视觉、序列模型及语言模型训练 | 官方课程；按模块选主资源，不同时全刷 |
| 语言模型与 RL 实践 | [HF LLM Course](https://huggingface.co/learn/llm-course/)；[HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/) | 模型训练与 RL 入门 | Hugging Face 官方课程；仅链接 |
| 并行与训练效率 | [DDP 教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)；[性能指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)；[multiprocessing](https://docs.python.org/3/library/multiprocessing.html) | 并行、通信、训练效率 | 官方文档；不发展为完整 Infra 专项 |
| Vibe Coding 工具参考 | [React Learn](https://react.dev/learn)；[Vite Guide](https://vite.dev/guide/) | 已有应用技术栈的辅助文档 | 官方文档；不代表现有项目素材已获得授权 |

已确认的具体许可入口：[Zero to Hero LICENSE](https://github.com/karpathy/nn-zero-to-hero/blob/master/LICENSE)（MIT）。其他官方入口的开放访问不构成对任意下载副本的再分发授权；[MIT OCW 条款](https://ocw.mit.edu/pages/privacy-and-terms-of-use/)和[D2L LICENSE](https://github.com/d2l-ai/d2l-en/blob/master/LICENSE)应结合具体材料核对。没有将这些许可套用到本地未知来源文件。

## 代表原始论文

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)：Transformer 原始架构。
- [LoRA](https://arxiv.org/abs/2106.09685)：低秩适配。
- [CLIP](https://arxiv.org/abs/2103.00020)：图文表征与对比目标。
- [PPO](https://arxiv.org/abs/1707.06347)：策略优化。
- [DPO](https://arxiv.org/abs/2305.18290)、[DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)：LLM 后训练。
  
这些链接用于阅读和出处标注；不据 arXiv 可访问性推定 PDF 可随仓库再分发。其他具体论文链接核验后再补，不编造未核实地址。

## 本地资源公开资格登记

| 本地类别 / 位置 | 已知来源或原始入口 | 公开状态与处理 |
|---|---|---|
| `Mathematics/Resources/` 综合数学 PDF | 下载来源与具体版本未留完整记录；MML 官方入口见上表 | 许可证/版本待核验，PDF 默认排除，不认定与某个上游副本一致 |
| `Paper/JEPA/` 的 7 份 PDF | 具体原始地址与各论文版本待逐篇核验 | 本地保留；不重新分发，未来先记录论文官方入口与逐项许可 |
| PPO PDF | [PPO 原论文](https://arxiv.org/abs/1707.06347) | 本地副本的再分发许可未确认，排除 PDF |
| RL 教材、课件、配套代码包 | [MathFoundationRL 原仓库](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)；本地 remote 可对应 | 本地根目录未见 LICENSE；上游许可证接口返回 404，未确认统一分发许可，整包排除，代码不单独取出重授权 |
| BPE 项目与中英文语料 | [owenliang/bpe-tokenizer](https://github.com/owenliang/bpe-tokenizer)；本地 remote 可对应 | 未见本地 LICENSE，上游许可证接口返回 404；语料来源/权属待核验，项目与语料整包排除 |
| 外部 LLM 面试库 | [wdndev/llm_interview_note](https://github.com/wdndev/llm_interview_note)；本地 remote 与 README 可对应 | 未见本地 LICENSE，上游许可证接口返回 404；汇编中包含多源内容，整库排除，不拆分改写 |
| CNN 数据目录 | Notebook 使用 torchvision 数据接口，原始数据许可尚未独立确认 | 本地原样保留；不分发数据，不重新下载 |
| ViT / Transformer 结构图 | 原始作者、下载地址和许可记录缺失 | 图片排除；ViT Notebook 改为引用本索引，避免公开引用被排除图片 |
| 已有 Vibe Coding 两项目 | 代码来源、改写范围、媒体来源和依赖许可仍需逐项补录；工具文档见上表 | 模块保留，现有两项目暂整体排除，包含上传资料、视频/图标与图片；不改内部结构 |
| CNN 历史 Notebook | 保存输出含本地身份路径 | 保留完整 Notebook 与输出，暂排除该文件；不是算法正确性结论 |

“未见 LICENSE / 接口 404”仅说明当前没有确认可用授权，不能据此判定作者的所有权，也不能反向推断允许转载。已确认许可的第三方内容将来如获准纳入，必须同时保留其 LICENSE、NOTICE、署名及所需变更说明。

## 资源入库规则

1. 记录资源名称、作者/机构、官方原始地址、版本/获取日期、用途和明确的许可证文件；不记录不必要的个人信息。
2. 未确认再分发权时只保留官方链接；已有下载材料保留本地并使用排除规则，不复制到多个专题。
3. 公开前检查代码、数据、图片、课件、语料及其他依赖是否分别受不同条款约束，不能只看项目名称或仓库主页。
4. 嵌套仓库已跟踪内容须另行处理；根 `.gitignore` 不会取消其原跟踪。此处排除规则仅为未来统一仓库的候选范围，未更改现有 Git 历史。

<a id="license-status"></a>
## 本项目许可证：待确认

原创代码可以考虑 [MIT](https://opensource.org/license/mit)，原创笔记可以考虑 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。二者只是候选，尚未由权利人决定，未新增 LICENSE 文件，也未授予仓库内容一个默认许可。

需要先确认现有学习代码、改写内容与笔记的来源；第三方资源不受未来原创内容许可的自动覆盖。MIT 与 CC BY 的适用对象、署名与其他义务应分别按所选条款落实，不能用一个根许可证替代逐项权属记录。
