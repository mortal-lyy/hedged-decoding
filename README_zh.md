# Hedged Decoding：面向知识图谱问答的预算约束证据选择

本仓库是论文 *Hedged Decoding: Budgeted Evidence Selection for Knowledge Graph Question Answering* 的代码。给定问题、与问题链接的实体（种子）和候选图，对冲解码至多选出 `K` 个三元组，交给冻结的语言模型阅读器作答。

## 主要贡献

对冲解码把三元组预算下的证据选择建模为对结构与答案假设的加权覆盖。一个假设由各种子的深度上界、一个候选答案以及连接该答案与种子的路径组成，选择器最大化每个假设的证据被保留比例的加权和。该目标对三元组可加，按每个三元组累积的贡献排序即得到精确解，剪除假设造成的损失不超过被丢弃的权重。解码器把三元组打分与候选答案排序分开，并支持两种加权方式：Fixed 由路径代价和深度先验得到假设权重，除三元组打分器外不需要其他模型；Learned 增加一个路径排序器和一个基于集合的加权网络。两个变体的分配步骤都是对“假设—三元组”对做一次分组聚合，再做一次 top-`K` 查询。在 GTSQA 上预算为 50 个三元组时，平均证据召回率由独立 Top-K 排序的 0.667 提升到 Fixed 的 0.862 和 Learned 的 0.892，Qwen2.5-7B-Instruct 阅读器的答案命中率由 0.549 提升到 0.716 和 0.771。在同一预算下，Learned 超过了 G-Retriever、GNN-RAG 和 SubgraphRAG；在 ComplexWebQuestions 上它恢复了 0.750 的参考三元组，RAPL 和 GCR 分别为 0.308 和 0.358。在不同预算、问题结构、加权变体和图规模上的受控比较表明，保留多个候选答案的贡献大于改变深度上界，保留哪些假设比如何为它们加权更重要。在检索服务于请求到达时从 WikiKG2 即时构建的百万边邻域上，Fixed 用 50 个三元组恢复了 0.735 的参考证据，Learned 为 0.713，Top-K 为 0.638，据此可以按阅读器预算和邻域规模选择要部署的变体。

## 目录结构

| 路径 | 内容 |
|---|---|
| `scsa/` | 核心实现，以及 GTSQA、ComplexWebQuestions（CWQ）、WebQuestionsSP（WebQSP）上的实验脚本 |
| `scsa/server/` | Linux 环境搭建、官方基线适配（GNN-RAG、G-Retriever、SubgraphRAG）、WikiKG2 预处理与邻域扩展 |
| `v7_runs/` | 10^5 与 10^6 条边邻域上的规模实验，以及用 Qwen2.5-7B-Instruct 的 CWQ 阅读器实验；命令见 `REPRODUCE_zh.md` |
| `v9_experiments/` | 优化后的解码器（`fast_decode.py`、`csr_search.py`）、等价性核验、在线检索服务及其回放 |

三个文件夹须保持同级：未设置 `SCSA_CODE` 时，`v9_experiments` 从 `../scsa` 导入模块。

论文名称与代码名称的对应：Top-K 对应 `topk`；Fixed 对应 `lhd_train.py` 中的 `fixed_order` 和配置文件 `fixed_cfg*_s<seed>.json`；Learned 对应带 `lhdL` 标记的检查点与选择结果。

## 环境与数据

`scsa/server/setup_env.sh` 创建 conda 环境（`scsa` 环境为 Python 3.11、PyTorch 2.5.1）。Windows 脚本使用 `D:\scsa_work` 和 `C:\Users\user\scsa`；在 Linux 上设置 `SCSA_WORK`、`SCSA_CODE` 并 `source scsa/server/env.sh`，`scsa_paths.py` 会把脚本中的 Windows 路径映射到这两个根目录。

数据集、嵌入模型、阅读器权重和训练好的检查点不在仓库内。流水线从 `$SCSA_WORK/data` 读取 GTSQA、CWQ、WebQSP 和 ogbl-wikikg2；`v7_runs/fetch.py` 下载 Qwen2.5-7B-Instruct 并按 `model_manifest.json` 逐文件校验。

## 密钥

仓库不保存任何密钥或口令。调用 DeepSeek API 的脚本从环境变量 `DEEPSEEK_API_KEY` 读取密钥，缺失时直接报错退出；启动本地 llama.cpp 服务的 Windows 脚本读取 `LLAMA_CPP_DIR` 和 `QWEN_GGUF`。全部变量见 `.env.example`。

运行命令见 `README.md` 的 Running 一节。
