# VLDB v7 补实验：运行与复算

日期：2026-12-18。正式数据与脚本保存在 AutoDL 的 `/root/autodl-tmp/scsa_work/v7_1218`。本地记录包不含第三方模型、原始数据、账号或密码。下列脚本只处理本人项目中的可信 pickle、checkpoint；不要加载来源不明的反序列化文件。

## 运行环境

服务器使用 Intel Xeon Platinum 8470Q，容器配额 22 个 CPU 核、110 GiB 内存，一张 RTX PRO 6000 Blackwell。Python 3.12，NumPy 2.3.2，PyTorch 2.8.0+cu128。解码只用 CPU，CWQ 生成用 GPU 和 `venv_gte` 的 Transformers 4.46.3。下文以重新运行在新目录为例，不向已有预测目录写入。请先确认目标目录不存在。不要把运行文件夹与旧版输出混用。

```bash
cd /root/autodl-tmp/scsa
export PATH=/root/miniconda3/bin:$PATH SCSA_CODE=$PWD SCSA_WORK=/root/autodl-tmp/scsa_work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
source server/env.sh
export job=$SCSA_WORK/v7_repeat
mkdir $job || exit 1
cp $SCSA_WORK/v7_1218/{audit_cache,scale,cwq_prepare,cwq_read,report}.py $job/
cp $SCSA_WORK/v7_1218/fixed_cfg_s42.json $job/
python -u $job/audit_cache.py
python -u $job/scale.py smoke 3
python -u $job/scale.py full 10
python -u $job/report.py scale
python -u $job/audit_cache.py
```

`scale_records.tar.gz` 含本次 9 个试跑、600 个正式逐题文件和两份日志。若只需重新算表，将该包中 `full/` 解压至与 `ids.json`、`report.py` 同一目录，运行 `python report.py scale`，只需要 NumPy。原始选择 ID 是各题图的边下标，不能跨问题合并。`scale_summary.csv` 的所有时间单位为毫秒，`scale_per_query.csv` 中只在 K=50 有计时。Top-K 不构建候选、也不计算权重，这两项是“不适用”，不是缺实验。每题每方法测一次，重复运行时计时随负载变化。`scale_pairs.csv` 为 Learned 减基线，按同一道题求差后做 2,000 次有放回重采样，种子 42。95% 区间不包含重新训练产生的变异。

## 图规模实验

`test_sub400.pkl`、`s1_1e5.pkl` 和 `s1_1e6.pkl` 的题数为 400、400、200，取三档共同的 200 题。各题验证原边前缀、参考掩码、端点/关系范围和两套评分长度、有限性；正式逐题记录还检查三元组重复、预算和所选下标。使用按图重新计算后迁移的评分，未把原图评分照搬到扩展图。复算不含从图数据库取数、BFS、编码、两套评分器和读者。每个 worker 预热后处理不同问题，限制每个进程的线程数为 1。并发测试的延迟不是孤立单请求延迟，亦不是吞吐量。原图均值不是 400 题旧值，不能将两者当成同一样本。

主模型 `lhdL_s42.pt`，包含阈值 0.01。原有 `lhdU_s42.pt` 和 `h1_timing_s42.json` 不参与本文的计时。Fixed 使用本机已有验证参数，构建时不执行 Learned 的第二套搜索。统一从 `lhd_build.work`、`lhd_train.fixed_order`、`lhd_train.order_from`、`assemble.fill` 得到最终输出。Fixed 的加权与收益排序在同一个函数内，计入 Weight；Learned 的 Weight 包含张量化和前向，收益排序计入 Select；总时延可直接对比。不同预算先算 50，再算 25 和 100，后两档不混入 50 的耗时。无假设时退回 Top-K。

原图与历史结果有 10 个方法/预算组合的序列不同，9 个只是顺序不同，另一个是题号 31326 的 Learned@100 替换了一条边，全部命中数相同。旧百万边四分片与此次 Learned 的逐题差异仅在题号 25136，三个预算均从 0.5 变为 0.75，因此均值变化 0.00125。旧脚本的字典累加、排序和本次正式张量函数不同，不能从汇总数据断定具体原因。保留旧结果对照，不混用两套计时。

## CWQ

```bash
python -u $job/cwq_prepare.py
ln -s $SCSA_WORK/v7_1218/Qwen2.5-7B-Instruct $job/Qwen2.5-7B-Instruct
/root/autodl-tmp/venv_gte/bin/python -u $job/cwq_read.py
python -u $job/report.py cwq
```

使用 `cwqF` 的 18 分片完整训练模型和对应的评分，不是重新训练。验证集 930 道有参考证据的题用于 48 组 Fixed 参数选择；K=50 时为 `u3|20|3.0`。对有路径的 2,831 题核验 Learned、Top-K 的输出和既有完整训练预测逐条一致，另构建 700 题的输出。全测试集 3,531 道题中，候选图含答案实体 2,848 题、缺失 683 题。这一分组和有无参考路径不是同一件事。

Qwen2.5-7B-Instruct 公开权重和分词器依据 `model_manifest.json` 逐文件校验 SHA-256。若在新环境无模型，在空目录执行 `fetch.py` 并比对清单，或复制已验证模型。不要对未完成的稀疏文件直接使用顺序追加。问答使用原 `reader.py` 中的指令和两个示例，三元组按选择顺序列出，不调用外部推理 API。BF16、贪心解码、最多生成 300 token，按填充长度分批，批大小至多 64。相同序列化提示用 SHA-256 去重，10,593 个题目/方法组合对应 10,508 个唯一提示。每条答案保留提示哈希，便于断点续跑。未混入旧 DeepSeek 输出或六分片预测。

`report.py cwq` 依赖原 `std_metrics.py` 和 `cwq_test.pkl`，按题计算短语包含式 Hit 和归一化答案列表 F1，空回答或空花括号按零分处理。不能把 Hit 当作严格实体 ID 精确匹配。`cwq_metrics.csv` 的 path 指有参考路径的 2,831 题，此行的 Hit 对应文中 SAH；all 指 3,531 题。`cwq_pairs.csv` 给出 Learned 相对 Top-K 和 Fixed 的差异与区间。`legacy_audit.py` 在 Windows 本机以 `D:\scsa_work` 为默认数据根目录，复核旧 GTSQA、WebQSP 读者和三套候选覆盖率。覆盖率按题计算剪枝前候选的边并集覆盖了多少参考边；不包含 fill。
