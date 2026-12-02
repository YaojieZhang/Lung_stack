# 泛免疫治疗应答分类 · 五项 NSCLC 实验训练计划

版本 v3，2026-11-26 验收。以五份 YAML、共享训练器和真实患者名册为执行依据。模型输入为表达，目标为患者在所接受含免疫治疗方案下的观察应答。治疗后的分类反映取材时的应答状态；SCLC 不参与这五项任务的开发、选参或外测。

## 一、五项任务与真实入组数

以下为根据工作簿与 H5AD obs 实际生成的开发名册，R/NR 顺序固定。人数按来源内患者去重；每人在每个任务只产生一个折外概率。相同患者、标本或队列可出现在不同的研究任务，不要把五行人数相加。候选配置为每个任务独立选择的 2 个头 × 2 个学习率。

|任务配置名|训练来源、取材与输入|患者 R/NR|标本数|LOCO 折数|
|---|---|---:|---:|---:|
|pre_tumor|HJJ 27/20、NG 3/4、GM 0/2、GSE205335 4/8。全组织候选，GSE205335 仅明确原发/转移实体灶|68 人，34/34|70|4|
|pre_pbmc|GSE306542 6/6（基线血液 CD45+）、Zenodo 4/4（PBMC）、GSE317309 0/18（疫苗+ICB、基线人源 PBMC）|38 人，10/28|38|3|
|post_tumor|HJJ 51/57、NG 6/13、GM 4/8、GSE291670 3/3；治疗后全组织|145 人，64/81|146|4|
|post_t|HJJ、NG、GM 的已注释 T；GSE243013 的 T 子集；GSE176021 的 CD3+ 和 GSE179994 的数字 CD3+|371 人，189/182|374|6|
|post_immune_t|同一组 HJJ/NG/GM 的 T、GSE176021 和 GSE179994 的 T；GSE243013 和 GSE229353 分别使用全部 CD45+ 免疫细胞|376 人，191/185|379|7|

- **治疗前肿瘤。** GSE205335 的 14 份标本来自 12 人；去掉正常淋巴结和恶性胸水。它在每个非本来源折参与训练，在留出自身的折接受预测，在最终 68 人重训中全部纳入。原先的独立 pre_tumor_path / pre_tumor_pan 合并为一项。HJJ/NG/GM 的标签有病理背景，GSE205335 的应答有影像背景。因此任务名称使用“治疗前肿瘤组织预测应答”；按终点来源单列性能。需要病理口径时，用完全相同的缓存、排除 GSE205335 再跑，得到 56 人（30 R/26 NR）的敏感性分析。
- **治疗前血液。** GSE317309 作为开发来源参与 LOCO 和最终重训。在留出它的折只能测无应答检出率、预测概率分布、Brier 与 NLL；不计入双类选参指标。其余两折的训练中包含该队列，模型可能同时学到来源和既往免疫耐药特征，比较移除它后的 20 人双来源结果能检验实际增益。GSE317309 的肿瘤测试与血液训练属于两个独立任务，两个视图有 11 名同患者，报告跨任务结果时说明重合。
- **治疗后全组织。** HJJ 108、NG 19、GM 12、GSE291670 6。去除纯化疗；NG 的多标本患者仍只贡献一位患者。部分“全组织”来源的工作表 sorting=NA；此处按候选取材路线纳入，并把“物理分选未记载”留在来源解释中。
- **治疗后纯 T。** GSE243013 的 206 人（115 R/91 NR）原始为 CD45+_digital；按 sub_cell_type 的 CD4T_、CD8T_、T_gdT_ 前缀取 T，排除 NK/ILC/B/髓系。HJJ 和 NG 取 lineage=T，GM 取 all_cluster_annotation=T cell，GSE176021 与 GSE179994 使用 CD3+ 或 CD3+_digital 视图。GSE229353 虽为 CD45+，本地文件缺少可信的逐细胞 T 注释，暂不进入纯 T。
- **治疗后混合。** GSE243013 用全体 CD45+_digital，GSE229353 用全体 CD45+（5 人，2 R/3 NR）。其余来源提供 T 细胞，与两份 CD45 数据一起训练同一个头。单个 cell set 始终在同患者、同标本内组成，来源混合发生在训练样本层面。纯 T 与混合模型应按共同的 6 个来源分别对比；另在混合任务中排除 GSE229353 重跑，控制“多一个训练来源”的影响。跨来源还存在手术与在疗取材的差异，应逐来源列出。
- **独立挑战与可评估范围。** pre_tumor 保留 GSE317309 的 15 名 NR 肿瘤患者与 GSE179994 的 6 名其余基线 R 患者作分域挑战；后两项 T/混合任务均另用 GSE185204 的 3 名 NR。以上人数不含在开发表。GSE317309 血液已进入开发，不能再拿同一血液队列作为独立外测。SCLC、复发 SCLC、post PBMC 均不在当前训练或测试名单内。

## 二、响应标签、标本选择与防泄漏

唯一监督标签取自 H5AD 的 adata.obs 标准 Response 字段。本批物理列名均为小写 response。R=1，NR=0；没有有效标签的标本从训练和计分中排除。不使用 Excel、RECIST、RVT、病理类别或同患者其他标本推导训练标签。Excel 的 NSCLC 子集用于限定样本、治疗和时间窗，病理/影像等用于解释标签。只纳入配置中指定的来源、含免疫治疗的疗程、符合时间和部位的标本。正常淋巴结、正常肺、癌旁、胸水和纯 CT 都不进入实体肿瘤主任务。

### 最新标本选择，适用于纯 T 与混合任务

|患者|进入训练的唯一标本集合|排除与患者级规则|
|---|---|---|
|GSE179994_P1|GSE179994_P1.post.1、GSE179994_P1.post.2，均为转移淋巴结，obs.response 均为 R|排除 GSE179994_P1.post.3（肺肿瘤，NR）。每轮两份标本合计 32 组，通常各 16 组；评估先在标本内平均概率，再对两标本等权平均，计 1 名 R。|
|GSE179994_P13|GSE179994_P13.post.2，转移淋巴结，obs.response=NR|排除 GSE179994_P13.post.1（肝转移，R）。计 1 名 NR。|
|SCLC_ldk_TY|无|本次 5 个任务均仅用 NSCLC，整套 SCLC 不纳入。|

这两人的基线标本也不进入本轮 pre_tumor 的挑战名单。GSE179994 的治疗后开发名册最终为 **11 人（7 R/4 NR）**。必须按标本 ID 验证，而不只比较类别总数；交换这两位患者的标签可以在总 R/NR 数不变时改变真值和输入组织。建册程序实际检查选中的标本、部位及原始响应；取舍不对其他患者推广。

**审计范围。** 之前逐细胞审查的 14 个完整源文件含 830 个患者–标本组合、603 个来源内患者标识、125 个多标本患者；86 份仅有 NA，没有标本内部出现 R/NR 混合。跨标本冲突为上表 3 人。下表是原始审计背景，包含仅供历史核查的 SCLC，非本次开发人数。

|来源|源文件患者标识数|标本数|多标本患者数|跨标本 R/NR 冲突人数|
|---|---:|---:|---:|---:|
|GSE176021|16|31|12|0|
|GSE179994|36|47|8|2|
|GSE185204|3|32|3|0|
|GSE205335|26|33|7|0|
|GSE207422|15|15|0|0|
|GSE229353|6|6|0|0|
|GSE243013|216|216|0|0|
|GSE291670|6|6|0|0|
|GSE306542|12|12|0|0|
|GSE317309|23|113|22|0|
|zenodo_17342100|17|34|17|0|
|In House-NSCLC-136|137|179|42|0|
|In House-NSCLC-19|19|27|7|0|
|In House-SCLC-71|71|79|7|1|


**独立性。** 留出单位是母研究/来源家系；默认按上述数据来源分别划分。GM 即 GSE207422。对院内数据和公开发表子集，需结合病例别名、取材时间和来源证据确认独立性，不能只靠带前缀的 ID。确认重叠时在 common.yaml 的 families 合并家系，通过 patient_crosswalk 将“来源/原始 patient_ids”映射到同一 UID，并去除重复发布的同一标本后重新建册。已知跨家系 UID 或跨角色 UID 会报错；本轮人数不代表已完成不同来源的生物学身份匹配。

## 三、数据、共享模型与精确缓存

输入索引使用 /fs/home/zhangyaojie/summary_1124/summary_NSCLC_1124.xlsx。sheet1 给样本级适用范围，sheet2.source_h5ad 给表达和 obs 的来源。每个任务的 registry.json 与 indices 保存实际进入模型的细胞行、来源、患者、标本、标签和视图。GSE205335 使用 gene_symbol，GSE317309 额外检查人源细胞和基因；所有来源均按预训练目标基因顺序对齐，重复符号对应 counts 相加、缺失补零。

|HJJ 输入核查|当前读取方式|
|---|---|
|HJJ 当前 verified 的 **raw/X** 已恢复为 counts。AnnData 入口为 adata.raw.X，基因顺序用 adata.raw.var_names（raw/var 的索引字段 gene_name）。主 X 仍是含负值的 1,848 特征矩阵。|直接读取 HJJ_NSCLC_verified_1118.h5ad 的 raw/X。其 CSR 为 2,666,074 × 58,336，完整遍历 3,255,378,498 个存储值均有限、非负且为整数值，float32 存储，值域 1–22,350；隐式项为零。行指针单调、终点与两数组长度一致、无空行。目标基因匹配 14,677/15,012，其余 335 个按原协议补零。现有 TestSamplerDataset 指定 gene_name_col=gene_name，实测读出 [256,15012]，全部是非负整数值且 log1p 有限。|

HJJ 旧数据替换记录在 uns.raw_counts_restoration，旧 embedding 不参与此轮。其余来源使用核查过的 X；读取选中行时再次拒绝负值、非整数或非有限表达。GSE179994 为 CSC，首次读取会生成可复用的 CSR 行存储。输入表达不在此处二次取对数。现有 StackCellSetClassifier 在编码路径中执行一次 log1p，依次做 token 化和跨细胞注意力，再取组内均值。训练时仅更新分类头。五项任务分别选参、保存独立权重；共享同一预训练基座 bc_large.ckpt。

每患者每个 epoch 32 组、每组 256 个细胞，共 20 个 epoch。多标本轮转分配配额，不增加患者权重。标本不足 256 时仅在本标本内有放回补足。首次运行预生成每个 epoch 的索引，对**每个完整的细胞组合**只计算一次 1,600 维池化表示，存成 float32。第 7 轮读取第 7 轮的 32 个向量；四个候选共用这批向量，Dropout 和权重更新发生在各自的头内。每人 640 个训练向量约 3.91 MiB，另加固定 eval 组和索引。首次编码依然是主要成本。冻结 encoder 有跨细胞注意力，不能把每个细胞的最终向量永久存一份后任意重组。

训练、测试分别使用独立抽样计划。测试覆盖标本内细胞，尾组补齐；每组先 softmax 得 R 概率，再按“标本内均值 → 患者内标本等权均值”汇总，p_R>0.5 判 R。只要文件内容、基因列表、表达槽、细胞索引、编码器与精确抽样计划一致，四候选、不同折及不同任务可读取同一分片；T 视图与全 CD45 视图产生不同索引，自动分开。共享缓存并发写有锁和原子提交，节点需能访问支持文件锁的共同文件系统。

## 四、一层 LOCO 与评估

所有任务独立执行同一规则。依次留出某一来源的全部患者，其他开发来源训练。每个候选每折从头初始化，4 个候选（LayerNorm+Linear 或 Dropout(0.2)+Linear × 学习率 5e-5 或 1e-4）使用相同计划、固定 20 轮、AdamW、weight_decay=1e-4、batch=8、model seed=0。训练患者的逆类别频率决定 loss 权重。留出来源不参加权重、阈值或轮数的确定。挑战来源不参加配置选择。

|PBMC 留出的来源|实际训练患者|外层测试患者|可回答的问题|
|---|---|---|---|
|GSE306542|Zenodo + GSE317309，4 R/22 NR|6 R/6 NR|大量疫苗耐药 NR 参与训练后，能否迁移到 GSE306542？|
|Zenodo|GSE306542 + GSE317309，6 R/24 NR|4 R/4 NR|能否迁移到另一双类血液来源？|
|GSE317309|GSE306542 + Zenodo，10 R/10 NR|0 R/18 NR|仅检验这 18 位患者的 NR 识别与概率误差。|

治疗前组织留出 GSE205335 时，训练 56 人（30 R/26 NR），测试 12 人（4 R/8 NR）；留出 HJJ 时，训练 21 人（7 R/14 NR），测试 47 人（27 R/20 NR）。GM 单类，按真实 NR 分母计分。report 中以预指定 LayerNorm+Linear / 5e-5 的 LOCO 作为固定模型结果。在能评估双类性能的留出来源上，对平衡准确率作来源等权平均用于全任务四选一，并列看患者 NLL、较小学习率和头顺序。至少两个双类来源方作性能选优，否则沿用预注册主配置。胜者的 LOCO 分数属于开发选参成绩。全体开发患者重新训练一次，锁定后才运行挑战集。

每个来源报告 R/NR 人数、混淆矩阵、两类召回率、BA、AUROC、双方向 AP、Brier 和 NLL，另给只用训练集 R 比例的参照。单类折将 AUROC、双类 BA、AP 记为 null，保留可计算的实际类别召回率和概率误差。建议发表时分别展示终点来源、全 CD45 与 T-only 输入、在疗与术后取材及小队列人数。5 个任务默认有 4+3+4+6+7=24 个开发折，即 **96 次候选头训练 + 5 次全开发集重训**；缓存 encoder 无需随头重训。

## 五、现有代码、运行方法及产物

|位置|职责|
|---|---|
|configs/classifier/pan_ici/|common.yaml 保存公共环境、基座、超参数和家系映射，另外五份具名配置分别指定来源、时间窗、取材及视图。|
|src/stack/classifier/pan_registry.py|按工作簿和原始 obs 生成名册，核实响应、标本白名单，提取精确的视图内细胞索引。|
|src/stack/classifier/model.py 与 pan_cache.py|已有模型构建两种 head，缓存器加载冻结 STACK、按患者分配组、对齐基因和缓存完整组表示。|
|src/stack/classifier/pan_train.py|独立运行任一任务，按家系 LOCO、选参、独立重训和挑战评估。|
|scripts/run_pan_ici_five.sh|一项任务一个进程、每个进程绑定一张 GPU，输出和日志按任务分开。|
|tests/test_classifier_pan_loco.py|患者选择、排除 SCLC、CSR/CSC 行读取、共享索引、防折间交叉、缓存与在线一致、单类折及端到端训练回归。|

从仓库根目录执行：

```bash
# CPU 准备五项真实名册（不训练）
bash scripts/run_pan_ici_five.sh prepare

# 在 GPU 计算节点上，用五张分配给当前作业且可见的卡，分别运行五项任务
PAN_GPU_IDS=0,1,2,3,4 bash scripts/run_pan_ici_five.sh run
```

卡号可换为已分配设备的实际 CUDA 标识。启动器检查五个不同 ID，各子进程通过 CUDA_VISIBLE_DEVICES 只看到一张卡；五项按 pre_tumor、pre_pbmc、post_tumor、post_t、post_immune_t 的顺序映射。可用 PAN_REGISTRY_PYTHON 和 PAN_TRAIN_PYTHON 指定解释器，默认 scanpy 环境读 Excel、Stella 环境训练。无需 NCCL 或五卡同步梯度。它缩短五个独立任务的总等待时间；整体用时受最大任务的首次编码和共享存储吞吐限制。默认 encoder batch=1，以适应显存；若加大 encode_batch，先在单卡实际测量显存。单任务与敏感性分析示例：

```bash
export PYTHONPATH="$PWD/src"
py=/data/home/zhangyaojie/miniconda3/envs/Stella/bin/python
CUDA_VISIBLE_DEVICES=0 "$py" -m stack.classifier.pan_train train --config configs/classifier/pan_ici/pre_tumor.yaml --exclude-source GSE205335
CUDA_VISIBLE_DEVICES=1 "$py" -m stack.classifier.pan_train train --config configs/classifier/pan_ici/pre_pbmc.yaml --exclude-source GSE317309
CUDA_VISIBLE_DEVICES=2 "$py" -m stack.classifier.pan_train train --config configs/classifier/pan_ici/post_immune_t.yaml --exclude-source GSE229353
```

受控数据写入 cache/pan_ici_v3/（名册、精确行索引、计划与 embedding）和 outputs/classifier/pan_ici_v3/（任务/运行指纹子目录及 logs）。保存每折权重、splits.json、oof_predictions.csv、cohort_metrics.json、prior_baseline.json、selection_table.json、final_head.pt、locked.json、challenges.json 与 completed.json。正式分析使用对应 run_config 和输入指纹；缓存与输出目录不加入 Git。整次已完成的相同运行会跳过，部分运行可复用已写完的编码分片并重算分类头。此版未改变历史 repeated nested CV 入口。

**实施验收。** 五份真实 registry 已生成并按标本 ID、R/NR、角色和患者计数复核。新旧分类器测试共 39 项通过，含 CSR/CSC 缓存、在线/缓存数值对照、完整小规模 LOCO/重训/外测，以及既有多进程采样回归。在 CPU 上用 GSE306542 的真实 256 个细胞与原 bc_large.ckpt 完成一次前向，输入 256 × 15,012、池化 1 × 1,600、输出 1 × 2。以上为功能验证；五个正式模型的性能须在正式训练完成后填入。

## 六、来源定位

临床索引为 /fs/home/zhangyaojie/summary_1124/summary_NSCLC_1124.xlsx，实际各数据文件路径在对应 registry 里。先前全病种审计只用于识别 SCLC 历史冲突。GSE306542 是本实验 12 人治疗前人血液队列；GSE206542 是另一研究。GSE243013 按免疫治疗有标签的 206 人筛选（排除 9 纯 CT、1 治疗未知）；GSE229353 的 6 人中有 1 人纯 CT。旧 IAT 训练集、拼接数据和原始队列不重复加入。GSE317309 的疫苗联合治疗和既往耐药背景、GSE179994 的不同活检部位均影响解释。[GSE317309](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE317309) · [GSE179994](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE179994) · [GSE243013](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243013) · [GSE205335 原研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC11548875/)
