# NSCLC 免疫治疗应答分类训练方案 · 2026-11-26

本版在去重后的同一批患者上比较两个编码器。A 用原始冻结 STACK。B 从同一基座出发，用肺原发肿瘤和转移样本做无标签域适配，随后冻结适配后的 STACK。两者使用相同的五项任务、患者划分、细胞组和四种分类头配置。**主要比较是同一患者、同一预定头配置下，B 相对 A 的折外性能变化。**

本文是实现与开跑规格。五项监督名册、两个工作簿的标本键和三份去重 H5AD 的输入槽已经核对。域适配器、双分支启动入口和新版训练结果由执行 agent 按第 7 节生成。

## 1. 固定数据快照与读取契约

两份文件都在 `/fs/home/zhangyaojie/summary_1124/`。启动时记录并比对以下 SHA-256。

|文件|SHA-256|用途|
|---|---|---|
|`summary_NSCLC_1124.xlsx`|`5eac0b5f4508e872dd2922782fb88c1400b864c087226fefee444a5dd20cce34`|`sheet1` 限定 NSCLC 标本和临床窗口，`sheet2.source_h5ad` 定位表达文件|
|`summary_paired_NSCLC_1124.xlsx`|`52c591cc15a22b15b51eb7996961cac5c37cd5328fe168eadc70387e6a35abfa`|`样本判定` 复核组织和标本键，`患者明细` 连接同一患者的标本，`数据来源.h5ad` 复核路径|

两个样本表按 `(dataset, patient_ids, sample_ids)` 一对一连接。实核 61 个来源、2,274 份标本、1,684 个来源内患者标识，标本键集合、组织、时间、疗程和细胞数一致。配对表按其自身口径有 104 名治疗前后配对患者、45 名血液/肺原发配对患者、15 名原发/转移配对患者。配对记录用于划分和核查，监督入组不要求成对。配对表的“有响应”含任一响应分项非缺失，计数口径宽于本模型的二分类标签。

|工作簿来源|当前文件（均由 sheet2 解析）|完整 H5AD 患者/标本|NSCLC 表内患者/标本|原始 counts 与基因字段|
|---|---|---:|---:|---|
|HJJ · In House-NSCLC-136|`HJJ_NSCLC/HJJ_NSCLC_verified_1126.h5ad`|122/158|120/155|`X` CSR 2,364,903 × 58,336，`var/gene_name`|
|NG · In House-NSCLC-19|`NG/scRNAseq/NG_yyl_verified_1126.h5ad`|16/24|16/24|`X` CSR 208,001 × 31,272，`var/index`|
|GM · GSE207422|`GM/GSE207422_verified_1126.h5ad`|14/14|14/14|`X` CSR 89,432 × 24,292，`var/index`|

**必须改旧建册器的 HJJ 特例。** 1126 版的主 `X` 命中 14,677/15,012 个目标基因，`raw/X` 是 1,848 维稠密矩阵，抽查含负数和小数。使用主 `X` 后，本次从 HJJ、NG、GM 各一个真实标本读出的 256 × 15,012 counts 均通过有限、非负、整数检查。把路径、槽、对应 var 和文件内容指纹一起写进 manifest。当前快照用新缓存目录重建索引、嵌入和模型。

去重报告中的 25 对已知重复标本已逐对核对，当前三个 H5AD 每对恰保留一端。HJJ、NG、GM 各作一个来源折，GM 与 GSE207422 共用一个来源 ID。NG P01 保留一份术前和两份不同平台的术后标本，始终按一个患者分配。执行时从三个去重 JSON 读取已删除的来源内患者 ID，并验证无回流。来源副本、旧 verified、历史拼接 IAT 文件不得作为额外来源。[去重汇总](../outputs/deduplication/inhouse_1126/validation.json) · [历史标本对](../outputs/figures/pan_ici_v3_loco_audit_261125/inhouse_metadata/full_specimen_expression_evidence.csv)

## 2. 五项监督任务与 LOCO 折

下表按当前工作簿和 H5AD 的 `obs.response`、实际细胞视图重新建册。每个非空来源格即一次 LOCO 的**留出患者 R/NR**，训练患者为同列其余非空格之和。标本数按 `sample_ids` 计，统计与打分单位均为患者。各列患者有交集。

|留出来源|pre_tumor|pre_pbmc|post_tumor|post_t|post_immune_t|
|---|---:|---:|---:|---:|---:|
|HJJ|24/21|—|45/48|45/48|45/48|
|NG|3/4|—|5/11|5/11|5/11|
|GM / GSE207422|0/1|—|4/8|4/8|4/8|
|GSE205335|4/8|—|—|—|—|
|GSE306542|—|6/6|—|—|—|
|zenodo_17342100|—|4/4|—|—|—|
|GSE317309|—|0/18|—|—|—|
|GSE291670|—|—|3/3|—|—|
|GSE243013|—|—|—|115/91|115/91|
|GSE176021|—|—|—|6/9|6/9|
|GSE179994|—|—|—|7/4|7/4|
|GSE229353|—|—|—|—|2/3|
|**开发患者 R/NR**|**31/34**|**10/28**|**57/70**|**182/171**|**184/174**|
|**开发患者 / 标本**|**65 / 67**|**38 / 38**|**127 / 128**|**353 / 356**|**358 / 361**|
|**LOCO 折 / 可算双类指标的折**|**4 / 3**|**3 / 2**|**4 / 4**|**6 / 6**|**7 / 7**|

监督标签仅取相应 H5AD 的标准 `obs.response`（大小写不敏感定位唯一列），R=1、NR=0。在同一标本验证细胞归属与标签一致性。全缺失标本记录原因并排除，有效标签混杂则报错。患者内跨标本冲突仅按下述已核实的白名单处理。不得用 Excel、RVT、RECIST、病理类别或同患者的另一标本补标签。只保留原五份配置定义的来源、`pan_registry.REGIMENS` 含免疫治疗方案和字面 `pre` 或 `post`。纯化疗、单独靶向、SCLC、未规定时间窗均在监督任务之外。

|任务|标本与细胞选择|
|---|---|
|`pre_tumor`|治疗前 `lung_tumor` 或以 `_metastasis` 结尾的实体灶。开发来源取标本全部可用细胞，GSE205335 为 12 人 14 份。排除正常组织、胸水、CSF。HJJ/NG/GM 有病理终点背景，GSE205335 有影像终点背景，分来源报告。|
|`pre_pbmc`|治疗前血液。GSE306542 取血液 CD45+，Zenodo 取 PBMC，GSE317309 仅基线人源 PBMC。后者为疫苗联合 ICB 来源，18 人全为 NR。|
|`post_tumor`|治疗后实体灶，取 HJJ/NG/GM/GSE291670 标本全部可用细胞。`sorting=NA` 在报告中标为分选信息未记录。127 人中 NG P01 的两份术后文库各占该患者一半。|
|`post_t`|治疗后实体灶。HJJ、NG 用 `lineage == "T"`，GM 用 `all_cluster_annotation == "T cell"`，GSE243013 用 `sub_cell_type` 的 `CD4T_`、`CD8T_`、`T_gdT_` 前缀。GSE176021 与 GSE179994 取 `CD3+` 或 `CD3+_digital`。|
|`post_immune_t`|HJJ、NG、GM、GSE176021、GSE179994 沿用上述 T 视图。GSE243013 改用全部 `CD45+_digital`，另纳入 GSE229353 的全部 `CD45+`。同一个细胞组来自同一标本。|

保留 GSE179994 P1 的 `GSE179994_P1.post.1`、`GSE179994_P1.post.2`（转移淋巴结，R），排除 `.post.3`。P13 只保留 `GSE179994_P13.post.2`（转移淋巴结，NR），排除 `.post.1`。二者基线标本也排除于 pre_tumor 挑战。治疗前任务预测后续观察应答。治疗后任务描述取材时表达与应答的关系，分开解释术后组织和在疗活检。

**挑战集随任务锁定。** pre_tumor 分开评估 GSE317309 人源肿瘤的 15 NR（17 份）与 GSE179994 数字 CD3+ 基线的 6 R（6 份）。post_t、post_immune_t 各评估 GSE185204 同一批 3 NR（27 份区域标本），另报移除既有区域 QC 标记的 `GSE185204_MSK1344_R1` 后的患者概率。pre_pbmc、post_tumor 本轮没有独立挑战来源。GSE317309 的血液开发和肿瘤挑战有 11 名同患者，GSE179994 的 6 名基线挑战患者也进入治疗后 T 任务。监督权重、选参和任务结论分别管理。上述挑战集曾在 v3 评估，报告中标明这一历史。

**划分验收示例。** pre_tumor 留 HJJ 时训练 7 R/13 NR，测 24 R/21 NR。留 GSE205335 时训练 27 R/26 NR，测 4 R/8 NR。留 GM 时训练 31 R/33 NR，仅测 1 NR。pre_pbmc 留 GSE306542、Zenodo、GSE317309 时分别训练 4/22、6/24、10/10。post_t 留 GSE243013 时训练 67/80，测试 115/91。五项全部 24 折的训练侧均含两类。

## 3. 域适配数据怎样进折

**域池从整个 NSCLC 总表建立。** 样本选择读取标本键、组织、人源和表达 QC 信息，独立于治疗、时间及应答字段。有标签、无标签、既往治疗、未记录治疗的合格标本都可进入。同一患者只有原发或只有转移也可入组。按配对表 `lung_tumor == true OR metastasis == true` 取并集，计 1,658 份肺原发、151 份转移，共 **1,809 份、1,626 个来源内患者、60 个来源**，表中合计 11,695,320 个细胞。这是 QC 与折隔离前的候选规模。全程不向 SSL dataset、sampler、loss 或 checkpoint 选择器提供 response 及其代理字段。

这里采用工作簿对转移的明确定义，SSL 候选含 GSE276139 的 6 份 `leptomeningeal_metastasis_CSF`，在 manifest 中单列 `site`。仅取实体原发与实体转移的口径为 1,803 份。血液、正常肺/淋巴结/脑、胸水和 `bronchus_tumor` 均无这两种入组标记。pre_pbmc 的 B 分支用这个肿瘤域适配的 encoder，在与 A 相同的血液患者上训练头，用其自身 LOCO 衡量跨组织迁移。

**先定折，再训练任何会更新参数的模块。** 使用来源家系 `family`、跨来源患者 `patient_uid`、标本/重复发布映射。已确认同标本只留一份。同一患者的前/后、血液/组织、不同部位和平台都跟随该患者。对新增 SSL 来源检查原始 study、GSM/标本别名和既有交叉表。二次发布或 atlas 子集回溯到母研究，必要时核对细胞与表达指纹。存在具体重合线索但尚不能归属的 SSL 记录单列待核。裸条码、编号后缀或数据集前缀均不足以判断生物学身份。

1. 建全局 SSL 禁用表 `C`，包括 GSE317309、GSE179994、GSE185204 的**整家系及对应患者和重复标本**。这三家系是五任务的挑战来源并集。它们在第 2 节明确列出的其他任务仍可进入该任务的监督训练。仅从工作簿按这三个来源名扣除，SSL 上限降为 57 个来源、1,569 个来源内患者、1,689 份标本。
2. 对任务 `t` 留出家系 `h`，先生成与两分支共享的固定 `train_dev / heldout / challenge` 清单。令 `U(t,h)` 为通过输入 QC 的组织候选，扣除 `C`、整个 `h`、本次显式排除的来源、上述禁用对象的患者/标本别名。留出来源中即使是无标签、其他时间、其他组织或未进入监督名册的患者也要隔离。例如，留 HJJ 再扣 155 份，工作簿侧至多 1,534 份、1,449 个来源内患者，其后还要扣 QC 和别名。允许训练侧 HJJ/NG/GM 的合格肿瘤用于 SSL。
3. 在 `U(t,h)` 上**从原始 bc_large.ckpt 初始化**并执行第 4 节。每个候选头共享本折 encoder。开发折之间不得接力微调。最终重训使用 `U(t,final)`，取消开发留出，继续排除 `C`、显式排除来源及别名，从原始基座开始。最终头只见本任务全体开发患者。
4. 每次拟合前断言 SSL 拟合集与禁用集在 family、UID、已知标本别名、同文件细胞行上交集均为空。监督训练单独核对本任务的 heldout 和 challenge，避免把全局 SSL 禁用表错用于监督入组。允许不同任务/折复用已完成的适配权重，条件为**实际 SSL 输入、抽样与优化参数、初始基座、代码及种子指纹完全相同**，且对请求复用的折重新检查禁用表。24 个开发折和 5 个最终重训共提出 29 个适配请求。每个不同的有效输入只适配一次。

上述隔离可审计的范围是本项目的域适配与监督训练。原始 STACK 模型卡给出预训练语料为人源 scBaseCount，工作簿本身无法证明公开测试队列是否被基座预训练见过。在结果中区分这两个层次。[STACK 模型卡](https://huggingface.co/arcinstitute/Stack-Large) · [训练与测试隔离原则](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

### 原始表达读取与 SSL 来源准入

- 每个来源在 `source_schema` 固定 counts 槽（`X`、`raw/X` 或经核实的 counts layer）、相应 var、基因列、物种列和来源依据。按标本键与 obs 精确求行交集。有人鼠混合时分别筛人源细胞和人基因。有效视图为空时记录标本及原因。监督任务要求满足第 2 节全部计数。
- 目标基因沿用 `basecount_1000per_15000max.pkl` 的 15,012 个基因及顺序。使用固定符号映射，重复符号的 counts 相加，缺失补零，另存该来源实际测到的基因轴掩码 `present_gene_mask`。如 chenlulab_huaxi、E_MTAB_6149_6653 的符号带字面双引号，需要剥离成对外引号。GSE162498 只有 Ensembl ID 时使用版本固定的静态人基因映射。记录命中数、重复、缺失、映射版本和哈希，歧义映射不计入。零基因命中时排除该来源。记录输入细胞总数与过滤数。
- 验证矩阵来源并逐块检查所取 counts 为有限、非负、整数。当前 GSE119911 为 TPM，GSE136246 给出含负数的标准化矩阵，E_MTAB_6308 提供保留小数的原始定量。这三份现有输入不符合本方案的整数 NB 目标，记入排除清单。可读的整数 counts 使用 CSR 按行取数，CSC 转换和稠密矩阵读取均设内存上限。对齐后零文库细胞从 SSL 排除。严禁取整修复、回填标准化值或重复 log1p。任何源的处理都不得以留出性能或临床标签为依据。
- `prepare` 输出每一折**实际**的来源、患者、标本、细胞、原发/转移及各排除原因计数。候选分母到实际拟合分母逐项可对账。监督来源若有输入异常，停止该任务并指出具体标本。可独立判明不合格的外围 SSL 来源记入排除表后继续。

## 4. 两条模型分支与优化

基座与基因表位于 `/data/home/zhangyaojie/Stack/notebooks/tutorial-embed-model/`。读到的 `bc_large.ckpt` 为 9 层、100 个隐藏 token、token_dim=16、组长 256。分类时输入 raw counts `[B,256,15012]`，经一次 `log1p → _reduce_and_tokenize → _run_attention_layers`，每细胞 1,600 维，组内平均得 `[B,1600]`，接二分类头。两分支均复用 `StackCellSetClassifier` 此路径。

|设置|A · frozen_base|B · ssl_adapted|
|---|---|---|
|得到 encoder|加载原始基座，全部冻结、eval|本折无标签适配后保存权重，全部冻结、eval|
|监督阶段|只更新分类头|只更新分类头|
|候选与比较|两种头 × 两档 LR|相同四候选，配对复用 A 的患者及精确抽样计划|

**B 的可执行默认值。** 固定一个额外 SSL 阶段、1 个 SSL epoch。令 `base` 为加载的 STACK，仅解冻 `base.layers[7]`、`base.layers[8]` 的参数（含块内归一化）。`gene_reduction`、`gene_pos_embedding`、前七块、原预训练 NB 解码器 `output_mlp` 全部冻结。optimizer 仅接收 allowlist 中 `requires_grad=True` 的张量。解码器参与可微前向，保留从 loss 回到后两块的梯度。此阶段没有应答分类头参与计算。

1. 每位合格患者在该 epoch 贡献 4 个 cell set，每组 256 个细胞。同患者多标本按稳定种子打乱后轮转，样本多于 4 个时当轮抽 4 个。组内取同标本的全部可用细胞类型，少于 256 时才有放回补齐。跨患者打乱 cell set 顺序。SSL seed=1126，患者等权，输出各来源实际抽样份额。无需病人前后配对或构造 R/NR 正负对。
2. 对每组从 `present_gene_mask` 的基因中均匀无放回抽 `max(1,floor(0.20*n_present))` 个基因，组内细胞共享掩码。输入为一次 `log1p(counts)` 后把被遮基因置零。目标为遮挡前的原始整数 counts。沿用基座 tokenizer、attention 和 NB 均值/离散度解码，library size 为遮挡前已对齐 counts 的细胞内总和。解码的 `px_scale` 在该来源实测基因上重新归一化后乘 library size。只对被遮挡且实测的位置求平均负二项负对数似然（含实测零）。各组先在本组有效位置求均值，再在累计组间等权平均。损失固定为 masked NB NLL，SW 权重为 0。复用原有解码/NB 逻辑并显式传 mask。原 `base.forward` 会自行随机遮挡和叠加 SW，需走可控的 SSL 前向。
3. AdamW，lr=`1e-5`，weight decay=`1e-4`，固定学习率，microbatch=1 组，累计 8 组更新，最后不足 8 组按实际组数取均值并更新，梯度范数裁剪 1.0。默认 FP32。支持 BF16 的 GPU 可用 BF16 前向，NB 参数、归一化和损失用 FP32，同时把精度策略计入指纹。每步记录 NLL、梯度范数和已处理组数。使用固定末步权重，无需临床标签、留出折损失或早停。
4. 保存与严格加载器兼容的 `.ckpt`（含 `hyper_parameters.model_config` 和 `state_dict`），或实现并测试“基座 SHA + 两层参数差量”的严格加载。加载后验证相同输入的 pooled embedding 可重现。恢复训练时同时恢复 optimizer、已完成步、累计边界和 RNG。只在 optimizer step 边界写恢复点。

**共同监督协议。** 两个头分别是 `LayerNorm(1600)+Linear(1600,2)` 和 `Dropout(0.2)+Linear(1600,2)`，各配 `5e-5`、`1e-4`。每折每候选新建头及 AdamW，weight decay=`1e-4`、batch=8、20 epoch、model seed=0、sampling seed=123。每位训练患者每 epoch 32 组，每组 256 细胞，多标本轮转分配共 32 组。每组独立从同一标本的任务视图中抽取，少于 256 个可用细胞才有放回补齐。分类交叉熵权重取本折**训练患者**数 `N/(2*n_class)`。全开发重训亦重新算权重。

**缓存边界。** 保留原方案的精确 cell-set 缓存。A 和 B 可共享行索引、训练计划及独立 eval 计划。embedding key 至少含**实际 encoder 权重 SHA**、代码与精度、源文件内容哈希、表达槽/基因映射、视图和完整细胞组顺序。B 先完成该折适配，再在线编码本折训练组和留出评估组。SSL 更新期间只缓存 counts 或索引。相同 encoder/输入的四个头复用同一批 float32 pooled 向量。跨细胞注意力要求整组编码。并发写使用锁、原子提交和完成标志。

## 5. 评分、选参与训练量

固定 eval 种子按标本覆盖所有细胞，尾组在标本内补齐。先对每组 logits 取 softmax 的 R 概率，再按“标本内组均值 → 患者内标本等权均值”聚合。严格 `p_R > 0.5` 判 R。每任务/分支/候选每位开发患者只有一条 OOF 预测。

- **首要结果**为预指定 `layernorm_linear / 5e-5` 在 A、B 的逐来源 LOCO。比较双类来源的等权平均 BA（B − A），另报逐来源差值、患者配对的 Brier/NLL 差值。可固定 OOF，在同来源同真实类别内以患者为单位配对 bootstrap 2,000 次，给出描述性 95% 区间，小来源列出原始分母。post_t 与 post_immune_t 另按 353 名共同开发患者、共同的六个来源比较。
- **逐来源输出**包括患者数、R/NR、混淆矩阵、两类召回率、BA、AUROC、AP-R、AP-NR、Brier、自然对数 NLL，以及仅用训练侧 R 比例的参照。单类折/挑战输出实际类别召回率与命中数、概率分布、Brier、NLL。双类 BA、AUROC、两方向 AP 记为 null。pre_tumor 的 GM 报告 0/1 或 1/1，pre_pbmc 的 GSE317309 以 18 为分母。禁止拼接两个类别与来源完全绑定的挑战来源来计算 AUROC。
- **每任务每分支独立四选一。** 先比较双类来源等权平均 BA（保留六位），再比这些来源等权平均患者 NLL（低者优先）、较小 lr、`layernorm_linear`。双类来源不足两个时取预指定配置。胜者的 LOCO 分数标作开发选参成绩。两条分支分别全开发重训，锁定 encoder、头、阈值和名单后，再在各自挑战集上一次性推断。挑战结果不反馈至选参或分支选择。
- **工作量。** 每条分支为 24 折 × 4 = 96 次候选头训练及 5 次最终重训，两条共 **192 次折内头训练 + 10 次最终头重训**。B 另有第 3 节的域适配请求。另行运行三项敏感性分析。pre_tumor 去 GSE205335 后 53 人（27/26）。pre_pbmc 去 GSE317309 后 20 人（10/10）。post_immune_t 去 GSE229353 后 353 人（182/171）。两分支都重新划分，B 的 SSL 域池也排除被移除的家系，沿用同一选参规则。

## 6. 交付给实现 agent 的代码与产物

从以下已有模块扩展新版入口。v3 的 HJJ 特例和全局特征缓存均需按第 1、4 节调整。

|位置|实现要求|
|---|---|
|`configs/classifier/pan_ici_20261126/`|公共配置、五份具名任务、来源表达 schema 与 SSL 配置。沿用 `configs/classifier/pan_ici/` 的来源/视图白名单，增加两表 SHA、家系/UID、全局挑战禁用表、分支和超参数。保留旧 CLI 和配置。|
|`src/stack/classifier/pan_registry.py` 与新增 `pan_ssl_dataset.py`|按版本读取 counts 槽，监督数据复用 `eligible`、`matches_view`、GSE179994 白名单。生成监督名册、无标签域池、固定折清单和禁止交集报告。SSL dataset 只返回 counts、基因掩码及追溯 ID，训练输入不含标签列。|
|`src/stack/classifier/pan_ssl.py`|实现本折受限解冻、masked NB、适配循环、严格 checkpoint 加载及断点续训。复用 `models/core/base.py`、`models/core/losses.py` 与 `model_loading.py`。|
|`src/stack/classifier/pan_cache.py`、`pan_train.py`、`model.py`|复用对齐、精确抽样、头训练、聚合、指标逻辑。把“全局先编码所有开发患者”改为按有效 encoder/折构造缓存，使 `fit`、`predict` 接收正确的 checkpoint 与患者角色。|
|`scripts/run_pan_ici_20261126.sh`|提供 `prepare`、`smoke`、`run` 三个子命令。支持 `PAN_BRANCHES=frozen_base,ssl_adapted`、`PAN_GPU_IDS`、可选 `PAN_TASKS` 和可重复的 `--exclude-source`。按已分配卡数排队，每个 worker 独占一张卡，单卡可串行，多个任务共享相同适配请求时只允许一次写入。|

统一使用 `cache/pan_ici_20261126/` 与 `outputs/classifier/pan_ici_20261126/`。准备阶段落盘 `source_schema`、`registry.json`、`ssl_candidates`、`splits.json`、逐折 `ssl_manifest`、实际索引/指纹与 `exclusions`。训练输出按任务/分支/run_id/折定位，保存实际配置、SSL 训练日志与 checkpoint、候选头、训练曲线、`oof_predictions.csv`、`cohort_metrics.json`、`prior_baseline.json`、`selection_table.json`、`final_head.pt`、`locked.json`、`challenges.json` 和双分支配对差值表。每份预测均能追溯至 fold、patient_uid、来源、head/lr、输入视图、抽样计划及 encoder SHA。run_id 计入两表、实际 manifest、配置、相关实现与权重指纹。只有内容匹配且完整的运行可跳过。

## 7. 开跑顺序与验收

执行 agent 先实现第 6 节的接口，再从仓库根目录按以下顺序实际执行。默认 `PAN_REGISTRY_PYTHON=/data/home/zhangyaojie/miniconda3/envs/scanpy/bin/python` 负责工作簿与名册，`PAN_TRAIN_PYTHON=/data/home/zhangyaojie/miniconda3/envs/Stella/bin/python` 负责 GPU 训练。启动器设置 `PYTHONPATH=$PWD/src`，卡号使用调度器分配给本作业的可见设备。

```bash
bash scripts/run_pan_ici_20261126.sh prepare
PAN_GPU_IDS=0 bash scripts/run_pan_ici_20261126.sh smoke
PAN_GPU_IDS=0,1,2,3,4 PAN_BRANCHES=frozen_base,ssl_adapted bash scripts/run_pan_ici_20261126.sh run
```

1. **prepare 验收。** 逐来源、任务、角色核对第 1–2 节计数，断言所有已知重复对只留一端、配对 UID 同折、GSE179994 特例正确、留出与挑战别名零交集。核对第 3 节候选数并解释每折 SSL 实际规模。读取真实 HJJ 的 `X` 并匹配 `var/gene_name`，用回归测试捕获误用 `raw/X`。
2. **smoke 验收。** 小型合成 LOCO 跑通两分支、选参、重训及单类挑战。另用真实合格标本、真实基座在 GPU 完成至少一次 SSL 更新、重载并跑两头预测。检查后两层至少一项权重有有限非零更新，其余层和 NB 解码器逐张量不变。监督阶段 encoder 全部不变。在测试副本中打乱或删除应答字段，固定 RNG 与基座后，SSL 域池、抽样及首步损失应相同。测试缺失基因不计损失、补抽/聚合、A/B 计划相同而不同权重的 embedding 不串用、冻结在线/缓存前向一致，以及错误跨折复用被拒绝。
3. **run 验收。** 按两阶段“开发折与锁定 → 挑战”执行。主实验有 192 份候选折头、10 个锁定模型。逐任务每个候选的 OOF 患者数为 65、38、127、353、358。核查两分支 OOF 患者键与实际细胞组一致，每个模型可由基座或适配权重和头严格重载。在受控输出目录保存完成状态与逐折指标后汇总。正式结果由这次新运行产生。
