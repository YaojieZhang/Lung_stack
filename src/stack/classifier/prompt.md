请在/data/home/zhangyaojie/Lung_stack/src/stack/classifier分支中，实现一个完整的二分类、患者级 repeated nested cross-validation、动态 cell-set 采样，以及可持久化复用的 outer-test cell-set 基准协议。

要求所有修改仅限于/data/home/zhangyaojie/Lung_stack/src/stack/classifier文件夹中，不得对此文件夹以外的任何内容做修改。

开始前先检查当前分支、相关文件和测试，不要基于假设直接修改。使用测试驱动开发：每一项功能先写失败测试，再写最小实现并运行验证。

# Integrated Binary Response Classification Implementation Plan

## Goal

将当前三分类 Stack classifier 扩展为一个可向后兼容的新训练模式：

1. 将 `MPR` 和 `pCR` 合并为 `Responder`，NMPR为Non-Responder，执行 `Non-Responder vs Responder` 二分类；
2. 使用 patient-level repeated nested stratified 3-fold cross-validation；
3. 训练 split 每个 epoch 对患者内细胞动态重新采样；
4. inner validation 和 outer test 使用固定、可复现的随机 cell-set 采样；
5. 每名训练患者贡献相同数量的 cell sets；
6. 使用 patient-level early stopping、模型选择和最终评价；
7. outer test 在超参数和训练 epoch 确定前不可访问；
8. 将 outer test 实际使用的精确 cell-set 索引持久化保存；
9. 后续 baseline、不同分类头、不同预训练模型或其他模型能够直接复用完全相同的 outer-test cell sets；
10. 保留当前三分类、固定 holdout 和连续切分模式，确保已有实验可复现。

## Current behavior that must be corrected in the new mode

当前代码存在以下行为：

* `CellSetClassificationDataset` 初始化时生成一次 `self.samples`；
* 患者细胞按照 AnnData 原始顺序连续切分；
* `max_samples` 实际截取前 `max_samples * sample_size` 个细胞；
* `DataLoader(shuffle=True)` 只重排固定 cell sets；
* 同一个 fold/trial 的所有 epoch 使用相同 cell-set 组成；
* 当前 fold helper 不是严格不重叠的标准 K-fold；
* 当前每个 trial 完成后都会立即计算 test；
* early stopping 使用 cell-set validation loss；
* 当前标签为 `NMPR/MPR/pCR` 三分类。
* outer-test cell-set 索引没有被完整保存，后续模型无法确保使用完全相同的测试输入。

新模式必须修复这些问题，但 legacy 模式行为必须保持不变。

---

# 1. Recommended file structure

优先修改或创建以下文件：

```text
src/stack/classifier/
├── __init__.py
├── labels.py                 # 新增：标签映射及验证
├── splits.py                 # 新增：repeated nested patient-level splits
├── sampling_manifest.py      # 新增：outer-test cell-set manifest 的生成、保存、加载、校验和指纹；
├── dataset.py                # 修改：legacy、动态及固定随机 cell-set 采样
├── model.py                  # 最小修改：确认支持 n_classes=2
├── metrics.py                # 患者级指标
└── train.py                  # 修改：nested CV orchestration，训练流程、inner selection、outer refit 和结果汇总。

tests/
├── test_classifier_dataset.py
├── test_classifier_model.py
├── test_classifier_label_mapping.py
├── test_classifier_dynamic_sampling.py
├── test_classifier_repeated_cv.py
├── test_classifier_sampling_manifest.py
└── test_classifier_nested_training.py
```

避免无关的大规模重构。

---

# 2. Label mapping

在 `src/stack/classifier/labels.py` 中实现：

```python
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class LabelMapping:
    mode: str
    output_labels: tuple[str, ...]
    original_to_output: Mapping[str, str]


THREE_CLASS_MAPPING = LabelMapping(
    mode="three_class",
    output_labels=("NMPR", "MPR", "pCR"),
    original_to_output={
        "NMPR": "NMPR",
        "MPR": "MPR",
        "pCR": "pCR",
    },
)

NONRESPONDER_VS_RESPONDER_MAPPING = LabelMapping(
    mode="nonresponder_vs_responder",
    output_labels=("Non-Responder", "Responder"),
    original_to_output={
        "NMPR": "Non-Responder",
        "MPR": "Responder",
        "pCR": "Responder",
    },
)
```

提供：

```python
def get_label_mapping(mode: str) -> LabelMapping:
    ...


def transform_sample_labels(
    sample_labels: Mapping[str, str],
    mapping: LabelMapping,
) -> dict[str, str]:
    ...
```

要求：

* `NMPR -> Non-Responder`
* `MPR -> Responder`
* `pCR -> Responder`
* 未知标签直接报错；
* missing label 继续沿用当前过滤逻辑；
* 不直接覆盖原始 response；
* predictions 中同时保存：

  * `original_response`
  * `target_label`
  * `target_index`

新增 CLI：

```text
--label-mode {three_class,nonresponder_vs_responder}
```

默认：

```text
three_class
```

确保旧命令行为不变。

新实验显式使用：

```text
--label-mode nonresponder_vs_responder
```

在 `run_config.json` 和 checkpoint 中保存完整 label mapping。

---

# 3. Binary class counts and validation

对当前27名患者，新模式预期：

```text
Non-Responder = 8
Responder = 19
```

程序启动时输出并保存：

```json
{
  "original_label_counts": {
    "NMPR": 8,
    "MPR": 10,
    "pCR": 9
  },
  "target_label_counts": {
    "Non-Responder": 8,
    "Responder": 19
  }
}
```

每个 inner 和 outer split 必须验证：

* train 中两个类别都存在；
* validation/test 中两个类别都存在；
* 同一患者不能同时进入两个 split；
* 所有 split 都以 `sample_id` 为基本单位；
* 不允许以 cell 为单位切分。

---

# 4. Repeated nested stratified 3-fold CV

在 `src/stack/classifier/splits.py` 中增加明确的数据结构：

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class PatientSplit:
    train_sample_ids: tuple[str, ...]
    eval_sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class InnerFold:
    inner_fold: int
    train_sample_ids: tuple[str, ...]
    val_sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class OuterFold:
    repeat: int
    outer_fold: int
    train_sample_ids: tuple[str, ...]
    test_sample_ids: tuple[str, ...]
    inner_folds: tuple[InnerFold, ...]
```

实现：

```python
def make_repeated_nested_stratified_folds(
    sample_labels: Mapping[str, str],
    *,
    outer_repeats: int,
    outer_folds: int,
    inner_folds: int,
    split_seed: int,
) -> tuple[OuterFold, ...]:
    ...
```

使用：

```python
sklearn.model_selection.StratifiedKFold
```

Outer：

```python
StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=split_seed + repeat,
)
```

Inner：

```python
StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=derived_inner_seed,
)
```

默认：

```text
outer_repeats = 5
outer_folds = 3
inner_folds = 3
```

要求：

* 一个 repeat 内，每名患者恰好作为 outer test 一次；
* 一个 repeat 的3个 outer test folds 合并后恰好覆盖全部患者；
* inner folds 只能使用当前 outer train 患者；
* outer test 患者不得出现在任何 inner train 或 inner validation；
* splits 在训练开始前一次性生成；
* 所有 trials 共享完全相同的 splits；
* splits 保存到：

```text
<cv_output>/cv_splits.json
```

保存每个 split 的：

* repeat；
* outer fold；
* inner fold；
* patient IDs；
* target label counts；
* original label counts；
* split seed。

新增 CLI：

```text
--cv-strategy {
    legacy_holdout7,
    repeated_nested_stratified_3fold
}
--outer-repeats INT
--outer-folds INT
--inner-folds INT
--split-seed INT
```

默认保持 legacy 行为。新实验显式选择：

```text
--cv-strategy repeated_nested_stratified_3fold
--outer-repeats 5
--outer-folds 3
--inner-folds 3
```

---

# 5. Dynamic train cell-set sampling

在 `CellSetClassificationDataset` 中增加：

```python
sampling_mode: str = "legacy_contiguous"
cell_sets_per_patient: Optional[int] = None
sampling_seed: int = 42
split_identifier: str = ""
precomputed_cell_sets: Optional[
    Mapping[str, Sequence[np.ndarray]]
] = None
```

支持：

```text
legacy_contiguous
epoch_random
fixed_random
precomputed_manifest
```

语义：

## legacy_contiguous

完全保留现有行为，包括当前连续切分和尾部补采样逻辑。

## epoch_random

只用于 train：

* 初始化时建立患者细胞池，不永久固定 cell sets；
* 每个 epoch 调用 `set_epoch(epoch)`；
* 对每位患者重新生成指定数量的 cell sets；
* 每名患者生成相同数量；
* 单个 cell set 只包含同一患者的细胞；
* 患者细胞数不少于 `sample_size` 时，单个 set 内无放回采样；
* 不同 sets 之间允许重叠；
* 不同 epoch 之间允许重叠；
* 患者细胞数少于 `sample_size` 时允许 replacement，并记录 warning；
* dataset 长度在所有 epoch 中保持不变。

## fixed_random

用于 inner validation 和 outer test：

* 使用固定 seed；
* dataset 初始化时生成一次随机 partition；
* 后续 epoch 不变化；
* 同一 split 的所有 trials 使用相同 cell sets；
* seed 不包含 trial ID、模型 seed或 epoch；
* 不使用 AnnData 原始顺序前部截断；
* 默认通过患者内固定 permutation 尽量使用全部细胞；
* 尾部不足 `sample_size` 时可以有放回补齐。

## precomputed_manifest

用于加载已经保存的 outer-test cell sets：

* 不执行任何随机采样；
* 严格使用 manifest 中保存的精确索引；
* 保持患者顺序、cell-set 顺序和 set 内细胞顺序；
* 检查索引合法性、患者归属和 sample_size；
* metadata 中写入：
* sampling_source="precomputed_manifest"
* sampling_plan_hash
* cell_set_index
* manifest_path

构建：

```python
self.patient_cell_pools: dict[str, np.ndarray]
self.patient_original_labels: dict[str, str]
self.patient_target_labels: dict[str, int]
```

增加：

```python
def set_epoch(self, epoch: int) -> None:
    ...
```

只有：

```text
split=train
sampling_mode=epoch_random
```

时才重新生成采样计划。

---

# 6. Stable random seeds

不得使用 Python 内置：

```python
hash(sample_id)
```

使用稳定 hash，例如：

```python
import hashlib


def stable_string_seed(value: str) -> int:
    digest = hashlib.blake2b(
        value.encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "little") % (2**32 - 1)
```

明确区分：

```text
split_seed
sampling_seed
loader_seed
model_seed
```

推荐派生方式：

```python
repeat_seed = base_seed + repeat * 100_000

outer_sampling_seed = (
    base_sampling_seed
    + repeat * 100_000
    + outer_fold * 10_000
)

inner_sampling_seed = (
    outer_sampling_seed
    + inner_fold * 1_000
)

train_epoch_seed = (
    inner_sampling_seed
    + epoch
    + stable_string_seed(sample_id)
)
```

要求：

* `trial_id` 不得进入 sampling seed；
* `trial_id` 不得进入 DataLoader batch-order seed；
* 同一 split 的不同 trial 必须看到相同 cell sets 和相同 batch order；
* 不同 epoch 的 train cell sets 必须不同；
* validation/test cell sets 必须固定；
* 模型初始化 seed应由独立参数控制；
* 若支持多个 model seeds，同一配置集合必须使用同一组 seeds。

新增 CLI：

```text
--sampling-seed INT
--model-seeds 0
```

`--model-seeds` 支持逗号分隔：

```text
0,1,2
```

如果多个 model seeds：

* inner CV 中对同一患者的多个 seed 概率先求平均；
* 再计算配置的 pooled OOF metrics；
* outer final refit 对多个 seeds 分别训练；
* outer test 概率取 seed ensemble 平均。

---

# 7. Patient-balanced train sampling

新增 CLI：

```text
--train-sampling-mode {
    legacy_contiguous,
    epoch_random
}
--train-cell-sets-per-patient INT
--eval-sampling-mode {
    legacy_contiguous,
    fixed_random
}
```

新模式推荐：

```text
train_sampling_mode = epoch_random
train_cell_sets_per_patient = 32
eval_sampling_mode = fixed_random
sample_size = 256
```

每个 epoch 总训练 sets：

```text
n_train_patients × train_cell_sets_per_patient
```

不得根据患者细胞数决定训练 set 数量。

`max_samples` 在 legacy 模式中继续保留；新动态模式优先使用 `train_cell_sets_per_patient`。如果同时传入冲突参数，输出清晰错误或 warning，不得静默产生歧义。

不默认使用少数类患者过采样，因为这会使8名 NMPR 患者被反复复制。类别不平衡通过 class-weighted loss处理。

---

# 8. Class-weighted binary loss

新增：

```text
--class-weighting {none,balanced}
```

二分类新模式推荐：

```text
balanced
```

对于某一训练 fold，只能使用该 fold 的训练患者计算权重：

```python
weight_c = n_train_patients / (
    n_classes * n_train_patients_in_class_c
)
```

例如：

```python
criterion = torch.nn.CrossEntropyLoss(
    weight=torch.tensor(
        [weight_nmpr, weight_responder],
        dtype=torch.float32,
        device=device,
    )
)
```

严格要求：

* inner fold 权重只用 inner train patients 计算；
* outer final refit 权重只用 outer train patients 计算；
* 不得使用 inner validation 或 outer test 标签计数计算权重；
* 权重及训练患者类别计数写入 metrics/config。

因为每名患者每个 epoch 已贡献相同数量 cell sets，该加权相当于在患者级纠正 `8:19` 类别不平衡。

---

# 9. Patient-level validation loss

当前 patient probability aggregation 逻辑继续保留：

```python
patient_probability = mean(cell_set_probabilities)
```

新增 patient-level NLL：

```python
def compute_patient_nll(
    patient_rows: Sequence[Mapping[str, object]],
    labels: Sequence[str],
    eps: float = 1e-8,
) -> float:
    ...
```

以及 patient-level Brier score。

对患者 `i`：

```text
NLL_i = -log(mean_probability_of_true_class)
```

总体：

```text
patient_nll = mean(NLL_i over patients)
```

同时实现 patient-level Brier score。

Early stopping：

```text
inner validation patient NLL
```

不得再以 cell-set validation loss作为新模式的 early stopping 主指标。

仍可记录：

* train cell-set loss；
* validation cell-set loss；

但它们仅用于诊断。

---

# 10. Inner-CV model selection

对每个 outer fold：

1. 保持 outer test 完全不可访问；
2. 在 outer train 中创建3个 inner folds；
3. 对每个 candidate config 在完全相同的 inner folds、sampling plans 和 model seeds 上训练；
4. 每个 inner fold使用 patient NLL early stopping；
5. 保存该 inner validation 患者的预测概率；
6. 合并3个 inner folds，形成全部 outer-train patients 的 pooled OOF predictions；
7. 对每个配置计算 pooled patient-level metrics。

配置排序使用明确的词典序：

```text
1. maximize balanced_accuracy
2. maximize macro_f1
3. minimize patient_nll
4. minimize trainable_parameter_count
5. lowest trial_id，确保确定性
```

主要指标不得使用普通 accuracy，因为二分类患者分布约为 `8:19`。

每个配置保存：

```text
inner_oof_predictions.csv
inner_cv_metrics.json
inner_best_epochs.json
sampling_plan_hashes.json
```

选出的配置保存：

```text
selected_config.json
```

其中包括：

* head type；
* LR；
* weight decay；
* dropout；
* middle dimension；
* sample size；
* train cell sets per patient；
* class weighting；
* inner pooled metrics；
* trainable parameter count；
* 每个 inner fold/seed 的 best epoch。

---

# 11. Final epoch selection and outer refit

对选中配置，收集所有 inner folds 和 model seeds 的 best epochs。

使用中位数：

```python
final_epoch = max(
    1,
    round(median(inner_best_epochs)),
)
```

随后：

1. 使用全部 outer train patients；
2. 使用相同动态采样策略；
3. 固定训练 `final_epoch` 个 epoch；
4. 不再划分 validation；
5. 不查看 outer test；
6. 训练结束后才构建 outer test DataLoader；
7. outer test 只评估一次。

结构上避免在 trial search 阶段构建 outer test loader。不要只靠调用约定阻止 test leakage。

如果使用多个 model seeds：

* 每个 seed独立 refit；
* 每个 seed只评估一次 outer test；
* 分别对同一固定 outer-test manifest 评估;
* 对同一患者的 outer test 概率取 seed平均；
* 保存单 seed 和 ensemble 结果。

---

# 12. Outer-test fixed cell-set manifest

为确保 baseline、不同分类头、不同 checkpoint 或其他模型使用完全相同的 outer-test 输入，必须保存 outer test 的精确 cell-set 索引。

12.1 文件结构

```text
<output_dir>/outer_test_sampling_manifests/
├── repeat_0_outer_fold_0.npz
├── repeat_0_outer_fold_1.npz
├── repeat_0_outer_fold_2.npz
├── ...
└── manifest_index.json
```

每个 manifest 至少包含：

```text
repeat
outer_fold
split = outer_test
sample_id
cell_set_index
sample_size
local_cell_indices
absolute_obs_indices
cell_ids / obs_names
sampling_seed
sampling_mode
dataset_path
dataset_fingerprint
groupby_col
patient_total_cell_count
sampling_plan_hash
manifest_schema_version
created_at
git_commit_sha
sampling_code_version
```


必须保存最终实际使用的精确索引，不能只保存随机种子。

优先使用压缩 .npz。不要把大量索引直接写入 JSON。

---

# 13. Dataset fingerprint

在 `sampling_manifest.py` 中实现：

```python
def compute_dataset_fingerprint(
    *,
    dataset_path: str,
    obs_names: Sequence[str],
    sample_ids: Sequence[str],
    n_obs: int,
    genelist_fingerprint: str,
    groupby_col: str,
) -> str:
    ...
```

指纹至少综合：

* 规范化数据路径；
* 总细胞数；
* `obs_names` 稳定 hash；
* `sample_id` 列稳定 hash；
* `groupby_col`；
* gene-list fingerprint；
* 文件内容或关键元数据 hash。

不能只依赖路径或修改时间。

加载 manifest 时重新计算指纹，严格校验。

---

# 14. Outer-test manifest policy

新增 CLI：

```text
--outer-test-sampling-manifest-dir PATH
--outer-test-sampling-policy {
    generate,
    reuse,
    generate_or_reuse
}
--overwrite-outer-test-sampling-manifest
```

## generate

* 按固定随机规则生成 outer-test cell sets；
* 保存精确索引；
* 已存在时默认报错；
* 只有显式 overwrite 才覆盖。

## reuse

* 必须加载已有 manifest；
* 不得重新采样；
* manifest 缺失、患者不一致、索引越界、指纹不匹配或 `sample_size` 不匹配时立即失败；
* 不允许静默回退。

## generate_or_reuse

* manifest 存在且校验通过时复用；
* 不存在时生成；
* 存在但校验失败时立即报错。

---

# 15. Manifest generation and leakage prevention

outer-test sampling manifest 可以在 CV splits 确定后预生成，但必须满足：

* 预生成阶段只确定 cell indices；
* 不加载模型；
* 不提取 encoder embedding；
* 不执行预测；
* 不计算 outer-test metrics；
* 不将 outer-test 表达数据用于模型选择。

outer-test DataLoader 和实际表达数据读取仍应在最终配置确定后进行。

必须从代码结构上保证：

```text
inner hyperparameter search
    不持有 outer-test DataLoader
    不调用 outer-test evaluate
```

---

# 16. Fair-comparison constraints

以下实验应能够共享同一组 outer-test manifests：

```text
baseline模型
不同分类头
不同学习率或weight decay
不同预训练checkpoint
不同模型架构
三分类与二分类
legacy与dynamic train sampling消融
```

复用时必须一致：

* CV patient splits；
* repeat 和 outer fold；
* outer-test patient IDs；
* `sample_size`；
* 每位患者 cell-set 数量；
* 每个 set 的精确细胞索引；
* set 内细胞顺序；
* patient-level aggregation 方式。

如果输入数据、预处理、gene list 或 `sample_size` 不兼容，必须创建新的版本化 manifest，不得覆盖原 manifest。

cell-set manifest 本身与 target label 无关。因此，同一 patient split 下，三分类与二分类可以复用相同 cell indices。

---

# 17. Manifest index

生成：

```json
{
  "schema_version": 1,
  "dataset_fingerprint": "...",
  "sample_size": 256,
  "cv_strategy": "repeated_nested_stratified_3fold",
  "folds": {
    "repeat_0/outer_fold_0": {
      "path": "repeat_0_outer_fold_0.npz",
      "sampling_plan_hash": "...",
      "test_sample_ids": ["P1", "P2"]
    }
  }
}
```

`manifest_index.json` 用于后续模型快速定位对应 repeat/fold 的 manifest。

---

# 18. Required binary patient metrics

在 patient-level 实现并测试：

```text
accuracy
balanced_accuracy
macro_f1
AUROC
AUPRC
patient_nll
Brier score
Non-Responder recall
Responder recall
confusion matrix
```

约定：

```text
negative class = Non-Responder
positive class = Responder
```

同时保存：

```text
specificity = Non-Responder recall
sensitivity = Responder recall
```

当某个非常小的 fold 中指标无法定义时：

* 返回 `null`/NaN并输出明确 warning；
* 不使用伪造的0替代；
* pooled OOF metrics 应正常定义。

---

# 19. Repeated outer-CV aggregation

每个 repeat 的3个 outer folds合并后应覆盖全部27名患者。

生成：

```text
repeat_0_oof_predictions.csv
repeat_1_oof_predictions.csv
...
repeat_4_oof_predictions.csv
```

每条记录至少包括：

```text
repeat
outer_fold
sample_id
original_response
target_label
prob_Non-Responder
prob_Responder
pred_label
selected_trial_id
selected_head
selected_lr
selected_weight_decay
model_seed_count
n_cell_sets
outer_test_sampling_plan_hash
outer_test_manifest_path
```

每个 repeat 计算一次27人级别指标。

最终报告：

```text
mean ± standard deviation across 5 repeats
```

对每位患者，将5次 outer OOF 概率平均：

```python
consensus_probability = mean(
    probability from each repeat
)
```

生成：

```text
patient_consensus_predictions.csv
consensus_metrics.json
consensus_confusion_matrix.json
```

不能把：

```text
27 patients × 5 repeats = 135
```

当作135名独立患者。

---

# 20. Sampling diagnostics

每个 train epoch 记录：

```text
epoch
n_patients
cell_sets_per_patient
total_cell_sets
unique_cells_sampled_per_patient
coverage_ratio_per_patient
within_set_duplicate_rate
across_set_reuse_rate
sampling_plan_hash
```

定义稳定的：

```python
def compute_sampling_plan_hash(samples) -> str:
    ...
```

不需要把所有 indices 保存进 JSON，但 hash 必须能验证：

* 同一 seed、同一 epoch可复现；
* 相邻 epoch采样计划不同；
* 同一 split不同 trial采样计划相同；
* validation/test多次访问不变化。
* outer-test generate 与 reuse 完全相同。

将诊断保存至：

```text
sampling_history.json
```

TensorBoard 至少记录：

```text
sampling/mean_patient_coverage
sampling/mean_across_set_reuse
sampling/within_set_duplicate_rate
```

---

# 21. Output directory structure

新模式建议：

```text
outputs/classifier/binary_repeated_nested_cv/
├── run_config.json
├── label_mapping.json
├── cv_splits.json
├── outer_test_sampling_manifests/
│   ├── manifest_index.json
│   ├── repeat_0_outer_fold_0.npz
│   └── ...
├── repeat_0/
│   ├── outer_fold_0/
│   │   ├── inner_cv/
│   │   │   ├── trial_000/
│   │   │   │   ├── seed_0/
│   │   │   │   │   ├── inner_fold_0/
│   │   │   │   │   ├── inner_fold_1/
│   │   │   │   │   └── inner_fold_2/
│   │   │   │   ├── inner_oof_predictions.csv
│   │   │   │   └── inner_cv_metrics.json
│   │   │   └── trial_001/
│   │   ├── selected_config.json
│   │   ├── final_models/
│   │   ├── outer_test_predictions.csv
│   │   └── outer_test_metrics.json
│   ├── outer_fold_1/
│   └── outer_fold_2/
├── repeat_0_oof_predictions.csv
├── repeat_0_metrics.json
├── ...
├── all_repeat_predictions.csv
├── patient_consensus_predictions.csv
├── consensus_metrics.json
└── repeated_cv_summary.json
```

`run_config.json` 必须保存：

* 完整 CLI；
* git commit SHA；
* label mapping；
* CV strategy；
* splits seeds；
* sampling seeds；
* model seeds；
* sampling modes；
* hyperparameter grid；
* class weighting；
* primary selection metric；
* manifest policy；
* manifest directory；
* dataset fingerprint；
* software versions。

---

# 22. CLI example

新功能完成后，应支持如下命令：

```bash
PYTHONPATH=src /data/home/zhangyaojie/miniconda3/envs/Stella/bin/python \
  -m stack.classifier.train \
  --checkpoint /data/home/zhangyaojie/Stack/notebooks/tutorial-embed-model/bc_large.ckpt \
  --adata /data/home/zhangyaojie/Lung_stack/data/preneo_IAT.h5ad \
  --genelist /data/home/zhangyaojie/Stack/notebooks/tutorial-embed-model/basecount_1000per_15000max.pkl \
  --output-dir /data/home/zhangyaojie/Lung_stack/outputs/classifier/pre_response/IAT_binary_repeated_nested_cv \
  --label-mode non_responder_vs_responder \
  --cv-strategy repeated_nested_stratified_3fold \
  --outer-repeats 5 \
  --outer-folds 3 \
  --inner-folds 3 \
  --split-seed 42 \
  --sampling-seed 123 \
  --model-seeds 0 \
  --train-sampling-mode epoch_random \
  --train-cell-sets-per-patient 32 \
  --eval-sampling-mode fixed_random \
  --sample-sizes 256 \
  --class-weighting balanced \
  --head-types linear,dropout_linear,layernorm_linear \
  --lrs 1e-5,2e-5,5e-5,1e-4 \
  --weight-decays 1e-4 \
  --folds all \
  --outer-test-sampling-policy generate \
  --outer-test-sampling-manifest-dir \
  /data/home/zhangyaojie/Lung_stack/outputs/shared_outer_test_manifests
```

如果新 CV 模式不再使用 legacy `--folds`，应清晰报错或忽略并打印 warning，不得静默产生误解。

后续 baseline 或其他模型：

```bash
--outer-test-sampling-policy reuse \
--outer-test-sampling-manifest-dir \
/data/home/zhangyaojie/Lung_stack/outputs/shared_outer_test_manifests
```

后续实验必须同时复用：

```text
cv_splits.json
outer_test_sampling_manifests/
```

第一轮不要默认加入高参数量 attention 或大型 MLP。应先建立：

```text
linear
dropout_linear
layernorm_linear
```

基线。

---

# 23. Required tests

## Label tests

新增 `tests/test_classifier_label_mapping.py`，覆盖：

1. NMPR映射到Non-Responder；
2. MPR映射到Responder；
3. pCR映射到Responder；
4. 输出标签顺序固定为 `Non-Responder, Responder`；
5. 未知标签报错；
6. 原始标签信息得到保留；
7. three-class legacy mapping不变。

## Split tests

新增 `tests/test_classifier_repeated_cv.py`，覆盖：

1. 每个 repeat包含3个 outer folds；
2. 一个 repeat内每名患者恰好作为 outer test一次；
3. outer train/test无重叠；
4. inner folds只能使用 outer train患者；
5. inner train/val无重叠；
6. 每个 split中两个类别都存在；
7. 相同 seed完全复现；
8. 不同 repeat产生不同划分；
9. 所有 trial共享同一个 split manifest；
10. binary标签计数为8和19的toy data可成功完成3-fold。

## Dynamic Sampling tests

新增 `tests/test_classifier_dynamic_sampling.py`，覆盖：

1. legacy模式与当前行为完全一致；
2. 相同 seed、epoch和患者产生相同indices；
3. epoch 0和epoch 1产生不同sampling plan；
4. 每名患者恰好生成指定数量sets；
5. 单个set不跨患者；
6. 患者细胞足够时单个set内无重复；
7. 患者细胞不足时replacement正确；
8. dynamic模式不只使用原始顺序前部细胞；
9. validation/test sampling固定；
10. 不同trial不改变sampling plan；
11. dataset长度跨epoch不变；
12. `num_workers=0` 和 `num_workers=2` 可复现；
13. sampling plan hash稳定；
14. 每名患者训练权重相等。

## Manifest tests

1. 相同 split 和 seed 生成的 manifest 完全一致；
2. `reuse` 模式不调用随机采样；
3. 加载后精确索引逐项一致；
4. 不同模型加载同一 manifest 时 hash 相同；
5. 三分类和二分类可复用相同 cell indices；
6. dataset fingerprint 不匹配立即失败；
7. patient IDs 不匹配立即失败；
8. `sample_size` 不匹配立即失败；
9. 索引越界立即失败；
10. cell ID 与 absolute index 不一致立即失败；
11. manifest 缺失时 `reuse` 立即失败；
12. `generate` 默认不覆盖已有 manifest；
13. prediction 文件记录 manifest path 和 hash；
14. `.npz` 保存和加载后索引顺序、dtype不变；
15. outer-test loader 在配置选定前不会创建；
16. `generate_or_reuse` 在存在合法 manifest 时不会重新生成。

## Metrics tests

覆盖：

1. patient probability正确聚合；
2. binary confusion matrix正确；
3. balanced accuracy正确；
4. macro-F1正确；
5. AUROC/AUPRC正确；
6. patient NLL正确；
7. Brier score正确；
8. positive class固定为Responder；
9. unavailable metric返回NaN/null并warning。

## Nested training tests

新增 `tests/test_classifier_nested_training.py`，使用小型 synthetic dataset 和 mocked encoder，覆盖：

1. outer test loader在配置选择完成前不会创建；
2. inner validation用于early stopping；
3. outer test不参与trial ranking；
4. trial ranking使用pooled inner OOF balanced accuracy；
5. tie-break顺序正确；
6. final epoch使用inner best epochs中位数；
7. selected config使用全部outer train refit；
8. outer test只在final model上评估；
9. multiple seeds的概率正确ensemble；
10. prediction artifacts包含原始及二分类标签。
11. outer refit 的所有 seeds 使用同一 manifest；
12. baseline 与新模型加载同一 manifest 后得到相同输入 cell indices。

---

# 24. Synthetic smoke test

执行：

```text
2 repeats
3 outer folds
3 inner folds
2 trial configs
2 epochs
```

运行两次：

```text
第一次：outer-test policy = generate
第二次：outer-test policy = reuse
```

验证：

* 完整目录生成；
* 每个 repeat 的 OOF 覆盖全部患者；
* outer test 未用于 inner search；
* train sampling 跨 epoch 变化；
* val sampling 固定；
* 同一 fold 不同 trial sampling hash 一致；
* 二分类映射正确；
* selected config 和 final refit 正确；
* 两次运行的 outer-test：

  * repeat一致；
  * outer fold一致；
    -患者一致；
  * cell-set数量一致；
  * 每个cell index一致；
  * set内顺序一致；
  * sampling plan hash一致。

允许模型预测因模型 seed 或架构不同而变化。


# 25. Engineering constraints

必须遵守：

* 不修改 Stack 主模型结构；
* 不修改 generation/finetune pipeline；
* 不允许 cell-level train/test泄漏；
* 不允许同一 cell set混合不同患者；
* 不删除现有 CLI；
* legacy模式默认行为保持不变；
* 新模式必须显式启用；
* outer test不可参与超参数选择；
* class weights只能基于当前训练 fold；
* sampling seed不得包含trial ID；
* validation/test sampling不得随epoch变化；
* outer-test `reuse` 不得重新采样；
* 不得仅依赖 seed 重建 outer-test sets；
* patient-level metrics是模型选择和最终报告的主要指标；
* 不将重复CV预测当作独立患者；
* 公共函数添加类型注解和docstring；
* 所有错误信息应包含具体repeat/fold/trial/sample ID上下文。

---

# 26. Verification commands

完成后运行：

```bash
python -m unittest tests.test_classifier_dataset
python -m unittest tests.test_classifier_model
python -m unittest tests.test_classifier_label_mapping
python -m unittest tests.test_classifier_dynamic_sampling
python -m unittest tests.test_classifier_repeated_cv
python -m unittest tests.test_classifier_sampling_manifest
python -m unittest tests.test_classifier_nested_training
python -m compileall src/stack/classifier
PYTHONPATH=src python -m stack.classifier.train --help
```

如环境有 pytest：

```bash
pytest -q \
  tests/test_classifier_dataset.py \
  tests/test_classifier_model.py \
  tests/test_classifier_label_mapping.py \
  tests/test_classifier_dynamic_sampling.py \
  tests/test_classifier_repeated_cv.py \
  tests/test_classifier_sampling_manifest.py \
  tests/test_classifier_nested_training.py
```

---

# 27. Completion report

完成后输出：

1. 修改和新增的文件；
2. 标签映射设计；
3. repeated nested CV数据流；
4. dynamic sampling实现；
5. seed派生规则；
6. outer-test isolation机制；
7. outer-test manifest 格式；
8. dataset fingerprint 逻辑；
9. generate/reuse 行为；
10. patient-level early stopping和selection逻辑；
11. 输出artifact结构；
12. 所有测试命令及实际结果；
13. generate/reuse smoke-test 结果；
14. legacy兼容性结果；
15. 已知限制。

不要仅声明“测试通过”，必须提供实际命令输出摘要。不要提交或推送代码，除非用户明确要求。
