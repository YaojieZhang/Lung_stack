# Binary Repeated Nested CV Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in binary patient-response workflow with repeated nested patient-level CV, deterministic dynamic/fixed cell-set sampling, reusable outer-test manifests, patient-level model selection, and unchanged legacy defaults.

**Architecture:** Keep the current legacy holdout workflow intact and dispatch the new strategy from the same CLI. Put label mapping, split generation, patient metrics, and manifest persistence in focused modules; extend the dataset with explicit sampling modes; keep inner search and outer evaluation in separate orchestration functions so an outer-test loader cannot exist during selection.

**Tech Stack:** Python, NumPy, PyTorch, h5py/AnnData, scikit-learn, unittest/pytest.

---

### Task 1: Label mapping and binary model contract

**Files:**
- Create: `src/stack/classifier/labels.py`
- Modify: `src/stack/classifier/__init__.py`
- Test: `tests/test_classifier_label_mapping.py`
- Test: `tests/test_classifier_model.py`

- [ ] Write failing tests for the two mappings, unknown labels, stable output order, preservation of original response fields, and `n_classes=2`.
- [ ] Run the focused tests and confirm they fail because the mapping API is absent.
- [ ] Implement immutable mappings and strict transformation with public type annotations/docstrings.
- [ ] Run the focused tests and existing model tests.

### Task 2: Repeated nested patient splits

**Files:**
- Create: `src/stack/classifier/splits.py`
- Test: `tests/test_classifier_repeated_cv.py`

- [ ] Write failing tests for repeat coverage, disjointness, class presence, inner containment, and deterministic seeds on an 8:19 binary toy cohort.
- [ ] Run the tests and confirm the split API is absent.
- [ ] Implement frozen split records, `StratifiedKFold` generation, validation, and JSON serialization helpers.
- [ ] Run split tests and verify exact reproducibility.

### Task 3: Patient metrics and deterministic selection helpers

**Files:**
- Create: `src/stack/classifier/metrics.py`
- Test: `tests/test_classifier_metrics.py`
- Test: `tests/test_classifier_nested_training.py`

- [ ] Write failing tests for patient aggregation, NLL, Brier score, binary AUROC/AUPRC, recalls, unavailable metrics, trial tie-breaking, seed ensembling, and median final epoch.
- [ ] Run the tests and confirm the new APIs are absent.
- [ ] Implement metric functions and pure selection/ensemble helpers with NaN for undefined ranking metrics.
- [ ] Run focused tests.

### Task 4: Dynamic and fixed cell-set sampling

**Files:**
- Modify: `src/stack/classifier/dataset.py`
- Test: `tests/test_classifier_dynamic_sampling.py`
- Test: `tests/test_classifier_dataset.py`

- [ ] Write failing tests for legacy equivalence, stable hash/seed derivation, per-patient balance, epoch changes, fixed evaluation plans, replacement behavior, metadata, and worker reproducibility.
- [ ] Run the tests and verify failures are due to missing sampling modes.
- [ ] Extend the dataset with patient pools, original/target labels, `set_epoch`, four sampling modes, diagnostics, and precomputed indices while preserving the legacy code path byte-for-behavior.
- [ ] Run dynamic and legacy dataset tests.

### Task 5: Outer-test sampling manifests

**Files:**
- Create: `src/stack/classifier/sampling_manifest.py`
- Test: `tests/test_classifier_sampling_manifest.py`

- [ ] Write failing tests for fingerprint sensitivity, compressed round-trip order/dtype, exact reuse, policy behavior, mismatch failures, and label-mode-independent indices.
- [ ] Run the tests and confirm the manifest API is absent.
- [ ] Implement schema-v1 fingerprinting, sampling-plan hashing, NPZ save/load/validation, and manifest-index policy handling.
- [ ] Run manifest tests.

### Task 6: Nested training orchestration and leakage boundary

**Files:**
- Create: `src/stack/classifier/nested.py`
- Modify: `src/stack/classifier/train.py`
- Test: `tests/test_classifier_nested_training.py`

- [ ] Write failing orchestration tests with a synthetic dataset and fake encoder proving outer loaders are created only after selection, inner patient NLL drives stopping, outer labels do not rank trials, refit uses all outer-train patients, and all seeds reuse one manifest.
- [ ] Run the focused tests and confirm expected failures.
- [ ] Implement class weights, epoch-aware loaders, inner seed/fold training, pooled OOF selection, median-epoch refit, delayed outer evaluation, and prediction artifacts.
- [ ] Run nested orchestration tests.

### Task 7: CLI, artifacts, repeated-CV aggregation, and legacy dispatch

**Files:**
- Modify: `src/stack/classifier/train.py`
- Modify: `src/stack/classifier/__init__.py`
- Test: `tests/test_classifier_nested_training.py`
- Test: `tests/test_cli_help.py`

- [ ] Write failing tests for new CLI defaults/options, mode validation, saved configuration, repeat OOF coverage, consensus aggregation, and legacy default dispatch.
- [ ] Run focused tests and confirm expected failures.
- [ ] Add the requested CLI surface, full run configuration, split/label artifacts, repeated metrics, consensus predictions, warnings, and clear contextual errors.
- [ ] Run focused tests plus existing classifier/CLI tests.

### Task 8: End-to-end verification

**Files:**
- Test only; no new production scope.

- [ ] Run every unittest command listed in `prompt.md` plus the added metrics suite.
- [ ] Run the focused pytest suite, `compileall`, and `python -m stack.classifier.train --help`.
- [ ] Run a lightweight generate/reuse manifest smoke test without loading the real pretrained checkpoint; record exact hash/index equality.
- [ ] Inspect `git diff --check`, `git status --short`, and the final diff to confirm changes are restricted to `src/stack/classifier/` and `tests/`.

