# DeepShield — Current Development Status

**Project:** DeepShield — Deep-Learning-Based Network Intrusion Detection System
**Dataset:** CIC-IDS2017
**Status date:** 9 December 2026
**Development stage:** ResMLP implementation completed; first training run completed; validation analysis pending.

---

## 1. Project Overview

DeepShield is an academic project to develop a deep-learning-based Network Intrusion Detection System (NIDS) using the CIC-IDS2017 dataset.

The project aims to classify network traffic into benign traffic and different attack categories. Particular attention is given to minority attack detection, generalization, stable training, and practical inference.

The current implementation uses a Residual Multi-Layer Perceptron (ResMLP) as the primary deep-learning architecture. Traditional machine-learning models are retained as baselines for comparison.

## 2. Dataset Preparation

The project uses the CIC-IDS2017 MachineLearningCSV dataset.

### Initial dataset

| Property | Value |
|---|---:|
| Original records | 2,830,743 |
| Original columns | 79 |
| Input features | 78 |
| Target column | Label |
| Classes | 15 |

The dataset underwent cleaning and label-conflict analysis.

### Conflict-free dataset

| Property | Value |
|---|---:|
| Records retained | 2,823,723 |
| Columns | 79 |
| Classes | 15 |
| Remaining label conflicts | 0 |

Exact duplicate feature vectors were also investigated. A group-aware split strategy was designed to prevent identical feature vectors from appearing across different data splits.

### Train, validation and test split

The approved split uses deterministic, per-class stratified group splitting with seed 42.

| Split | Records | Approximate proportion |
|---|---:|---:|
| Train | 1,976,604 | 70% |
| Validation | 423,560 | 15% |
| Test | 423,559 | 15% |
| **Total** | **2,823,723** | **100%** |

The split preserves all records, all 15 classes, and prevents feature groups from overlapping across splits.

## 3. Preprocessing

Preprocessing was fitted using the training data and then applied to the validation and test data.

The preprocessing pipeline includes:

- Median imputation for missing values.
- Robust scaling.
- Removal of 8 constant features.
- Removal of 5 exact duplicate features.

The resulting model input contains **65 numerical features** and 15 target classes.

The preprocessed train and validation datasets are stored under:

`data/processed/deepshield_work/preprocessed/`

The class weights are stored under:

`data/processed/deepshield_work/class_weights/`

The training pipeline uses the existing capped square-root inverse-frequency class weights. No additional oversampling or focal loss has been introduced.

## 4. Baseline Experiments

Traditional machine-learning and simpler neural-network models were evaluated before developing ResMLP.

### Recorded baseline results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Random Forest — weighted | 99.7759% | 81.2878% | 99.7711% |
| Random Forest — unweighted | 99.7504% | 78.2291% | 99.7271% |
| MLP — weighted | 76.9515% | 28.9225% | 80.7047% |
| MLP — unweighted | 76.8072% | 13.4219% | 77.1509% |
| SGD — unweighted | 45.4716% | 10.0426% | 56.6978% |
| Dummy classifier | 80.4738% | 5.9454% | 71.7670% |
| SGD — weighted | 13.1800% | 3.3536% | 22.0851% |

Random Forest was the strongest recorded baseline.

The difference between accuracy, weighted F1 and Macro F1 highlights the importance of evaluating minority-class performance rather than relying on accuracy alone.

**Evaluation note:** The test split was used in the earlier baseline evaluation. Consequently, it must not be treated as a completely unseen dataset in the final project report. It must remain excluded from further model selection and tuning.

## 5. ResMLP Architecture

The approved architecture accepts 65 input features and produces 15 output logits.

### Architecture specification

1. **Input projection**
   - Linear: 65 → 256
   - Batch Normalization
   - ReLU

2. **Two residual blocks**
   - Linear: 256 → 256
   - Batch Normalization
   - ReLU
   - Dropout: 0.10
   - Linear: 256 → 256
   - Batch Normalization
   - Identity shortcut connection
   - ReLU after residual addition

3. **Classification head**
   - Linear: 256 → 128
   - ReLU
   - Dropout: 0.20
   - Linear: 128 → 15

Each residual block computes:

`y = ReLU(F(x) + x)`

The model returns raw logits. Softmax is not applied before CrossEntropyLoss.

**Total trainable parameters: 317,455.**

## 6. Training Configuration

The first ResMLP implementation follows the approved training configuration.

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss | Weighted CrossEntropyLoss |
| Loss reduction | Mean |
| Maximum epochs | 50 |
| Training batch size | 1024 |
| Validation batch size | 2048 |
| Random seed | 42 |
| CPU threads | 4 |
| Device | CPU |
| LR scheduler | ReduceLROnPlateau |
| Scheduler metric | Validation Macro F1 |
| Scheduler patience | 3 |
| Early stopping metric | Validation Macro F1 |
| Early stopping patience | 8 |
| Minimum early-stopping improvement | 0.001 |

The best checkpoint is saved whenever validation Macro F1 achieves a strict new high. The early-stopping patience tracker separately uses the configured minimum improvement.

Training loads only the training and validation splits. It does not load the test CSV.

## 7. Implementation Status

The following implementation files have been created under `src/models/deepshield/`:

| File | Responsibility | Status |
|---|---|---|
| `__init__.py` | Package exports | Complete |
| `model.py` | ResMLP architecture | Complete |
| `dataset.py` | Dataset loading, validation and DataLoaders | Complete |
| `config.py` | Centralized training configuration | Complete |
| `train.py` | Training, validation, checkpointing and reporting | Complete |

The implementation was reviewed and tested using synthetic data and integration checks before the first full training run.

An important correction was made to weighted loss aggregation: batch losses are aggregated using the sum of target class weights as the denominator, matching the weighted mean CrossEntropyLoss definition.

The implementation passed the relevant checks for model output dimensions, finite loss and gradients, data loading, class-weight validation, validation metrics, early stopping, checkpoint saving, and artifact generation.

## 8. First Full ResMLP Training Run

**Execution date:** 9 December 2026
**Maximum configured epochs:** 50
**Epochs completed:** 28
**Stopping condition:** Early stopping
**Total training time:** 1,881.43 seconds (approximately 31 minutes 21 seconds)

### Best validation results

| Metric | Result |
|---|---:|
| Best epoch | 20 |
| Validation Macro F1 | 0.341669 |
| Validation accuracy | 0.878638 |
| Validation weighted F1 | 0.853750 |

### Training observations

- Training loss decreased from 1.219786 in epoch 1 to 0.347826 in epoch 28.
- The best validation Macro F1 was achieved at epoch 20.
- Validation performance fluctuated substantially between epochs.
- Validation loss increased considerably during several later epochs.
- The learning rate was reduced from 0.001 to 0.0005 at epoch 16, then to 0.00025 at epoch 24 and 0.000125 at epoch 28.
- Early stopping was triggered at epoch 28 after eight epochs without a qualifying improvement.

The best checkpoint was saved successfully.

### Checkpoint locations

`data/processed/deepshield_work/model_outputs/resmlp/checkpoints/best_model.pt`

`data/processed/deepshield_work/model_outputs/resmlp/checkpoints/latest_checkpoint.pt`

The training artifacts are stored under:

`data/processed/deepshield_work/model_outputs/resmlp/`

These generated outputs are kept outside Git tracking through the existing `data/processed/` ignore rule.

## 9. Current Assessment

The first ResMLP run confirms that the model implementation and full training pipeline work on the available CPU environment.

However, the validation results show that further analysis is necessary.

The main observations are:

1. Training loss consistently decreased.
2. Validation performance was unstable.
3. The best Macro F1 was 34.17%, substantially below the Random Forest baseline Macro F1 recorded earlier.
4. Accuracy alone does not provide enough information about the model's attack-detection quality.
5. Per-class metrics and confusion matrices must be examined before proposing changes.

No architecture changes, additional sampling methods, focal loss, or threshold adjustments have been approved at this stage.

## 10. Next Development Tasks

The next work should follow this order:

### Task 1 — Analyze validation results

- Examine per-class precision, recall and F1.
- Identify classes with poor recall or F1.
- Inspect the raw and row-normalized confusion matrices.
- Identify the most frequent class-confusion patterns.

### Task 2 — Analyze training behaviour

- Examine training and validation loss across epochs.
- Track validation Macro F1 and learning-rate changes.
- Investigate the gap between training and validation performance.
- Determine whether the observed instability is concentrated in particular classes.

### Task 3 — Decide on improvements

Only after the validation analysis should possible improvements be considered. Any change must have a clear justification and be evaluated using the validation split.

### Task 4 — Freeze the final model

Once the architecture and training configuration are selected, freeze the model and its configuration.

### Task 5 — Final evaluation and inference

Evaluate the frozen model using the previously reserved test data, while explicitly documenting that the test split was already used for baseline evaluation.

Then complete the inference pipeline and prepare the final model comparison and project report.

## 11. Development Environment

| Component | Environment |
|---|---|
| Operating system | Arch Linux |
| Python | 3.14.x |
| PyTorch | 2.15.0+cpu |
| Hardware | Intel Core i5-10310U |
| RAM | 15 GiB |
| GPU acceleration | Not available |
| Development environment | CODE-OSS |
| Repository | `Nishanth-21-prog/DeepShield` |
| Main branch | `main` |

The first full training run completed successfully using CPU execution.

## 12. Current Milestone Summary

**Completed:**
- Dataset cleaning and conflict resolution.
- Duplicate and feature analysis.
- Group-aware train/validation/test splitting.
- Preprocessing and class-weight preparation.
- Baseline model experiments.
- ResMLP architecture design and approval.
- Dataset and DataLoader implementation.
- Centralized training configuration.
- Training loop and validation implementation.
- Weighted loss aggregation correction.
- First full ResMLP training run.
- Best and latest checkpoint generation.

**Currently in progress:**
- Detailed analysis of ResMLP validation performance.

**Not yet completed:**
- Validation-driven model improvements.
- Final model selection and configuration freeze.
- Final test assessment.
- Complete inference workflow.
- Final project documentation and presentation.

---

**Overall project status:** The first end-to-end ResMLP training pipeline is operational. The project has moved from architecture implementation into experimental analysis and model improvement.

**Next immediate milestone:** Understand the first ResMLP validation results before changing the model or training strategy.
