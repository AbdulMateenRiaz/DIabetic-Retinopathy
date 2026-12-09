# Project Report: Modules 1 and 2

**Project:** Deep Learning for Diabetic Retinopathy Screening Support (ANN and DL, supervisor Dr. Aksam Iftikhar)
**Branch:** `milestone-1`

> Educational screening-support project. **Not clinically validated and not suitable for diagnosis.**

**Status in one paragraph.** Module 1 (Pima tabular data) was built **and executed** here; its results below are real outputs of that run. Module 2 (APTOS retinal images) was built and smoke-tested on synthetic images only, because the APTOS data and Kaggle credentials are on the student's machine. **No Module 2 results exist yet.** Section 5 lists exactly what could not be run.

---

## 1. File-by-file summary

| File | What it is |
|---|---|
| `.gitignore` | Ignores `.venv/`, caches, `module2_retina/data/`, and model weight files (`*.keras`, `*.h5`). |
| `REPORT.md` | This report. |
| `module1_tabular/diabetes_module1.ipynb` | Module 1 notebook, **executed, outputs preserved** (21 code cells, 0 errors). Data audit, zero-value handling, split, linear regression (BMI), logistic regression, MLP with manual backprop, scikit-learn and Keras MLPs, hyperparameter studies, evaluation, analysis, Milestone 1 evidence and improvement proposals. |
| `module1_tabular/data/pima-indians-diabetes.data.csv` | Pima data (768 rows, header-less). Third-party mirror, see section 3. |
| `module1_tabular/results/` | `classification_test_metrics.csv`, `classification_validation_metrics.csv`, `regression_metrics.csv`, `model_configs.json`. |
| `module1_tabular/requirements.txt`, `README.md` | Libraries, run steps, data source and hash. |
| `module2_retina/dr_module2.ipynb` | Module 2 notebook, **no outputs** (must be run on APTOS). Sections 1-11 data pipeline; 12-17 five models and the pretrained-weight search; 18-20 evaluation and diagnostics; 21 analysis worksheet (unfilled). |
| `module2_retina/requirements.txt`, `README.md` | Libraries, data setup, run steps, environment variables. |

Not committed: the build scripts and the synthetic test data used to smoke-test Module 2.

No `Outputs.docx` was produced, because the submission is notebooks with preserved outputs. This holds for Module 1 now and for Module 2 once the student runs it.

## 2. Run instructions

**Module 1** (about 2-3 minutes, CPU only):
```bash
cd module1_tabular
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab diabetes_module1.ipynb                       # Run All
```
Another data copy: set `PIMA_CSV`.

**Module 2** (needs the APTOS data; GPU recommended):
```bash
cd module2_retina
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 1. Join the competition and accept its rules, then EITHER unzip train.csv and train_images/ into data/aptos2019/
#    OR set DOWNLOAD = True in the notebook with Kaggle credentials in ~/.kaggle/kaggle.json
jupyter lab dr_module2.ipynb                             # Run All
```
Optional environment variables: `DR_DATA_DIR`, `DR_RESULTS_DIR`, `DR_MAX_IMAGES` (stratified subsample), `DR_RUN_MODELS` (for example `transfer`), `DR_QUICK=1` (2-epoch smoke test, **not** for results). Use `LABEL_MODE = "binary"` only if time requires it (mapping: 0 -> no DR, 1-4 -> DR).

## 3. Data and pretrained-weight sources actually used

| Item | Source | Notes |
|---|---|---|
| Pima Indians Diabetes | Mirror used: <https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.data.csv>. Original: <https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database> | SHA-256 of the file used: `6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af`. **Mirror not verified against the original.** Column order assumed from the dataset documentation. |
| APTOS 2019 | <https://www.kaggle.com/c/aptos2019-blindness-detection> (rules: `/rules`, data: `/data`) | **Not used by Kiro (not available here).** Academic-use permission **not verified**. Only `train.csv` is labelled; the notebook splits it itself. |
| Module 2 pretrained weights | **ImageNet** weights via `tf.keras.applications.MobileNetV2` (file `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5` from the Keras applications storage; SHA-256 `f8aff69536bd77a692c594f559c798c19bf7f3f36668fc9fa00b21c6aab4797c` in the smoke test) | **Fallback. It does not qualify for the pretrained-model bonus.** Smoke-test evidence: the model's first conv kernel equals the downloaded file's `Conv1/Conv1/kernel:0` exactly; backbone has 2,257,984 parameters. The notebook prints this evidence when run. |

**Search for a DR / retinal pretrained model** (full record in notebook section 16; Hugging Face model search for `diabetic-retinopathy`, `retina`, `fundus`, plus the RETFound README. Kaggle Models, TF Hub and GitHub code search were not searched, so the search is not exhaustive):
- `blackstarai/resnet50-diabetic-retinopathy` (<https://huggingface.co/blackstarai/resnet50-diabetic-retinopathy>, commit `47d59d7c9359d2ce0a46ad373b28b7dbe5de53c4`): file hash matches the published SHA-256 and the config has no custom layers, but **all 106 weighted backbone layers are bit-identical to ImageNet ResNet50** (maximum difference 0). The backbone was never updated; the model card contains template metrics (`[e.g., 82%]`). **Rejected.**
- `Arko007/diabetic-retinopathy-v1`: custom CNN trained from scratch on IDRiD, 384 px input, 4.77 GB file. **Rejected.**
- RETFound (<https://github.com/rmaphoh/RETFound_MAE>): genuinely retinal (1.6 million retinal images, ViT-Large), but PyTorch, gated weights and heavy. **Not used.** Pursuing the bonus would mean a deliberate decision to use PyTorch.

## 4. Model configurations and actual results

### Module 1 (executed; seed 42; one split)
**Data.** 768 records, 8 numeric features, target `Outcome` (1 = diabetes): 500 negative, 268 positive (34.9%). Zeros treated as missing in Glucose (5), BloodPressure (35), SkinThickness (227, 29.6%), Insulin (374, 48.7%), BMI (11); Pregnancies zeros kept. Median imputation and scaling fitted on training rows only. Stratified split 536 / 116 / 116 (train / validation / test).

**Configurations** (all selected on validation log-loss):

| Model | Architecture | Key settings |
|---|---|---|
| Linear regression (BMI target, 7 features) | 7 -> 1 | full-batch GD, lr 0.01, 1000 epochs (lr 0.5 diverged, 1.0+ gave NaN) |
| Logistic regression | 8 -> 1 sigmoid | full-batch GD, lr 0.1, 1000 epochs, no L2 |
| MLP, manual backprop (NumPy) | 8 -> 32 ReLU -> 1 sigmoid, 321 params | SGD momentum 0.9, lr 0.01, batch 16, L2 0, early stopping (best epoch 3 of 34 run). Gradient check: max relative error 1.5e-8 (tanh), 1.9e-7 (ReLU) |
| MLP, scikit-learn | 8 -> 16 ReLU -> 1, 161 params | Adam, lr 0.01, alpha 0.1, batch 32 (best epoch 5) |
| MLP, Keras | 8 -> 32 -> 16 -> 1, dropout 0.3, 833 trainable params | Adam, lr 0.01, batch 32, no batch norm (best epoch 2 of 23 run) |

**Regression (BMI), test set:** MSE 32.10, MAE 4.47, R² 0.437. The mean-only baseline scores MSE 57.29, MAE 6.00. The from-scratch solution matches scikit-learn (max weight difference 1.8e-5).

**Classification, test set (116 rows, 40 positives):**

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed / False alarms |
|---|---|---|---|---|---|---|---|
| Majority class | - | 0.655 | 0.000 | 0.000 | 0.000 | 0.500 | 40 / 0 |
| Logistic (scratch) | 0.5 | 0.707 | 0.579 | 0.550 | 0.564 | 0.835 | 18 / 16 |
| Logistic (scratch) | 0.25 (val-tuned) | 0.759 | 0.600 | 0.900 | 0.720 | 0.835 | 4 / 24 |
| MLP scratch | 0.5 | 0.733 | 0.610 | 0.625 | 0.617 | 0.842 | 15 / 16 |
| MLP scratch | 0.27 (val-tuned) | 0.724 | 0.565 | 0.875 | 0.686 | 0.842 | 5 / 27 |
| MLP scikit-learn | 0.5 | 0.750 | 0.649 | 0.600 | 0.623 | 0.845 | 16 / 13 |
| MLP scikit-learn | 0.27 (val-tuned) | 0.741 | 0.581 | 0.900 | 0.706 | 0.845 | 4 / 26 |
| MLP Keras | 0.5 | 0.741 | 0.619 | 0.650 | 0.634 | 0.817 | 14 / 16 |
| MLP Keras | 0.28 (val-tuned) | 0.724 | 0.562 | 0.900 | 0.692 | 0.817 | 4 / 28 |

(scikit-learn logistic regression gives the same numbers as the scratch version.)

**What the results support.**
- No model is clearly better. ROC-AUC spans 0.817-0.845, and the bootstrap 95% intervals for recall overlap (0.39-0.70 at threshold 0.5 for logistic; 0.77-0.98 at the tuned thresholds).
- At threshold 0.5 the models miss 14-18 of 40 diabetic cases. A threshold chosen on validation data to reach recall >= 0.85 gave test recall 0.875-0.900, but false alarms rose to 24-28 of 76 healthy cases, with precision 0.56-0.60.
- All three MLPs overfit after 3-6 epochs: validation loss then rises (by 0.03-0.07 at the point early stopping ended) while training loss keeps falling. Logistic regression converges smoothly.
- Evidence of overfitting, instability, and three proposed improvements for Milestone 2 (repeated cross-validation, out-of-fold threshold selection, explicit handling of imputed features) are in notebook sections 9-12. They are **proposals, not implemented**.

### Module 2 (configuration only, **no results**)
Defaults set in notebook section 12 (all editable); these have **not** been run on APTOS.

| Model | Input | Epochs (max) | Learning rate | Notes |
|---|---|---|---|---|
| MLP on flattened pixels | 64x64x3 | 25 | 1e-3 | Dense 256 / 128, dropout 0.3 |
| Custom CNN | 128x128x3 | 25 | 1e-3 | 4 conv blocks (32, 64, 128, 128), BatchNorm, GAP, dropout 0.4 |
| LeNet-5 style | 128x128x3 | 25 | 1e-3 | tanh, average pooling |
| VGG-style (small) | 128x128x3 | 25 | 1e-3 | 3 blocks of 2 conv3x3, dense 256, dropout 0.5 |
| MobileNetV2 transfer (ImageNet) | 224x224x3 | 12 frozen + 12 fine-tune | 1e-3 head, **1e-5** fine-tune | head: GAP, Dropout 0.3, Dense 128 ReLU, Dropout 0.2, Dense softmax |

Shared: sparse categorical cross-entropy, softmax, Adam, batch size 32, class weights from training labels, early stopping (patience 5, best weights restored), ReduceLROnPlateau, training-only augmentation (flips, +/-36 degree rotation, 10% zoom, brightness, contrast), five-grade labels by default, MobileNetV2 scaling to [-1, 1].
Smoke-test counts for the transfer model (from the synthetic run, structure only): phase 1 trains 164,613 head parameters with the backbone frozen; phase 2 unfreezes the last 30 backbone layers (10 weighted layers, BatchNorm stays frozen), 1,510,720 backbone parameters trainable, 1,675,333 of 2,422,597 in total.

## 5. What could not be run, and why

| Not done | Reason |
|---|---|
| **Any Module 2 training or evaluation on APTOS** | APTOS needs the student's Kaggle account and accepted rules; the sandbox is CPU-only. Section 21 of the notebook (analysis, improvement proposals) is therefore unfilled. |
| Module 2 audit on real data (class counts, image sizes, quality, duplicates, split) | Same reason. The near-duplicate threshold (`NEAR_DUP_MAX_HAMMING = 10` of 256 bits) is **untuned on real images**; the notebook warns and falls back to exact duplicates if it builds large groups. |
| Module 2 binary mode, class-weight ablation, `BACKBONE = "resnet50"` | Options exist in code but were not run. |
| Re-run of the pretrained-candidate audit inside the notebook | Optional cell (`RUN_CANDIDATE_AUDIT`, about 120 MB); the audit was done once by Kiro during the build and recorded. |
| Grad-CAM (optional in the proposal), PyTorch / RETFound, Module 3 (glucose forecasting) | Not implemented; Module 3 was outside the request. |
| Verification of the Pima mirror and of APTOS licence terms | Not checked. |

The Module 2 code was **smoke-tested only**: a 2-epoch run on small synthetic fundus-like images (planted exact and near duplicates, a label conflict, dark and blurry images) executed all 24 code cells without errors. That test also exposed and fixed a real flaw in the first near-duplicate method. Nothing from the synthetic run is reported as a result.

## 6. Missing inputs and decisions

1. **Student sections.** Each notebook has `[STUDENT TO COMPLETE]` fields: contribution (sections / functions) and the student's own AI-use statement. Kiro's part is declared in the notebooks (the whole draft). Module 1: Muhammad Shahzaib Mukhtar, SP24-BSAI-037. Module 2: Abdul Mateen Riaz, SP24-BAI-001. The roll-number formats differ ("BSAI" vs "BAI"); confirm both.
2. **Module 2 run.** Kaggle credentials or a local copy of APTOS, acceptance of the competition rules, confirmation that academic use is permitted, and a GPU (or reduced settings).
3. **Module 2 analysis.** Section 21 must be written from the student's own executed outputs, including at least two evidence-based improvements for Milestone 2.
4. **Pretrained-model bonus.** Decide whether to pursue RETFound, which needs a PyTorch decision and a gated-access request. Otherwise the transfer model stays an ImageNet fallback.
5. **Review of Module 1 text.** Both students should be able to explain the Module 1 results and analysis (notebook sections 9-12).
6. **Repository.** `main` has no commits, so no pull request could be opened. Decide how `milestone-1` should be merged.
7. **Verification.** Optionally check the Pima mirror against the original and rerun the Module 1 notebook on your machine to confirm the numbers.
