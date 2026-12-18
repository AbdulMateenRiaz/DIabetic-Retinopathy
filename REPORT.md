# Project Report: Modules 1 and 2

**Project:** Deep Learning for Diabetic Retinopathy Screening Support (ANN and DL, supervisor Dr. Aksam Iftikhar)
**Branch:** `milestone-1`

> Educational screening-support project. **Not clinically validated and not suitable for diagnosis.**

**Status in one paragraph.** Module 1 (Pima tabular data) was built and executed by Kiro; its results below are real outputs of that run. Module 2 (APTOS retinal images) was built by Kiro and then **run by the student** on a MacBook Pro M1 Pro (CPU only, Python 3.12.7, TensorFlow 2.22.0). Kiro did not run APTOS itself. The executed notebook, with outputs and the student's analysis (section 21), is committed (`f3bebc2`). The Module 2 numbers in section 4 are read from that notebook's outputs. The best model, MobileNetV2 with ImageNet weights, reached test quadratic weighted kappa 0.826; the VGG-style model failed to train. Section 5 lists what was not run.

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
| `module2_retina/dr_module2.ipynb` | Module 2 notebook, **executed on real APTOS data, outputs preserved** (6.9 MB), including the student's analysis (section 21), contribution and AI-use declaration. Sections 1-11 data pipeline; 12-17 five models and the pretrained-weight search; 18-20 evaluation and diagnostics. |
| `module2_retina/requirements.txt`, `README.md` | Libraries, data setup, run steps, environment variables, results summary. |

Not committed: Module 2 `results/` (not in the repo), the student's local backups such as `dr_module2_transfer_only.ipynb`, the APTOS data (git-ignored; the competition rules do not allow sharing it outside teams), the build scripts and the synthetic data used for Kiro's smoke test.

No `Outputs.docx` was produced, because the submission is notebooks with preserved outputs.

## 2. Run instructions

**Module 1** (about 2-3 minutes, CPU only):
```bash
cd module1_tabular
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab diabetes_module1.ipynb                       # Run All
```
Another data copy: set `PIMA_CSV`.

**Module 2** (needs the APTOS data; a GPU is recommended, but the student's run was CPU only):
```bash
cd module2_retina
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 1. Join the competition and accept its rules, then EITHER unzip train.csv and train_images/ into data/aptos2019/
#    OR set DOWNLOAD = True in the notebook with Kaggle credentials in ~/.kaggle/kaggle.json
jupyter lab dr_module2.ipynb                             # Run All
```
Optional environment variables: `DR_DATA_DIR`, `DR_RESULTS_DIR`, `DR_MAX_IMAGES` (stratified subsample), `DR_RUN_MODELS` (for example `transfer`), `DR_QUICK=1` (2-epoch smoke test, **not** for results). Use `LABEL_MODE = "binary"` only if time requires it (mapping: 0 -> no DR, 1-4 -> DR).

**Notes from the Mac run (Apple M1 Pro, CPU):**
- Use Python 3.12 (the run used 3.12.7 with TensorFlow 2.22.0).
- If the ImageNet weight download fails with an SSL certificate error, run the python.org `Install Certificates.command`, or set `SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")` before starting Jupyter.
- `DR_RUN_MODELS` selects which models to train (for example `transfer`).
- Use `caffeinate -i jupyter lab dr_module2.ipynb` so the Mac does not sleep during training.
- Timing: about 20 s per epoch for the transfer model in phase 1 and about 21-26 s per epoch in phase 2. All five models took roughly 1-2 hours with the reduced epochs below.

## 3. Data and pretrained-weight sources actually used

| Item | Source | Notes |
|---|---|---|
| Pima Indians Diabetes | Mirror used: <https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.data.csv>. Original: <https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database> | SHA-256 of the file used: `6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af`. **Mirror not verified against the original.** Column order assumed from the dataset documentation. |
| APTOS 2019 | <https://www.kaggle.com/c/aptos2019-blindness-detection> (rules: `/rules`, data: `/data`) | Used by the student on their own machine; **not run by Kiro and not in the repo.** Academic-use permission **not verified**. Only `train.csv` (3,662 labelled images) is labelled; the notebook splits it itself. |
| Module 2 pretrained weights | **ImageNet** weights via `tf.keras.applications.MobileNetV2` (file `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5` from the Keras applications storage; SHA-256 `f8aff69536bd77a692c594f559c798c19bf7f3f36668fc9fa00b21c6aab4797c` recorded in the student's run) | **Fallback. It does not qualify for the pretrained-model bonus.** Evidence: the model's first conv kernel equals the downloaded file's `Conv1/Conv1/kernel:0` exactly; backbone has 2,257,984 parameters. The notebook prints this evidence when run. |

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

### Module 2 (executed by the student on APTOS; seed 42; one split)
All numbers below are read from the executed notebook `module2_retina/dr_module2.ipynb`. Kiro did not run APTOS; the student ran it and Kiro drafted the analysis text from the student's screenshots.

**Data audit.** `train.csv`: 3,662 labelled images, no missing values or invalid labels. Class counts: No DR 1805, Mild 370, Moderate 999, Severe 193, Proliferative DR 295 (imbalance ratio 9.4). 17 distinct image sizes (474 px wide up to 4288x2848); the most common are 1050x1050 (974), 2416x1736 (638) and 2588x1958 (533). All images are RGB. Median brightness, contrast and sharpness differ between No DR and the DR grades (brightness 84.7 vs 74.7-78.3; contrast 17.1 vs 12.0-13.8; blur as Laplacian variance 34.1 vs 23.1-24.8). This could be a shortcut for the models; it was **not tested**. The lowest 5% were flagged: 184 blurry, 184 dark, 0 small-retina; no image was removed.

**Duplicates and split.** 123 exact-duplicate groups (same MD5). With `NEAR_DUP_MAX_HAMMING = 10` (of 256 bits) the near-duplicate method built a 214-image group (limit 20), so near-duplicate grouping switched itself off. The student changed the threshold to 4: grouping on, largest group 5, 144 duplicate groups covering 301 images (8.2%), 37 groups with conflicting labels (for example one eye labelled 4, 3 and 2). Some distance-4 pairs looked like different photos (false matches, harmless for leakage). The threshold was tuned by eye only. There are no patient IDs, so some leakage risk remains. Split, stratified by grade and duplicate-grouped: train 2,615 / validation 523 / test 524, class proportions matching; the leakage checks passed. Test set: 258 No DR, 53 Mild, 143 Moderate, 28 Severe, 42 Proliferative.

**Settings actually used (reduced for time).** `EPOCHS_SCRATCH` 15 (default 25); `EPOCHS_HEAD` 6 and `EPOCHS_FINETUNE` 6 (default 12 each); early stopping patience 5; batch size 32; class weights on; seed 42; `NEAR_DUP_MAX_HAMMING` 4; image size 64 (MLP), 128 (CNNs), 224 (transfer). Learning rate 1e-3 (scratch models and transfer head), 1e-5 (fine-tuning), with ReduceLROnPlateau. Loss: sparse categorical cross-entropy; optimiser Adam; softmax output. Other defaults (augmentation, architectures) are as in section 12 of the notebook.

| Model | Input | Parameters | Epochs run / best epoch (0-based) | Best val loss | Val QWK (accuracy) |
|---|---|---|---|---|---|
| MLP on flattened pixels | 64x64x3 | 3,179,525 | 13 / 7 | 1.020 | 0.490 (0.463) |
| Custom CNN | 128x128x3 | 250,469 | 15 / 13 | 0.879 | 0.609 (0.597) |
| LeNet-5 style | 128x128x3 | 1,628,301 | 14 / 8 | 0.930 | 0.632 (0.646) |
| VGG-style (small) | 128x128x3 | 8,677,157 | 7 / 1 | 1.604 | 0.000 (0.493) |
| MobileNetV2 transfer (ImageNet) | 224x224x3 | 2,422,597 | phase 1: 6 / 5; phase 2: 6 / 1 | 0.635 (phase 1), 0.646 (phase 2) | 0.848 (0.759) |

Transfer model: backbone 154 layers, 2,257,984 parameters; head GAP, Dropout 0.3, Dense 128 ReLU, Dropout 0.2, Dense 5 softmax. Phase 1 (backbone frozen) trains 164,613 of 2,422,597 parameters. Phase 2 sets the last 30 backbone layers trainable (10 weighted layers unfrozen, 94 weighted layers frozen, all BatchNorm frozen): 1,510,720 of the backbone's 2,257,984 parameters, and 1,675,333 of 2,422,597 in the whole model.

**Test results (524 images; five-model run).**

| Model | Accuracy | QWK | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| Majority class (always No DR) | 0.492 | 0.000 | - | - | - |
| MLP | 0.466 | 0.496 | 0.331 | 0.387 | 0.295 |
| Custom CNN | 0.592 | 0.574 | 0.452 | 0.453 | 0.374 |
| LeNet-5 style | 0.666 | 0.617 | 0.401 | 0.414 | 0.372 |
| VGG-style | 0.492 | 0.000 | 0.098 | 0.200 | 0.132 |
| **MobileNetV2 transfer** | **0.752** | **0.826** | **0.590** | **0.619** | **0.594** |

**Missed cases on test** (truly diseased images the model called a lower group; groups: any DR = grade 1 or higher, 266 images; referable = grade 2 or higher, 213; severe or worse = grade 3 or higher, 70) and false alarms (healthy or lower-grade images flagged):

| Model | Missed any DR / 266 | Missed referable / 213 | Missed severe+ / 70 | False alarms (any / referable / severe+) |
|---|---|---|---|---|
| MLP | 14 | 68 | 21 | 60 / 83 / 179 |
| Custom CNN | 42 | 128 | 37 | 11 / 18 / 57 |
| LeNet-5 style | 30 | 26 | 36 | 17 / 66 / 69 |
| VGG-style | 266 | 213 | 70 | 0 / 0 / 0 |
| MobileNetV2 transfer | 9 | 23 | 17 | 11 / 31 / 48 |

**Transfer model per class (test).**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No DR | 0.965 | 0.957 | 0.961 | 258 |
| Mild | 0.532 | 0.472 | 0.500 | 53 |
| Moderate | 0.708 | 0.594 | 0.646 | 143 |
| Severe | 0.296 | 0.571 | 0.390 | 28 |
| Proliferative | 0.447 | 0.500 | 0.472 | 42 |

Confusion matrix (rows = true grade, columns = predicted grade, order No DR, Mild, Moderate, Severe, Proliferative): No DR [247, 5, 4, 2, 0]; Mild [3, 25, 20, 1, 4]; Moderate [4, 13, 85, 24, 17]; Severe [1, 0, 6, 16, 5]; Proliferative [1, 4, 5, 11, 21].

**The VGG-style model failed to train.** Its loss stayed at 1.609 (= ln 5, the loss of a uniform guess over 5 classes), training accuracy was 0.11, and it predicted only "No DR". Its test accuracy of 0.492 equals the majority-class baseline, and QWK is 0.000. This is a failed training run, not a result about the VGG design. The cause was **not tested**; a learning rate that is too high for a network without normalisation is the probable reason.

**Other diagnostics.**
- The scratch models are under-trained: final training accuracy 0.45 (MLP), 0.56 (custom CNN), 0.59 (LeNet); the custom CNN's best epoch was 13 of 15, so more epochs would probably help. Validation accuracy fluctuated between epochs (spread 0.17 custom CNN, 0.11 LeNet, 0.05 transfer).
- Transfer model: final training accuracy 0.761, validation accuracy 0.750; validation loss rose by 0.052 after the best epoch. Fine-tuning (phase 2) did not improve validation loss in this run (0.635 to 0.646).
- Transfer has the highest accuracy, QWK and macro scores and the fewest missed cases at all three levels. Low missed counts can come from over-flagging: the MLP misses 21 severe+ cases but raises 179 false alarms at that level.
- Weakest classes of the transfer model: Severe (precision 0.296) and Proliferative (recall 0.500). Moderate is often confused with Severe and Proliferative.

**Run-to-run variation.** An earlier transfer-only run (same settings and seed 42, other models not trained in that session) gave test accuracy 0.779 and QWK 0.855 (missed: any DR 8/266, referable 34/213, severe+ 19/70). The five-model run above gave 0.752 and 0.826 (9/266, 23/213, 17/70). In the transfer-only run fine-tuning improved validation loss (0.660 to 0.621); in the five-model run it did not. So a fixed seed does not give identical runs, and the QWK difference of about 0.03 is a rough measure of that noise. The five-model run is the one in the committed notebook and is the main result. The transfer-only run's files exist only on the student's computer, not in the repo.

**What the results support, and what they do not.** The ImageNet-pretrained transfer model is clearly better than the models trained from scratch under these (reduced) settings. The result comes from one split, one seed and shortened training, and it is an educational result: the model is not clinically validated and makes no diagnosis. The missed counts show that it still misses real disease (for example 23 of 213 referable cases).

## 5. What could not be run, and why

| Not done | Reason |
|---|---|
| GPU training, ordinal-loss or other further experiments | Only a CPU run was available, and epochs were reduced for time. |
| Reliable training of the VGG-style model | The run failed (loss stuck at ln 5). The cause was not tested, and no repeat with another learning rate or normalisation was run. |
| Binary mode, class-weight ablation, `BACKBONE = "resnet50"` | Options exist in code but were not run. |
| Grad-CAM (optional in the proposal), PyTorch / RETFound, Module 3 (glucose forecasting) | Not implemented; Module 3 was outside the request. |
| Several seeds or splits, confidence intervals | One split and one seed per model; run-to-run variation is known from only one extra transfer run (QWK about 0.03 apart). |
| Tuning of the near-duplicate threshold | Set to 4 by looking at the groups; not validated. No patient IDs exist, so leakage cannot be excluded. |
| Full epoch budget | Epochs were reduced (15 scratch, 6 + 6 transfer) for time. |
| Shortcut test for brightness, contrast and sharpness differences between grades | Observed in the audit, not tested. |
| Verification of the Pima mirror and of APTOS licence terms | Not checked. |
| Re-run of the pretrained-candidate audit inside the notebook | Optional cell (`RUN_CANDIDATE_AUDIT`, about 120 MB); the audit was done once by Kiro during the build and recorded. |
| Kiro running APTOS | Kiro had no APTOS data or Kaggle credentials. The student ran the notebook. |

## 6. Missing inputs and decisions

1. **Module 1 student sections.** The contribution and AI-use fields in the Module 1 notebook (Muhammad Shahzaib Mukhtar, SP24-BSAI-037) are still `[STUDENT TO COMPLETE]` placeholders. He must write his own true statement.
2. **Module 2 roll number.** The Module 2 notebook still says SP24-BAI-001 in two places (the table row and the declaration line). The correct number is **SP24-BSAI-001** (Abdul Mateen Riaz); the student will fix it in Jupyter. The `[CHECK` placeholders in Module 2 are now filled.
3. **Module 2 analysis.** The student must check the analysis text in section 21 against the notebook outputs, since it was drafted from screenshots.
4. **Pretrained-model bonus.** Decide whether to pursue RETFound, which needs a PyTorch decision and a gated-access request. Otherwise the transfer model stays an ImageNet fallback.
5. **Review of Module 1 text.** Both students should be able to explain the Module 1 results and analysis (notebook sections 9-12).
6. **Repository.** `main` has no commits, so no pull request could be opened. Decide the merge strategy for `milestone-1`.
7. **Verification.** Optionally check the Pima mirror against the original and rerun the Module 1 notebook on your machine to confirm the numbers.

---

## 7. Milestone 2 (Module 2 improvements and final evaluation)

Notebook: `module2_retina/dr_module2_milestone2.ipynb` (run on Kaggle with a GPU; Milestone 1 notebook unchanged as the reference). Code written with Kiro; the students ran the experiments. Full tables, configurations (saved per experiment as JSON), analysis and limitations are in sections 6 to 15 of the notebook.

**Protocol.** The Milestone 1 split (2,615 / 523 / 524) was rebuilt with the Milestone 1 code and checked against the sizes, the test class counts (258 / 53 / 143 / 28 / 42) and the duplicate statistics (144 groups, 301 images, 37 conflicts). It needs scikit-learn 1.8 or newer: versions 1.5 to 1.7 give 2,619 / 528 / 515. Seeds 42, 43, 44; selection on validation only; decision bar for an improvement = previous mean QWK + 0.01.

| Experiment | Validation QWK | Accuracy | Macro F1 | Missed referable (of 212) |
|---|---|---|---|---|
| B0 baseline (3 seeds) | 0.852 | 0.719 | 0.552 | 33.0 |
| E1c all layers unfrozen + cosine schedule | 0.884 | 0.765 | 0.621 | 37.0 |
| E2 ordinal head | 0.897 | 0.786 | 0.640 | 32.3 |
| E3 EfficientNetB0 | 0.894 | 0.799 | 0.666 | 34.0 |
| E4 ensemble (E2+E3 pairs) | 0.908 | 0.808 | 0.668 | 28.0 |

E1a and E1b (seed 42): QWK 0.848 and 0.852 (neutral). E3 did not clear the bar (0.907). E4 cleared its bar by 0.001. A first E3 run gave QWK 0.899 against 0.894 in the retrained run (GPU variation).

**Final model:** six-model ensemble (E2 and E3, seeds 42 to 44), fixed on validation before the test set was used. **Test (524 images):** accuracy 0.824, QWK 0.910 (95% interval 0.878 to 0.936), macro F1 0.698; Milestone 1 (single run): 0.752, 0.826, 0.594. Missed any DR 3/266 (M1: 9), severe+ 11/70 (17), referable 29/213 (23); false alarms any/referable/severe+ 6/12/19 (11/31/48). 432 of 524 predictions are correct, 81 are one grade off, 11 are two or more grades off. Per class (precision/recall): No DR 0.988/0.977, Mild 0.548/0.755, Moderate 0.839/0.692, Severe 0.407/0.786, Proliferative 0.792/0.452.

**Grad-CAM** (ensemble, validation and test examples): plausible on some images, but several maps sit on the retina border or bright reflections; qualitative only.

**Not done / limits.** One split, 3 seeds; Milestone 1 comparison is a single run; shortcut test (brightness/contrast) not run; label noise and missing patient IDs; ImageNet weights only; not clinically validated.

**Open items for the submission.** Each student completes the personal contribution and AI-use declaration in the notebook; one full top-to-bottom run with outputs kept; each student submits `<roll_no>.zip`.
