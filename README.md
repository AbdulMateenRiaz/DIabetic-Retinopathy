# Diabetes and Diabetic Retinopathy: Deep Learning Course Project

Two notebooks that predict diabetes from clinical measurements (Module 1) and grade diabetic retinopathy from retina photographs (Module 2). Course: Artificial Neural Networks and Deep Learning.

> **Educational project. Not clinically validated and not for diagnosis or any medical decision.**

| Part | Status |
|---|---|
| Module 1: tabular diabetes prediction | Done and executed |
| Module 2: retina image grading | Done and executed on real APTOS data |
| Module 3: glucose forecasting | Planned, not started |
| Demo app from the proposal | Planned, not started |

All numbers below are **validation** numbers. The test set is reserved for Milestone 2.

## Project at a glance

```mermaid
flowchart LR
    A["Pima tabular data"] --> M1["Module 1: tabular models"]
    M1 --> M1a["Linear regression for BMI"]
    M1 --> M1b["Logistic regression"]
    M1 --> M1c["MLP with manual backprop"]
    M1 --> M1d["scikit-learn and Keras MLPs"]
    B["APTOS retina images"] --> P["Preprocessing: crop, resize, duplicate-grouped split, augmentation"]
    P --> M2["Module 2: five image models"]
    M2 --> M2a["MLP"]
    M2 --> M2b["Custom CNN"]
    M2 --> M2c["LeNet-style"]
    M2 --> M2d["VGG-style"]
    M2 --> M2e["MobileNetV2 transfer"]
    M3["Module 3: glucose forecasting, planned"]
    D["Demo app, planned"]
    M1 -.-> M3
    M2 -.-> D
    M3 -.-> D
    style M3 stroke-dasharray: 5 5
    style D stroke-dasharray: 5 5
```

## Module 1: Tabular diabetes prediction

- **Data:** Pima Indians Diabetes, 768 records, 8 features, 34.9% positive.
- **Cleaning:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing values.
- **Split:** 536 train / 116 validation / 116 test. Preprocessing is fitted on the training part only.
- **Models:** linear regression (BMI) and logistic regression written from scratch with gradient descent, an MLP with manual backpropagation, and scikit-learn and Keras MLPs.

![Grouped bars of validation recall and precision for four classifiers at threshold 0.5 and at a validation-tuned threshold](docs/images/module1_validation_metrics.png)

*Lowering the decision threshold from 0.5 to about 0.25 to 0.28 raises validation recall to 0.85 for every model and lowers precision (logistic regression: 0.71 to 0.59, false alarms 10 to 24).*

![Train and validation log-loss curves for logistic regression, MLP scratch, MLP sklearn and MLP Keras](docs/images/module1_learning_curves.png)

*Train vs validation loss. The MLPs reach their best validation loss after 2 to 5 epochs and then overfit.*

| Model | Validation ROC-AUC | Best validation log-loss |
|---|---|---|
| Logistic regression | 0.837 | 0.4831 |
| MLP scratch | 0.851 | 0.4516 |
| MLP sklearn | 0.846 | 0.4639 |
| MLP Keras | 0.852 | 0.4610 |

**Findings**
- The MLPs score slightly better than logistic regression, but their numbers are the best of 16 to 32 trials, so they are optimistic.
- Early stopping is essential: the MLPs overfit after about 3 to 6 epochs.
- The manual-backprop MLP passes a numerical gradient check (max relative error 1.5e-8 with tanh, 1.9e-7 with ReLU).
- BMI regression from scratch matches scikit-learn.

## Module 2: Diabetic retinopathy grading

- **Data:** APTOS 2019 training set, 3,662 images, 5 grades (0 to 4). The images are not in this repository.
- **Pipeline:** 17 different image sizes. 144 duplicate groups cover 301 images, and 37 of those groups have conflicting labels. Split 2,615 / 523 / 524, stratified and duplicate-grouped. Augmentation is applied to training images only.

![Bar chart of image counts per DR grade: No DR 1805, Mild 370, Moderate 999, Severe 193, Proliferative 295](docs/images/module2_class_distribution.png)

*Class distribution of the full training file. Half of the images are "No DR".*

```mermaid
flowchart TB
    I["Input 224x224x3, scaled to -1 to 1"] --> BB["MobileNetV2 backbone, ImageNet weights, 154 layers, 2,257,984 params"]
    BB --> G["GlobalAveragePooling2D, 1280"]
    G --> D1["Dropout 0.3"]
    D1 --> F["Dense 128, ReLU"]
    F --> D2["Dropout 0.2"]
    D2 --> O["Dense 5, softmax"]
    N1["Phase 1: backbone frozen, head trains, 164,613 trainable params"] -.-> BB
    N2["Phase 2: last 30 layers unfrozen, BatchNorm frozen, 1,675,333 of 2,422,597 trainable"] -.-> BB
```

![Bar chart of validation accuracy and quadratic weighted kappa for the five Module 2 models](docs/images/module2_model_comparison.png)

*Validation accuracy and quadratic weighted kappa (QWK). The dashed line is the accuracy of always predicting "No DR".*

![Transfer model loss and accuracy per epoch with a dotted line between the two training phases](docs/images/module2_transfer_learning_curves.png)

*MobileNetV2 transfer model: loss and accuracy, blue is train and orange is validation. The dotted line marks the start of phase 2.*

**Findings**
- The transfer model is clearly best: accuracy 0.759, QWK 0.848, macro recall 0.604. Any-DR recall is 0.966. Referable-DR recall is 0.920 (17 of 212 missed).
- The VGG-style model did not learn: its loss stayed at ln 5 = 1.609. The cause was not verified.
- The models trained from scratch are under-trained (reduced epochs, CPU only).
- Runs vary by about 0.03 to 0.04 in validation loss. An earlier identical run had best validation losses 0.660 and 0.621, against 0.635 and 0.646.
- Label noise matters: 37 duplicate groups carry conflicting labels.

## Run it yourself

**Module 1** (about 3 minutes on CPU):
```bash
cd module1_tabular
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab diabetes_module1.ipynb   # Run All
```

**Module 2** needs the APTOS data from Kaggle. Join the competition and accept its rules first, and do not redistribute the data. Use Python 3.12.
```bash
cd module2_retina
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
DR_RUN_MODELS=transfer jupyter lab dr_module2.ipynb   # main model only
```
On a Mac, if the ImageNet download fails with an SSL error, run python.org's `Install Certificates.command`. Details: [module1_tabular/README.md](module1_tabular/README.md) and [module2_retina/README.md](module2_retina/README.md).

## Repository structure

```text
.
├── README.md
├── docs/images/            charts used in this README
├── REPORT.md
├── module1_tabular/        notebook, data, results, requirements, README
└── module2_retina/         notebook, requirements, README (APTOS data not included)
```

## Data and sources

- **Pima Indians Diabetes:** [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). The copy in this repo comes from the [jbrownlee mirror](https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.data.csv) and was not verified against the original.
- **APTOS 2019 Blindness Detection:** [Kaggle competition](https://www.kaggle.com/c/aptos2019-blindness-detection). The data is not in this repo and must not be redistributed. The student accepted the competition rules. Terms for academic use were not verified. No fundus photographs appear in this README.
- **ImageNet weights** via `keras.applications` MobileNetV2. No retinal pretrained model was found, so ImageNet is a fallback and this does not qualify for the pretrained-model bonus.

## Limitations

- One random seed and one split per experiment.
- Reduced epochs and CPU-only training.
- The VGG-style model failed to train and is not evidence about the VGG design.
- APTOS has no patient IDs, so images of one patient may sit in different splits. The near-duplicate threshold was not tuned.
- The Pima mirror and the data licences are unverified.
- Module 1 MLP results are the best of many trials.

## Next steps (Milestone 2 proposals, not implemented)

- Gradual unfreezing and a learning-rate schedule for the transfer model.
- An ordinal head or loss for the 5 ordered grades.
- Higher image resolution and tuned augmentation.
- Label cleaning for the conflicting duplicates.
- Repeated seeds or cross-validation for Module 1.

## Team and AI use

Abdul Mateen Riaz (SP24-BSAI-001) and Muhammad Shahzaib Mukhtar (SP24-BSAI-037). Supervisor: Dr. Aksam Iftikhar. Course: ANN and DL.

Both notebooks were built with the Kiro AI coding assistant. Module 1 was built and executed by Kiro under the direction of Abdul Mateen Riaz, and Shahzaib is the presenter of Module 1. Module 2 was built with Kiro and run by Abdul Mateen Riaz on real APTOS data on his own MacBook Pro (M1 Pro, CPU). Each notebook starts with its own contribution and AI-use declaration.

> **Educational project. Not clinically validated and not for diagnosis or any medical decision.**
