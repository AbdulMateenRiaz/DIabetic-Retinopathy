# Module 2: Diabetic retinopathy grading from retinal images

Educational screening-support project. **Not clinically validated; not for diagnosis.**

**Status:** executed by the student on the real APTOS 2019 data (MacBook Pro M1 Pro, CPU only, Python 3.12.7, TensorFlow 2.22.0). The notebook is committed **with outputs preserved**, including the analysis (section 21) and the contribution and AI-use declaration. Kiro wrote the code and drafted the analysis from the student's screenshots; Kiro did not run APTOS itself.
Sections: data pipeline (1-11), five models (12-17: MLP on flattened images, custom CNN, LeNet-5 style, VGG-style, MobileNetV2 transfer learning), evaluation (18-20), analysis (21).

**Results (test set, 524 images, seed 42, one split, reduced epochs):**

| Model | Accuracy | Quadratic kappa | Macro F1 |
|---|---|---|---|
| Majority class (always No DR) | 0.492 | 0.000 | - |
| MLP | 0.466 | 0.496 | 0.295 |
| Custom CNN | 0.592 | 0.574 | 0.374 |
| LeNet-5 style | 0.666 | 0.617 | 0.372 |
| VGG-style | 0.492 | 0.000 | 0.132 |
| MobileNetV2 transfer (ImageNet) | 0.752 | 0.826 | 0.594 |

- The VGG-style model **failed to train** (loss stuck at 1.609 = ln 5, predicts only "No DR"); cause not tested. Its result is not evidence about the VGG design.
- An earlier transfer-only run with the same settings and seed gave accuracy 0.779 and kappa 0.855, so runs differ by about 0.03 kappa even with a fixed seed. Its files are only on the student's computer.
- Settings used, reduced for time: `EPOCHS_SCRATCH` 15 (default 25), `EPOCHS_HEAD` 6 and `EPOCHS_FINETUNE` 6 (default 12 each), `NEAR_DUP_MAX_HAMMING` 4 (10 grouped 214 images, so it was lowered by eye). Full tables, missed-case counts and the data audit are in `REPORT.md` section 4.
- Not clinically validated; the model still misses real disease cases (for example 23 of 213 referable cases for the transfer model).

**Pretrained weights:** no suitable retinal/DR-pretrained Keras backbone with verifiable provenance was found (search record in section 16). The transfer model uses **ImageNet** weights (fallback), which **does not qualify for the pretrained-model bonus**.


## Data (not included in this repo)
APTOS 2019 Blindness Detection (Kaggle): https://www.kaggle.com/c/aptos2019-blindness-detection
- Join the competition and accept its rules (<https://www.kaggle.com/c/aptos2019-blindness-detection/rules>). Confirm that academic use is permitted; this has not been verified here.
- **Do not share the APTOS data or images publicly**: the competition rules do not allow sharing outside teams, and the images are git-ignored.
- Put `train.csv` and `train_images/` in `module2_retina/data/aptos2019/` (or set `DR_DATA_DIR`), or set `DOWNLOAD = True` in the notebook with Kaggle API credentials in `~/.kaggle/kaggle.json`. Never commit credentials.
- The competition `test.csv` is unlabelled, so the notebook splits `train.csv` itself (about 71 / 14 / 14, stratified, duplicate-grouped).

## Run
```bash
cd module2_retina
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab dr_module2.ipynb
```
Optional environment variables: `DR_DATA_DIR`, `DR_RESULTS_DIR`, `DR_MAX_IMAGES` (stratified subsample for a small CPU run), `DR_RUN_MODELS` (e.g. `transfer` or `mlp,custom_cnn`), `DR_QUICK=1` (2-epoch smoke test only, not for results).
The committed notebook already contains the outputs of the student's run. The `results/` folder of that run is not in the repo.

**Mac notes:** use Python 3.12. If the ImageNet weight download fails with an SSL certificate error, run the python.org `Install Certificates.command` or set `SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")`. Use `caffeinate -i jupyter lab dr_module2.ipynb` to stop the Mac sleeping. On the M1 Pro CPU the transfer model took about 20 s per epoch (phase 1) and 21-26 s (phase 2); all five models took roughly 1-2 hours.

## Compute
The data pipeline runs on CPU (first pass cached in `results/image_index.csv`). Training all five models on the full 3.6k images is slow on CPU (about 1-2 hours on an M1 Pro with the reduced epochs); a GPU is recommended. For a smaller run lower `IMG_SIZE`, `MAX_IMAGES` or the epoch settings in section 12, or run only some models with `DR_RUN_MODELS`. Best weights are saved to `results/models/` (git-ignored).

## Files
- `dr_module2.ipynb`: data pipeline notebook
- Student: Abdul Mateen Riaz (SP24-BSAI-001). The notebook still shows SP24-BAI-001 in two places; the student will correct it.
