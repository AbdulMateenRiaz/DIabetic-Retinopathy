# Module 2: Diabetic retinopathy grading from retinal images

Educational screening-support project. **Not clinically validated; not for diagnosis.**

**Status:** the notebook contains the data pipeline (sections 1-11), five models (sections 12-17: MLP on flattened images, custom CNN, LeNet-5 style, VGG-style, MobileNetV2 transfer learning), evaluation (18-20) and an unfilled Milestone 1 analysis worksheet (21).
It is committed **without outputs**. No model has been trained on APTOS by Kiro and there are no APTOS results; the code was only smoke-tested with 2-epoch runs on synthetic images.

**Pretrained weights:** no suitable retinal/DR-pretrained Keras backbone with verifiable provenance was found (search record in section 16). The transfer model uses **ImageNet** weights (fallback), which **does not qualify for the pretrained-model bonus**.


## Data (not included in this repo)
APTOS 2019 Blindness Detection (Kaggle): https://www.kaggle.com/c/aptos2019-blindness-detection
- Join the competition and accept its rules (<https://www.kaggle.com/c/aptos2019-blindness-detection/rules>). Confirm that academic use is permitted; this has not been verified here.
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
The notebook is committed **without outputs**: it must be run on the real data to produce submission outputs.

## Compute
The data pipeline runs on CPU (first pass cached in `results/image_index.csv`). Training all five models on the full 3.6k images is slow on CPU; a GPU is recommended. For a smaller run lower `IMG_SIZE`, `MAX_IMAGES` or the epoch settings in section 12, or run only some models with `DR_RUN_MODELS`. Best weights are saved to `results/models/` (git-ignored).

## Files
- `dr_module2.ipynb`: data pipeline notebook
- Student: Abdul Mateen Riaz (SP24-BAI-001). His contribution and AI-use declaration are placeholders in the first cells, **to be completed by the student**.
