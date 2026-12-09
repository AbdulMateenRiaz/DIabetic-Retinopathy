# Module 2: Diabetic retinopathy grading from retinal images

Educational screening-support project. **Not clinically validated; not for diagnosis.**

**Status (step 3 of the build): data pipeline only.** The model sections (MLP baseline, custom CNN, VGG-style CNN,
transfer learning, evaluation) are not written yet. No model has been trained and there are no results.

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
Optional environment variables: `DR_DATA_DIR`, `DR_RESULTS_DIR`, `DR_MAX_IMAGES` (stratified subsample for a small CPU run).
The notebook is committed **without outputs**: it must be run on the real data to produce submission outputs.

## Compute
The pipeline runs on CPU. The first pass over all images is cached in `results/image_index.csv`. A GPU is only needed for later model training.

## Files
- `dr_module2.ipynb`: data pipeline notebook
- Student: Abdul Mateen Riaz (SP24-BAI-001). His contribution and AI-use declaration are placeholders in the first cells, **to be completed by the student**.
