# Module 1: Diabetes prediction from tabular clinical data

Educational screening-support project. **Not clinically validated; not for diagnosis.**

## Run
```bash
cd module1_tabular
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab diabetes_module1.ipynb                    # Run All (about 2-3 minutes on CPU)
```
Tested here with Python 3.11.15, TensorFlow 2.22.0 (CPU), scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.4.6.

## Data
`data/pima-indians-diabetes.data.csv` (768 rows, header-less, 9 columns), SHA-256
`6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af`.
- Mirror used: https://github.com/jbrownlee/Datasets/blob/master/pima-indians-diabetes.data.csv (not verified against the original)
- Original: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database (Kaggle login required)
- Use another copy via the `PIMA_CSV` environment variable.

## Files
- `diabetes_module1.ipynb`: executed notebook (outputs preserved)
- `results/`: `classification_test_metrics.csv`, `classification_validation_metrics.csv`, `regression_metrics.csv`, `model_configs.json`
- Student: Muhammad Shahzaib Mukhtar (SP24-BSAI-037). His contribution and AI-use declaration are placeholders in the first notebook cells, **to be completed by the student**.
