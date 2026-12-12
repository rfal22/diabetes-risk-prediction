# diabetes-risk-prediction
CPCS 433 course project: Diabetes risk prediction using Logistic Regression and XGBoost on the CDC Diabetes Health Indicators dataset.

## Data Preparation
Notebook: `notebooks/data_preparation.ipynb`

### What it does
- Downloads the CDC Diabetes Health Indicators dataset from the UCI repository (ID 891) using `ucimlrepo`.
- Checks for missing values (none found) and removes 24,206 duplicate rows (253,680 → 229,474 records).
- Splits the data into training, validation, and test sets (70/15/15), stratified, with seed 42.

### How to run
1. Open the notebook in Google Colab (internet is required to download the dataset).
2. Run all cells in order.

### Outputs
- `data/train.csv`, `data/validation.csv`, `data/test.csv`: shared splits used by both models.
- `figures/class_distribution.png`: class distribution after removing duplicates.

## Logistic Regression

### Requirements
- Google Colab (Python 3, CPU)
- Scikit-learn 1.6.1, imbalanced-learn 0.14.2, Pandas, NumPy, Matplotlib, Joblib

### Training
Notebook: `notebooks/logistic_regression/training/logistic_regression_training.ipynb`

- Standardizes the features with `StandardScaler` fitted on the training set only.
- Compares no balancing, class weights, and SMOTE (training set only) on the validation set.
- Tunes `C` over {0.001, 0.01, 0.1, 1, 10, 100} with stratified 5-fold CV (metric: Average Precision).
- Trains the final model (`C = 0.001`, class weights).

How to run: open the notebook in Colab, run all cells, and upload `train.csv` and `validation.csv` from `data/` when prompted.

Outputs (saved in `notebooks/logistic_regression/training/`): `models/` (trained model, fitted scaler, training settings), `results/` (imbalance comparison, tuning results), and `figures/logistic_regression_tuning_C.png`.

### Evaluation
Notebook: `notebooks/logistic_regression/evaluation/logistic_regression_evaluation.ipynb`

- Loads the saved model and scaler without retraining.
- Selects the decision threshold by maximizing F1 on the validation set only (0.6164).
- Evaluates the model once on the test set (threshold 0.50 is also reported as a reference).
- Interprets the coefficients as odds ratios and analyzes the missed diabetic cases.

How to run: open the notebook in Colab, run all cells, and upload these five files when prompted: `validation.csv` and `test.csv` (from `data/`), and `logistic_regression_model.joblib`, `logistic_regression_scaler.joblib`, and `logistic_regression_training_settings.csv` (from `training/models/`).

Outputs (saved in `notebooks/logistic_regression/evaluation/`): `results/` (test metrics, coefficients, error analysis, final settings, test probabilities) and `figures/` (threshold selection, ROC/PR curves, coefficients, confusion matrix, error analysis).

## XGBoost Training and Hyperparameter Tuning

### Requirements
- Google Colab (Python 3, CPU)
- XGBoost 3.4.1
- Scikit-learn 1.6.1
- Pandas 2.2.3
- NumPy 2.4.6
- Matplotlib

### How to Run
1. Download the main repository using Code > Download ZIP.
2. Open `notebooks/xgboost_training.ipynb` in Google Colab.
3. Upload `diabetes-risk-prediction-main.zip`
   to the Colab session files (`/content/`).
4. Select a CPU runtime.
5. Run all notebook cells in order.

### Experimental Setup
- Random seed: 42
- Stratified 5-fold cross-validation
- RandomizedSearchCV with 20 configurations
- Optimization metric: Average Precision
- Classification threshold: 0.5
- No class balancing during hyperparameter tuning

### Outputs
- `models/`: Trained baseline and optimized
  XGBoost models.
- `results/`: Hyperparameters, validation metrics,
  and cross-validation results.
- `figures/xgboost_tuning_comparison.png`:
  Model performance comparison.

The notebook generates these artifacts locally
and exports them as a ZIP file.

The test dataset is reserved for final evaluation.


## XGBoost: Class Imbalance & Ablation Studies

**Notebook:** `notebooks/xgboost_imbalance.ipynb` (run on Kaggle, CPU is sufficient)

### What it does
- Compares three class-imbalance strategies on the tuned XGBoost model using 5-fold stratified CV on the training set (selection metric: PR-AUC): no balancing, class weights (`scale_pos_weight = 5.538`), and SMOTENC (applied to training folds only).
- Verifies the comparison on the validation set (the test set is not used).
- Trains the final model (tuned parameters + class weights) and saves it for evaluation.
- Runs ablation studies: removing feature groups one at a time, and varying `scale_pos_weight` (1, 2, 3, 5.538, 10).

### How to run
1. Open the notebook on Kaggle (or Colab) with internet enabled.
2. Run all cells in order. Data and tuned parameters are loaded directly from this repository (`data/train.csv`, `data/validation.csv`, `results/experiment_config.json`).
3. Results are saved to `results/`, figures to `figures/`, and the final model to `models/`. Each CV fold is checkpointed, so an interrupted run resumes where it stopped.

### Outputs
| File | Content |
|---|---|
| `results/imbalance_cv_folds.csv`, `results/imbalance_cv_summary.csv` | CV results per fold and mean ± std |
| `results/imbalance_val_results.csv` | Validation-set check |
| `results/imbalance_choice.json` | Chosen method and final parameters |
| `results/ablation_results.csv` | Ablation results |
| `models/xgb_final_class_weights.json` | Final XGBoost model |
| `figures/fig_imbalance_comparison`, `figures/fig_ablation_feature_groups`, `figures/fig_spw_tradeoff` | Figures (PNG + PDF) |

### Load the final model
```python
from xgboost import XGBClassifier
model = XGBClassifier()
model.load_model("models/xgb_final_class_weights.json")
```


## XGBoost: Final Evaluation and Explainability

**Notebook:** `notebooks/xgboost_evaluation.ipynb`

### How to run
1. Open the notebook in Google Colab and select a CPU runtime.
2. Run the first package-installation cell once.
3. Select Runtime > Restart session and run all.
4. Download the generated ZIP containing results and figures.

The notebook downloads and verifies the existing model, shared data splits,
and settings from commit `2055f6c5db5d1a6749b30cd6d5c43480d56239eb`.
The model is loaded without retraining.

### Evaluation protocol
- Final model: `models/xgb_final_class_weights.json`.
- Decision threshold: selected by maximizing F1 on validation only.
- Full threshold precision is retained for predictions.
- Final evaluation uses all 34,422 test records.
- Threshold 0.50 is also reported as a predefined reference.
- Metrics: accuracy, precision, recall, F1, ROC-AUC, and average precision.
- PR-AUC is summarized using `average_precision_score`.
- Exact native TreeSHAP explains a seed-42 stratified sample of 2,000 test records.
- SHAP contributions are expressed in log-odds.
- Error analysis compares false negatives with true positives and
  false positives with true negatives.

### Main outputs
- `results/xgboost_test_metrics.csv`: final test metrics.
- `results/xgboost_evaluation_metadata.json`: full threshold and software versions.
- `results/xgboost_test_predictions.csv`: labels, scores, predictions, and error groups.
- `results/xgboost_validation_*.csv`: threshold-selection results.
- `results/xgboost_shap_*.csv`: SHAP values and feature importance.
- `results/xgboost_error_*.csv` and `.json`: error-analysis results.
- `figures/xgboost_*.png` and `.pdf`: threshold selection, confusion matrices,
  ROC/PR curves, SHAP plots, and score distributions.

All 17 code cells were successfully executed in Google Colab on CPU.
Verified environment: Python 3.13.18, XGBoost 3.4.1, scikit-learn 1.6.1,
NumPy 2.4.6, Pandas 2.2.3, and Matplotlib 3.11.2.
