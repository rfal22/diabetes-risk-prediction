# diabetes-risk-prediction
CPCS 433 course project: Diabetes risk prediction using Logistic Regression and XGBoost on the CDC Diabetes Health Indicators dataset.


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
