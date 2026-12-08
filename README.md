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
