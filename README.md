**Project Overview**

This repository contains a small retail analytics pipeline that trains classification models to identify "high spenders" and demonstrates making predictions with saved model artifacts.

**Key Scripts**

- `main.py`: Full data-processing, exploratory analysis, association-rule mining (interactive), model training (SVM and Logistic Regression), evaluation, and saving of model artifacts (`svm_model.joblib`, `lr_model.joblib`, `scaler.joblib`) and visualizations.
- `predict.py`: Example prediction script that loads saved artifacts and runs predictions on two hard-coded customer examples. Prints model outputs and Logistic Regression probabilities.

**Requirements**

- Python 3.8+ recommended
- Install dependencies (from a project root PowerShell):

```powershell
python -m pip install --upgrade pip
pip install pandas numpy matplotlib seaborn scikit-learn mlxtend joblib
```

**Quickstart**

1. Place the dataset `OnlineRetail.csv` in the project root (it is already expected by `main.py`).
2. Run `main.py` to generate models and visualizations. This is interactive when mining association rules (it asks for a minimum support value):

```powershell
python main.py
```

What `main.py` does (high level):
- **Load & Clean Data**: reads `OnlineRetail.csv`, removes cancelled/negative transactions, computes `TotalPrice`, and converts types.
- **Exploratory Visuals**: saves plots such as `top_10_products.png`, `top_10_countries.png`, `sales_over_time.png`, `customer_spending_distribution.png`, and `customer_segments.png`.
- **Association Rules**: prepares a basket matrix for France and asks you to input a `min_support` value (e.g., `0.07`). It saves a scatter plot `association_rules_scatter.png`.
- **Customer Features & Labels**: aggregates per-customer features (`TotalSpending`, `UniqueItems`, `TotalTransactions`) and defines `IsHighSpender` using the 75th percentile of `TotalSpending`.
- **Train Models**: fits an SVM (`svm_model.joblib`) and a Logistic Regression model (`lr_model.joblib`) using a `StandardScaler` (`scaler.joblib`).
- **Evaluate & Save**: prints classification reports, saves evaluation images and confusion matrices (`svm_eval.png`, `lr_eval.png`, `svm_confusion_matrix.png`, `lr_confusion_matrix.png`).

**Using `predict.py`**

`predict.py` is a simple example script demonstrating how to load the saved artifacts and make predictions on new customer feature vectors.

- **What it expects**: the files `svm_model.joblib`, `lr_model.joblib`, and `scaler.joblib` present in the project root. If they are missing, `predict.py` prints an error and exits (it suggests running `main.py`).
- **Sample inputs**: the script contains two predefined customers:
  - Customer A: `[TotalSpending=6000, UniqueItems=200, TotalTransactions=25]`
  - Customer B: `[TotalSpending=50, UniqueItems=3, TotalTransactions=1]`
- **Behavior**: it scales inputs with the loaded `scaler`, runs predictions with both models, prints readable labels (`HIGH SPENDER` / `REGULAR SPENDER`) and prints the Logistic Regression model's probability for the "High Spender" class.

Example run (after `main.py` completed successfully):

```powershell
python predict.py
```

**Outputs Created**

- Model artifacts: `svm_model.joblib`, `lr_model.joblib`, `scaler.joblib`
- Visuals & evaluation images: `top_10_products.png`, `top_10_countries.png`, `sales_over_time.png`, `association_rules_scatter.png`, `customer_spending_distribution.png`, `customer_segments.png`, `svm_eval.png`, `lr_eval.png`, `svm_confusion_matrix.png`, `lr_confusion_matrix.png`

