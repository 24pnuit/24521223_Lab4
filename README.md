# Wine Quality Classification via Decision Tree and Random Forest

## 1. Problem Statement
This project implements fundamental machine learning algorithms—Decision Tree and Random Forest—from scratch using NumPy to solve a multi-class classification problem. The primary objective is to predict wine quality based on physicochemical tests and to benchmark the custom implementations against the industry-standard `scikit-learn` library.

## 2. Dataset and Preprocessing
The model utilizes the **Wine Quality Dataset**.
*   **Input Features ($X$):** Comprises 11 continuous physicochemical attributes (e.g., fixed acidity, alcohol, pH). Categorical identifiers denoting wine type (Red/White) were intentionally excluded to evaluate the model's generalization capability solely based on chemical properties.
*   **Target Label ($y$):** The raw quality scores were mapped into three distinct categories: Low (0), Medium (1), and High (2), simplifying the decision boundaries and mitigating extreme class imbalance.
*   **Preprocessing Pipeline:** 
    *   **Stratified Sampling:** The dataset was split into an 80:20 training and testing ratio, preserving the prior probability of the target classes.
    *   **Data Leakage Prevention:** Z-score standardization (StandardScaler) was fitted exclusively on the training set and subsequently transformed the testing set, ensuring no statistical information leaked during evaluation.

## 3. Project Architecture
```text
24521223_DS102_Lab4/
├── models/
│   ├── decision_tree.py          # Custom CART implementation (Gini Impurity, Greedy Search)
│   └── random_forest.py          # Custom Ensemble model (Bootstrap Aggregating, Majority Voting)
├── data_processing.py            # Data integration, label mapping, and standardization logic
├── assignment1_dt_scratch.ipynb  # Empirical evaluation of the custom Decision Tree
├── assignment2_rf_scratch.ipynb  # Empirical evaluation of the custom Random Forest
├── assignment3_sklearn.ipynb     # Baseline benchmarking using scikit-learn
├── requirements.txt              # Dependency specifications
└── README.md