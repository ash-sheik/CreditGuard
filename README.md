# CreditGuard – Credit Card Default Prediction Using Machine Learning

## Project Overview

CreditGuard is a machine learning classification project that predicts whether a credit card customer is likely to default on their next payment.

The project uses the **UCI Default of Credit Card Clients dataset**, containing customer information, credit limits, repayment history, bill amounts, and previous payment amounts.

Different machine learning classification algorithms are trained and evaluated to identify customers who may default.

The project was developed using Python and Jupyter Notebook.

## Project Objectives

- Predict whether a customer will default on their next credit card payment.
- Perform exploratory data analysis to understand customer behaviour and repayment patterns.
- Clean and preprocess the dataset before model training.
- Build and compare multiple classification models.
- Evaluate model performance using accuracy, precision, recall, F1-score, and confusion matrix.
- Identify the important features influencing model predictions.

## Dataset Description

**Dataset:** Default of Credit Card Clients

**Source:** UCI Machine Learning Repository

**Dataset ID:** 350

**Original Records:** 30,000

**Records After Duplicate Removal:** 29,965

**Features:** 23 independent variables

**Target Variable:** `Y`

Target variable:
- `0` – No default
- `1` – Default

The dataset includes customer demographics, credit limits, repayment status, bill amounts, and previous payment amounts.

## Data Cleaning and Preprocessing

The following preprocessing steps were performed:

- Checked the dataset for missing values. No missing values were found.
- Identified and removed 35 duplicate records.
- Replaced unknown or unclassified education categories (0, 5, 6) with category 4.
- Replaced the unknown marriage category (0) with category 3.
- Separated the independent features (`X`) and target variable (`Y`).
- Split the data into 80% training and 20% testing sets using stratified sampling.
- Applied StandardScaler to scale features for Logistic Regression.

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset and identify patterns.

Key observations:

- The target variable is imbalanced, with approximately 77.87% non-default customers and 22.13% default customers.
- Most customers are between 25 and 40 years old.
- Credit limits are right-skewed, with most customers having comparatively lower credit limits.
- Repayment status is an important indicator of default behaviour.
- Higher repayment delays generally show higher default rates.
- Bill amounts and payment amounts contain extreme values and skewed distributions.
- Education and marriage categories were examined to understand customer demographics.

## Machine Learning Models

The following classification algorithms were implemented and evaluated:

1. Logistic Regression
2. Balanced Logistic Regression
3. Decision Tree Classifier
4. Random Forest Classifier
5. Balanced Random Forest Classifier
6. Tuned Random Forest using GridSearchCV

Stratified cross-validation was also performed to assess model consistency.

GridSearchCV was used to tune Random Forest hyperparameters, with F1-score as the evaluation metric.

## Model Evaluation and Results

The models were evaluated using accuracy, precision, recall, and F1-score for the default class (class 1).

| Model | Accuracy | Default Precision | Default Recall | Default F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 81.33% | 73% | 25% | 37% |
| Balanced Logistic Regression | 68.56% | 37% | 63% | 47% |
| Decision Tree | 72.65% | 39% | 41% | 40% |
| Random Forest | 81.04% | 63% | 36% | 45% |
| Balanced Random Forest | 79.81% | 55% | 49% | 52% |
| Tuned Random Forest | 77.09% | 48.51% | 57.77% | 52.74% |

The tuned Random Forest achieved the highest F1-score for the default class among the evaluated models.

Balanced Logistic Regression achieved the highest recall, identifying a larger proportion of actual default customers.

The results demonstrate why accuracy alone is not sufficient when working with an imbalanced dataset.

## Feature Importance Analysis

Feature importance was extracted from the tuned Random Forest model.

The top important features were:

| Feature | Importance |
|---|---:|
| PAY_0 | 25.61% |
| PAY_2 | 9.90% |
| PAY_4 | 6.06% |
| PAY_3 | 5.97% |
| LIMIT_BAL | 4.47% |
| PAY_AMT1 | 4.34% |
| PAY_AMT2 | 4.11% |
| PAY_6 | 3.98% |
| BILL_AMT1 | 3.87% |
| PAY_AMT4 | 3.33% |

Repayment history features were among the strongest predictors in the model. Feature importance indicates model reliance, not causation.\n\n![CreditGuard feature importance](creditguard_feature_importance.svg)

## Model Saving and Loading

The tuned Random Forest model was saved using Joblib.

**Model file:** `creditguard_model.pkl`

The saved model was loaded and tested. Its predictions matched the predictions from the original trained model.

## Project Limitations

- The dataset is historical and represents credit card customers in Taiwan in 2005.
- The model may not generalise to current customer behaviour or other countries.
- The dataset contains class imbalance, with default cases representing approximately 22.13% of records.
- The tuned Random Forest achieved a default-class F1-score of 52.74%, leaving room for improvement.
- Feature importance does not establish causal relationships.

## Conclusion

CreditGuard demonstrates an end-to-end supervised machine learning workflow for credit card default prediction.

The project covers data cleaning, exploratory data analysis, preprocessing, model training, evaluation, cross-validation, hyperparameter tuning, and feature importance analysis.

Among the evaluated models, the tuned Random Forest achieved the highest F1-score for the default class.

## Future Improvements

- Experiment with additional classification algorithms.
- Explore alternative techniques for handling class imbalance.
- Perform further hyperparameter tuning.
- Investigate model explainability techniques.
- Evaluate the model on more recent and geographically diverse datasets.

## Installation and Usage

### 1. Install Python Libraries

Install the required libraries using:

```bash
pip install -r requirements.txt
```

### 2. Open Jupyter Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

### 3. Run the Project

1. Open `CreditGuard.ipynb`.
2. Execute the notebook cells sequentially.
3. The dataset is retrieved from the UCI Machine Learning Repository using `ucimlrepo`.
4. Follow the notebook to explore the data, train models, and evaluate predictions.

### 4. Model File

The trained model is saved as:

```text
creditguard_model.pkl
```

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- UCI Machine Learning Repository