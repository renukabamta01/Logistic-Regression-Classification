# Customer Churn Prediction Using Logistic Regression

## Project Overview
Customer churn occurs when a customer stops using a company's products or services. Retaining existing customers is important for every business.

The goal of this project is to build a Machine Learning classification model that predicts whether a telecom customer is likely to leave the company or continue using its services.

This is a **Supervised Machine Learning – Binary Classification** problem.

- `0` – Customer will Stay
- `1` – Customer will Churn

## Dataset
- **Dataset:** IBM Telco Customer Churn
- **Total Records:** 7,043
- **Total Columns:** 21
- **Target Variable:** `Churn`

The dataset contains customer information such as:
- Customer demographics
- Account information
- Services subscribed
- Contract details
- Monthly and total charges

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Workflow

1. **Data Loading** – Loaded the dataset using Pandas.
2. **Data Understanding** – Examined dataset shape, data types, statistical summaries, and unique values.
3. **Data Cleaning** – Removed the unnecessary `customerID` column and converted `TotalCharges` into numeric format.
4. **Exploratory Data Analysis (EDA)** – Analyzed the target variable and customer churn distribution.
5. **Feature and Target Separation** – Separated independent features (`X`) and target (`y`).
6. **Train-Test Split** – Split the data into training and testing sets using an 80:20 ratio with stratification.
7. **Preprocessing** – Used separate pipelines for numerical and categorical features.
8. **Feature Scaling** – Applied StandardScaler to numerical features.
9. **Encoding** – Applied OneHotEncoder to categorical features.
10. **Missing Value Handling** – Used median imputation for numerical features and most-frequent imputation for categorical features.
11. **Model Building** – Built a Logistic Regression model using Scikit-learn Pipeline.
12. **Model Evaluation** – Evaluated performance using Accuracy, Confusion Matrix, Precision, Recall, F1-score, and ROC-AUC.
13. **Cross-Validation** – Applied Stratified K-Fold Cross-Validation.
14. **Hyperparameter Tuning** – Used GridSearchCV to find suitable model parameters.
15. **Threshold Tuning** – Selected a classification threshold using out-of-fold training predictions.
16. **New Data Prediction** – Tested the model on a new customer record.

## Model Performance

### Initial Logistic Regression Model

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| ROC-AUC | 0.8419 |
| Churn Precision | 0.66 |
| Churn Recall | 0.56 |
| Churn F1-score | 0.60 |

### Hyperparameter Tuning
GridSearchCV was performed using:
- `C`: [0.01, 0.1, 1, 10, 100]
- `class_weight`: [None, balanced]
- Cross-validation: 5-fold Stratified K-Fold
- Scoring: ROC-AUC

Best parameters:
- `C = 10`
- `class_weight = None`

The tuned model did not improve the final test ROC-AUC compared with the initial model.

### Threshold Tuning Experiment

The threshold was selected using out-of-fold predictions from the training data.

| Metric | Tuned Model with Selected Threshold |
|---|---:|
| Threshold | 0.3101 |
| Accuracy | 75.16% |
| ROC-AUC | 0.8412 |
| Churn Precision | 0.52 |
| Churn Recall | 0.74 |
| Churn F1-score | 0.61 |

The lower threshold increased churn recall from 56% to 74%, while reducing precision and overall accuracy. This demonstrates the trade-off between identifying more potential churners and making more false-positive predictions.

## Final Model Selection
I retained the initial Logistic Regression model because it provided comparable accuracy and slightly better ROC-AUC than the tuned model.

## Prediction on New Customer Data
The model was also tested on a new customer record.

Example prediction:
- Predicted Class: `1`
- Churn Probability: `77.06%`
- Result: Customer is likely to churn.

## Key Learnings
- Understanding binary classification.
- Data cleaning and exploratory data analysis.
- Numerical and categorical feature preprocessing.
- Building pipelines using Pipeline and ColumnTransformer.
- Handling missing values and unseen categories.
- Understanding Logistic Regression predictions and probabilities.
- Evaluating classification models.
- Applying cross-validation and GridSearchCV.
- Understanding classification threshold trade-offs.
- Predicting churn for new customer records.

## Conclusion
This project helped me understand the complete workflow of a classification problem, from data preprocessing and model building to evaluation, threshold tuning, and prediction on new customer data.
