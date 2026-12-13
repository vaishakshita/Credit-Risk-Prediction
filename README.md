
# Credit Risk Prediction System

A Machine Learning project that predicts the likelihood of credit card customers defaulting on their payments based on their financial information and repayment history.

The project covers Exploratory Data Analysis (EDA), data preprocessing, model training, hyperparameter tuning, model evaluation, and an interactive Streamlit application.

## Project Overview

The main objective of this project is to identify potential credit card defaulters using historical customer data.

Three Machine Learning algorithms were implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest

After evaluating their performance, the tuned Random Forest model was selected as the final model based on its Recall, F1-score, and ROC-AUC.

## Dataset

**Source:** [UCI Machine Learning Repository - Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

**Dataset Information:**
- Total Records: 30,000
- Total Original Columns: 25
- Predictor Features: 23
- Target Variable: `default.payment.next.month`

**Target Variable:**
- `0` - Non-Defaulter
- `1` - Defaulter

**Class Distribution:**
- Non-Defaulters: 23,364 (77.88%)
- Defaulters: 6,636 (22.12%)

The dataset is imbalanced, so multiple evaluation metrics were considered instead of relying only on accuracy.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Workflow

1. **Data Collection:** Loaded the credit card default dataset from the UCI Machine Learning Repository.
2. **Exploratory Data Analysis:** Analyzed feature distributions, correlations, repayment patterns, and potential outliers.
3. **Data Preprocessing:** Handled categorical variables, applied One-Hot Encoding, and scaled numerical features.
4. **Train-Test Split:** Split the dataset into 80% training and 20% testing data using stratification.
5. **Model Building:** Trained Logistic Regression, Decision Tree, and Random Forest classifiers.
6. **Hyperparameter Tuning:** Used RandomizedSearchCV to optimize Random Forest parameters.
7. **Model Evaluation:** Evaluated models using Accuracy, Precision, Recall, F1-score, and ROC-AUC.
8. **Threshold Selection:** Tested different classification thresholds using validation data and selected 0.5 based on the highest F1-score among the tested thresholds.
9. **Model Saving:** Saved the final trained model and classification threshold using Joblib.
10. **Web Application:** Developed an interactive Streamlit application to generate credit risk predictions.

## Model Performance

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 81.68% | 81.72% | 78.43% |
| Precision | 66.19% | 67.16% | 51.10% |
| Recall | 35.12% | 33.91% | 57.87% |
| F1-score | 45.89% | 45.07% | 54.28% |
| ROC-AUC | 75.80% | 75.26% | 77.61% |

### Final Model: Random Forest

The tuned Random Forest model was selected because it achieved:

- Highest Recall: 57.87%
- Highest F1-score: 54.28%
- Highest ROC-AUC: 0.7761

Although its accuracy was slightly lower than the other models, identifying potential defaulters was the primary objective of this project.

## Feature Importance

The most influential transformed features included:

| Feature | Importance |
|---|---:|
| cat__PAY_0_2 | 0.1393 |
| cat__PAY_2_2 | 0.0853 |
| cat__PAY_0_0 | 0.0614 |
| cat__PAY_3_2 | 0.0553 |
| num__LIMIT_BAL | 0.0488 |

The results indicate that repayment history features played an important role in the model's predictions.

## Streamlit Application

An interactive Streamlit application was developed to demonstrate the trained model.

**Application Features:**
- Input customer financial and repayment details.
- Predict the probability of credit default.
- Classify customers as Potential Defaulter or Non-Defaulter.
- Display the estimated default probability.

### Run the Project Locally

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd Credit-Risk-Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
python -m streamlit run app.py
```

**5. Open the local URL displayed in the terminal.**

Note: Make sure `credit_risk_model.pkl` is available in the location expected by `app.py`.

## Limitations and Future Improvements

- The project uses a historical publicly available dataset that may not fully represent current credit behaviour.
- The model produces both false positives and false negatives.
- The model should not be used as an independent loan approval system.

**Future Improvements:**
- Use larger and more recent financial datasets.
- Explore advanced algorithms such as XGBoost.
- Perform additional feature engineering.
- Implement SHAP for model explainability.
- Improve the application and explore production deployment.

## Disclaimer

This project is developed for educational and demonstration purposes only. Predictions are not actual financial advice or credit approval decisions.
