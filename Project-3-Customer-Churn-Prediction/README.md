
# CODSOFT Task 3: Customer Churn Prediction

A machine learning model that predicts whether a bank customer will **leave (churn)** or **stay**.

## Dataset
Churn Modelling dataset: 10,000 bank customers with details such as credit score, age, balance, number of products and activity. About 20% of the customers left.
Source: [PASTE DATASET LINK HERE]

The dataset is not included in this repo. To run the notebook, download `Churn_Modelling.csv` from the link above and place it in the same folder as the notebook.

## Workflow
```mermaid
flowchart TD
    A([Customer Dataset]) --> B[Drop useless columns: ID, row number, surname]
    B --> C[Convert words to numbers: Gender and Geography]
    C --> D[Split into train 80% and test 20%]
    D --> E[Scale numbers for Logistic Regression]
    E --> F[Train 3 models]
    F --> G[Compare accuracy, precision, recall, F1]
    G --> H([Best model: Gradient Boosting])
    H --> I[Save model and predict churn for new customers]

    style A fill:#4c9be8,color:#fff,stroke:none
    style H fill:#e8604c,color:#fff,stroke:none
```

## Data Distribution
![Pie chart](images/pie_chart.png)

## Models and Results
| Model | Accuracy | Recall (Left) | Precision (Left) | F1 (Left) |
|---|---|---|---|---|
| Logistic Regression | 0.81 | 0.19 | 0.59 | 0.28 |
| Random Forest | 0.86 | 0.45 | 0.76 | 0.56 |
| **Gradient Boosting** | **0.87** | **0.49** | **0.79** | **0.60** |

Gradient Boosting performed best.

![Model comparison](images/model_comparison.png)

## Confusion Matrix (Gradient Boosting)
![Confusion matrix](images/confusion_matrix.png)

Out of 407 customers who left in the test set, 199 were caught and 208 were missed. 52 loyal customers were wrongly flagged as leaving.

## What Affects Churn the Most
![Feature importance](images/feature_importance.png)

The most important factors were: WRITE YOUR TOP 3 HERE

## Limitations
Only about 20% of customers leave, so the model sees fewer examples of leavers and catches about half of them (recall 0.49). Accuracy alone looks high because most customers stay. Techniques such as class weighting or tuning the decision threshold could improve recall.

## Use the Saved Model
```python
import joblib
import pandas as pd

model = joblib.load("models/churn_model.pkl")
columns = joblib.load("models/churn_columns.pkl")

customer = {
    "CreditScore": 600, "Gender": 1, "Age": 55, "Tenure": 2,
    "Balance": 120000, "NumOfProducts": 1, "HasCrCard": 1,
    "IsActiveMember": 0, "EstimatedSalary": 90000,
    "Geography_Germany": 1, "Geography_Spain": 0
}

row = pd.DataFrame([customer])[columns]
print("Chance of leaving:", round(model.predict_proba(row)[0][1] * 100, 1), "%")
```

## Project Structure
- `notebook/`: full notebook (`CUSTOMER_CHURN_PREDICTION.ipynb`)
- `models/`: trained Gradient Boosting model and the column order
- `images/`: result charts

## Tech
Python, pandas, scikit-learn, matplotlib
