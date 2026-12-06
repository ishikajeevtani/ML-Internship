# CODSOFT Task 4: Spam SMS Detection

A machine learning model that classifies SMS messages as **spam** or **ham** (not spam).

## Dataset
SMS Spam Collection (5,572 messages, about 13% spam).
Source: [Kaggle - SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

The dataset is not included in this repo. To run the notebook, download `spam.csv` from the link above and place it in the same folder as the notebook.

## Workflow
```mermaid
flowchart TD
    A([SMS Dataset]) --> B[Clean data and label spam = 1, ham = 0]
    B --> C[Split into train 80% and test 20%]
    C --> D[Convert text to numbers with TF-IDF]
    D --> E[Train 3 models]
    E --> F[Compare accuracy, precision, recall, F1]
    F --> G([Best model: Linear SVM])
    G --> H[Save model and predict new SMS]

    style A fill:#4c9be8,color:#fff,stroke:none
    style G fill:#e8604c,color:#fff,stroke:none
```

## Data Distribution
![Pie chart](pie_chart.png)

## Models and Results
| Model | Accuracy | Spam recall | Spam F1 |
|---|---|---|---|
| Naive Bayes | 0.97 | 0.77 | 0.87 |
| Logistic Regression | 0.97 | 0.76 | 0.86 |
| **Linear SVM** | **0.98** | **0.89** | **0.94** |

Linear SVM performed best.

![Model comparison](model_comparison.png)

## Confusion Matrix (Linear SVM)
![Confusion matrix](confusion_matrix.png)

Out of 149 spam messages in the test set, 132 were caught. Only 1 normal message was wrongly marked as spam.

## Limitations
The dataset is mostly older UK messages, so the model can miss Indian-style spam such as KBC lottery messages. More local data would improve it.

## Use the Saved Model
```python
import joblib

model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

def predict_sms(text):
    return "SPAM" if model.predict(tfidf.transform([text]))[0] == 1 else "HAM"

print(predict_sms("WINNER!! You have been selected to receive a 900 pound prize reward. Call 09061701461 now to claim"))
```

## Files
- `SPAM_SMS_DETECTION.ipynb`: full notebook
- `spam_model.pkl`: trained Linear SVM model
- `tfidf_vectorizer.pkl`: saved TF-IDF converter
- `pie_chart.png`, `model_comparison.png`, `confusion_matrix.png`: result charts

## Tech
Python, pandas, scikit-learn, matplotlib
