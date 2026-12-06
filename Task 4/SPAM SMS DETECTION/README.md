# CODSOFT Task 4: Spam SMS Detection

A machine learning model that classifies SMS messages as **spam** or **ham** (not spam).

## Dataset
SMS Spam Collection (5,572 messages, about 13% spam).

## Workflow
```mermaid
flowchart LR
    A[SMS Dataset] --> B[Clean and label 0/1]
    B --> C[Train/Test split 80/20]
    C --> D[TF-IDF vectorizer]
    D --> E[Naive Bayes / Logistic Regression / Linear SVM]
    E --> F[Evaluate: accuracy, precision, recall, F1]
    F --> G[Save best model and predict new SMS]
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
- `spam_sms_detection.ipynb`: full notebook
- `spam_model.pkl`: trained Linear SVM model
- `tfidf_vectorizer.pkl`: saved TF-IDF converter
- `spam.csv`: dataset

## Tech
Python, pandas, scikit-learn, matplotlib
