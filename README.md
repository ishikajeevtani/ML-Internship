# ML-Internship
# IMDb Movie Genre Classification

## Project Overview

This project focuses on building a Machine Learning model that predicts the genre of a movie based on its plot description.

The project uses Natural Language Processing (NLP) techniques to process textual data and a **Linear Support Vector Classifier (LinearSVC)** to classify movies into 27 different genres.

The main objective was to understand the complete text classification workflow, from data exploration and preprocessing to model training, evaluation, and prediction.

## Objectives

- Explore and understand the IMDb movie dataset.
- Perform text preprocessing on movie descriptions.
- Convert text into numerical features using TF-IDF.
- Train a LinearSVC classification model.
- Compare different model configurations.
- Evaluate performance using multiple classification metrics.
- Save and reuse the trained model.

## Dataset

**Dataset:** IMDb Movie Genre Classification Dataset (Kaggle)

The dataset contains movie information with the following columns:

| Column | Description |
|---|---|
| ID | Unique movie identifier |
| Title | Movie title |
| Genre | Movie genre (target variable) |
| Description | Movie plot description |

**Dataset Overview:**
- Total records: 54,214
- Total columns: 4
- Number of genres: 27
- Missing values: None
- Duplicate rows: None

The movie description was used as the input feature (`X`), while genre was used as the target variable (`y`).

## Technologies & Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Workflow

### 1. Data Exploration (EDA)

- Loaded and explored the dataset.
- Examined dataset dimensions and column information.
- Checked for missing values and duplicate records.
- Analysed the distribution of movie genres.
- Identified class imbalance across genres.

### 2. Text Preprocessing

Movie descriptions were cleaned using the following steps:

- Converted text to lowercase.
- Removed punctuation.
- Normalized extra whitespace.

### 3. Train-Test Split

The dataset was divided into training and testing sets.

- Training samples: 43,371
- Testing samples: 10,843
- Random state: 42
- Stratification: Applied to maintain genre distribution.

### 4. Feature Extraction using TF-IDF

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert movie descriptions into numerical feature vectors.

It helps assign importance to words based on their frequency and usefulness across documents.

**Configuration:**
- Maximum features: 50,000

### 5. Model Training

The classification algorithm used was **Linear Support Vector Classifier (LinearSVC)**.

Three experiments were performed with different configurations to compare model performance.

## Model Experiments & Results

The models were evaluated using Accuracy, Macro F1-score, and Weighted F1-score.

| Experiment | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Experiment 1 | 58.33% | 0.34 | 0.56 |
| Experiment 2 | 56.75% | 0.37 | 0.57 |
| Experiment 3 | 55.07% | 0.37 | 0.55 |

### Experiment Configurations

**Experiment 1 – Baseline Model**

- Basic TF-IDF configuration (50,000 features).
- LinearSVC classifier.

**Experiment 2 – Improved TF-IDF Configuration**

- N-gram range: (1, 2)
- Minimum document frequency: 2
- Sublinear TF: True
- Class weight: Balanced

**Experiment 3 – Class Weight Adjustment**

- Basic TF-IDF configuration (50,000 features).
- Class weight: Balanced.

### Model Evaluation

Experiment 2 achieved the highest Macro F1-score (0.37, tied with Experiment 3) and the highest Weighted F1-score (0.57) among the three experiments.

Although Experiment 1 achieved the highest accuracy (58.33%), Experiment 2 showed better F1-score performance.

Since the dataset contains imbalanced genre classes, Macro F1-score was also considered while comparing the models.

**Note:** These experiments were compared using the same test set. A separate validation set or cross-validation would be preferable for final model selection.

## Model Analysis

- The model was evaluated using a confusion matrix and genre-wise classification metrics.
- Comedy and Drama were among the most frequently confused genres.
- These genres shared 493 misclassifications in the evaluated confusion matrix.
- A total of 4,690 predictions were incorrect in the evaluated test set.

This analysis helped identify areas where the classifier struggled to distinguish between similar movie genres.

![Confusion matrix (Experiment 2)](results/confusion_matrix_exp2.png)

![Top 10 confused genre pairs](results/top_10_confused_genres.png)

## Model Saving & Reusability

The trained model and TF-IDF vectorizer were saved using Joblib.

- `genre_model.pkl`
- `tfidf_vectorizer.pkl`

These files can be loaded later to make predictions on new movie descriptions without retraining the model.

## Project Structure

```text
Project-1-Movie-Genre-Classification/
├── notes/
│   ├── Day-1-Notes.md
│   ├── Day-2-Notes.md
│   └── Day-3-Notes.md
├── results/
│   ├── confusion_matrix_exp2.png
│   └── top_10_confused_genres.png
├── IMDb_Movie_Genre_Classification.ipynb
├── genre_model.pkl
├── tfidf_vectorizer.pkl
└── README.md
```

## Key Learnings

Through this project, I gained practical experience in:

- Exploring and analysing real-world datasets.
- Understanding text preprocessing techniques.
- Learning how TF-IDF works in NLP.
- Applying LinearSVC for text classification.
- Handling imbalanced datasets using class weights.
- Comparing models using different evaluation metrics.
- Analysing classification errors using a confusion matrix.
- Saving and reusing trained Machine Learning models.

## Limitations & Future Improvements

- The model's accuracy can be improved through further experimentation.
- More advanced text preprocessing and feature extraction techniques can be explored.
- Other classification algorithms can be compared.
- Hyperparameter tuning and cross-validation can help improve model selection.
- A separate validation dataset can be used for more reliable model comparison.

## Conclusion

This project provided hands-on experience with an end-to-end NLP classification task.

By working with real-world movie descriptions, I learned how to preprocess text, extract meaningful features using TF-IDF, train a classification model, evaluate its performance, and analyse its errors.

It was a valuable step in understanding the practical implementation of Machine Learning and Natural Language Processing.

---

**Project Type:** Machine Learning | Natural Language Processing (NLP) | Text Classification  
**Algorithm:** LinearSVC  
**Environment:** Google Colab
