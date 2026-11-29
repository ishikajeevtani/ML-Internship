# Project 1: IMDb Movie Genre Classification
## Day 3 – Text Vectorization, Model Training, Evaluation & Deployment

**Project:** IMDb Movie Genre Classification  
**Dataset:** IMDb Genre Classification Dataset (Kaggle)  
**Objective:** Predict a movie's genre using its plot description.  
**Algorithm:** Linear Support Vector Classification (`LinearSVC`)  
**Environment:** Google Colab  
**Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Joblib

---

# 1. Project Overview

The dataset contains movie information, including:

| Column | Description |
|---|---|
| ID | Unique movie identifier |
| Title | Movie title |
| Genre | Actual movie genre (target variable) |
| Description | Movie plot description |

**Dataset dimensions:** 54,214 rows × 4 columns  
**Number of genres:** 27

Some genres include Drama, Comedy, Documentary, Horror, Action, Romance, Sci-fi, Fantasy and Thriller.

### Project Objective

Build a machine learning model that reads a movie's plot description and predicts its genre.

This is a **text classification problem** because the input is text and the output is a category.

It is also a **multiclass classification problem** because the model has 27 possible output classes.

---

# 2. Understanding NLP

### What is NLP?

Natural Language Processing (NLP) is a branch of Artificial Intelligence that enables computers to process and work with human language.

**Examples:**
- Spam detection
- Sentiment analysis
- Chatbots
- Text classification
- Language translation

### Why do we need NLP?

Machine learning algorithms cannot directly understand sentences like humans do.

We need to convert text into numerical representations so that an algorithm can process it.

This process is called **text vectorization**.

---

# 3. Text Preprocessing

Before converting descriptions into numerical features, we clean the text.

### Operations performed

1. Convert text into lowercase.
2. Remove punctuation.
3. Remove unnecessary spaces.
4. Store cleaned text in a separate column.

### Implementation

```python
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df['cleaned_description'] = df['Description'].apply(clean_text)
```

### Code Explanation

| Code | Purpose |
|---|---|
| `text.lower()` | Converts text into lowercase |
| `re.sub()` | Replaces matching patterns |
| `[^\w\s]` | Matches characters other than word characters and whitespace |
| `\s+` | Matches one or more whitespace characters |
| `strip()` | Removes spaces from the beginning and end |

**Why lowercase?**

Without lowercase conversion, `Movie`, `MOVIE` and `movie` may be treated as different words.

**Why remove punctuation?**

Punctuation generally does not provide useful information for this particular genre classification task.

We retain the original `Description` column and create a separate `cleaned_description` column.

---

# 4. Understanding Text Vectorization

### Definition

Text vectorization is the process of converting text into numerical form so that machine learning algorithms can process it.

We studied three important concepts.

## 4.1 One-Hot Encoding

One-Hot Encoding represents a category using a binary vector.

Suppose we have three categories:

- Cat
- Dog
- Horse

Their representations are:

| Category | Cat | Dog | Horse |
|---|---:|---:|---:|
| Cat | 1 | 0 | 0 |
| Dog | 0 | 1 | 0 |
| Horse | 0 | 0 | 1 |

Only the position corresponding to the category gets a value of 1.

## 4.2 Bag of Words (BoW)

Bag of Words converts text into numerical vectors by counting how many times each word appears.

**Example:**

```text
Document 1: Hero saves world
Document 2: Villain destroys world
```

Vocabulary:

```python
['hero', 'saves', 'world', 'villain', 'destroys']
```

| Document | hero | saves | world | villain | destroys |
|---|---:|---:|---:|---:|---:|
| Document 1 | 1 | 1 | 1 | 0 | 0 |
| Document 2 | 0 | 0 | 1 | 1 | 1 |

### Important points

- Each unique word becomes a feature.
- Values represent word frequency.
- Word order is ignored.
- The model does not understand the actual meaning of words.

**Difference between One-Hot Encoding and BoW:**

One-Hot Encoding represents a single category using binary values, whereas Bag of Words represents an entire document using word counts.

## 4.3 TF-IDF (Term Frequency–Inverse Document Frequency)

TF-IDF represents words according to their importance in a document relative to the entire collection of documents.

It gives higher importance to useful words and lower importance to words that appear frequently across many documents.

### Two Components

**1. Term Frequency (TF)**

Measures how frequently a word appears in a particular document.

**2. Inverse Document Frequency (IDF)**

Measures how rare or common a word is across the entire collection of documents.

- Common words appearing in many documents receive lower IDF.
- Rare words appearing in fewer documents receive higher IDF.

### Formula

\[
TFIDF(t,d)=TF(t,d)\times IDF(t)
\]

Where:

- `t` = word (term)
- `d` = document

### Why TF-IDF instead of simple word counts?

Suppose words like `the`, `is` and `movie` appear in almost every description. They may not help distinguish genres.

Words such as `murder`, `spaceship` and `haunted` may provide more useful clues.

TF-IDF reduces the importance of commonly occurring words and gives more importance to informative words.

---

# 5. Vocabulary and Sparse Matrices

### Vocabulary

Vocabulary is the collection of unique words learned by the vectorizer from the training documents.

Example:

```python
['destroys', 'fights', 'hero', 'saves', 'villain', 'world']
```

If there are six unique words, each document is represented using six numerical features.

### Understanding Matrix Shape

```python
X_train_tfidf.shape
```

Example output:

```text
(43371, 50000)
```

This means:

- 43,371 rows = training documents.
- 50,000 columns = text features (vocabulary terms).

### What is a Sparse Matrix?

A text dataset usually contains thousands of possible words, but an individual description contains only a small fraction of them.

Therefore, most values in the TF-IDF matrix are zero.

A matrix containing mostly zero values is called a **sparse matrix**.

Scikit-learn stores this efficiently using a CSR (Compressed Sparse Row) matrix instead of storing every zero.

---

# 6. Train-Test Split

### Definition

Train-test split is a technique used to divide a dataset into two parts:

- **Training data:** Used to train the machine learning model.
- **Testing data:** Used to evaluate the model on unseen examples.

### Implementation

```python
from sklearn.model_selection import train_test_split

X = df['cleaned_description']
y = df['Genre']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Important Parameters

| Parameter | Meaning |
|---|---|
| `test_size=0.2` | 20% data for testing, 80% for training |
| `random_state=42` | Keeps the split reproducible |
| `stratify=y` | Maintains approximately the same genre distribution in both sets |

### Output Shapes

```text
X_train: (43371,)
X_test:  (10843,)
y_train: (43371,)
y_test:  (10843,)
```

The shape `(43371,)` means a one-dimensional Series containing 43,371 values.

### Why use Stratify?

Our dataset has an imbalanced genre distribution. For example, Drama has many more examples than War.

Stratification helps preserve the original class proportions in both training and testing data.

---

# 7. TF-IDF Implementation

### Import

```python
from sklearn.feature_extraction.text import TfidfVectorizer
```

### Basic Implementation

```python
tfidf = TfidfVectorizer(max_features=50000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
```

### Explanation

**`max_features=50000`**

Limits the vocabulary to a maximum of 50,000 features.

**`fit_transform()`**

- `fit`: Learns the vocabulary and IDF values from the training descriptions.
- `transform`: Converts training descriptions into numerical vectors.

**`transform()`**

Converts testing descriptions using the vocabulary and IDF values already learned from training data.

### Why not use `fit_transform()` on testing data?

That would allow information from the test data to influence the feature extraction process.

This is a form of **data leakage**.

Correct approach:

```python
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
```

Always learn the vocabulary and IDF values from training data only.

---

# 8. Model Training – LinearSVC

### What is LinearSVC?

LinearSVC (Linear Support Vector Classification) is a supervised machine learning algorithm based on Support Vector Machines (SVM).

It tries to find decision boundaries that separate different classes.

In this project, it learns patterns in numerical representations of movie descriptions and uses them to predict one of the 27 genres.

### Why LinearSVC?

- Works well with high-dimensional text data.
- Handles sparse TF-IDF matrices efficiently.
- Suitable for multiclass classification.
- Often performs well in text classification problems.

### Implementation

```python
from sklearn.svm import LinearSVC

model = LinearSVC()

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
```

### Code Explanation

| Code | Purpose |
|---|---|
| `LinearSVC()` | Creates the classification model |
| `fit()` | Trains the model using training data |
| `predict()` | Predicts genres for unseen descriptions |
| `y_pred` | Stores the predicted genres |

---

# 9. Model Evaluation Metrics

A model should not be evaluated using accuracy alone, especially when the dataset is imbalanced.

We used the following metrics.

## 9.1 Accuracy

Accuracy measures the proportion of total predictions that are correct.

\[
Accuracy=\frac{Correct\ Predictions}{Total\ Predictions}
\]

Example:

If 60 out of 100 predictions are correct:

\[
Accuracy=\frac{60}{100}=60\%
\]

## 9.2 Precision

Precision answers:

Out of all the examples predicted as a particular genre, how many actually belong to that genre?

\[
Precision=\frac{TP}{TP+FP}
\]

Higher precision means fewer incorrect positive predictions.

## 9.3 Recall

Recall answers:

Out of all the actual examples belonging to a genre, how many did the model correctly identify?

\[
Recall=\frac{TP}{TP+FN}
\]

Higher recall means the model identifies a larger proportion of actual examples.

## 9.4 F1-Score

F1-score is the harmonic mean of precision and recall.

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

It balances precision and recall.

### Important Terms

- TP = True Positive
- FP = False Positive
- FN = False Negative

## 9.5 Classification Report

```python
from sklearn.metrics import accuracy_score, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))
```

The classification report provides:

- Precision
- Recall
- F1-score
- Support

**Support:** Number of actual test examples belonging to that genre.

## 9.6 Macro Average

Macro average calculates the metric independently for every class and then takes the simple average.

Every genre gets equal importance, regardless of its number of examples.

## 9.7 Weighted Average

Weighted average calculates the average while considering the number of actual examples in each class.

Genres with more examples have greater influence on the final score.

### Which metric matters most for our project?

Our objective is balanced genre classification, not just high accuracy.

Therefore, **Macro F1-score is our primary model-selection metric.**

We also monitor accuracy and weighted F1-score.

---

# 10. Understanding Class Imbalance

Class imbalance occurs when some classes have significantly more examples than others.

Our dataset contains 27 genres, but their number of examples is not equal.

### Examples

| Genre | Number of Examples |
|---|---:|
| Drama | 13,613 |
| Documentary | 13,096 |
| Comedy | 7,447 |
| Short | 5,073 |
| Horror | 2,204 |
| War | 132 |
| News | 181 |
| Game-show | 194 |

The model receives much more training data for Drama and Documentary than for War or News.

This can make it easier for the model to learn majority genres and harder to identify minority genres.

### Does a good dataset need equal examples for every genre?

No. Real-world datasets are often naturally imbalanced.

Our goal is to improve the model's ability to identify less frequent genres without unnecessarily damaging its performance on majority genres.

### Balanced Class Weights

`class_weight='balanced'` automatically adjusts class weights according to the number of training examples in each class.

It gives more importance to minority classes during training.

This encourages the model to pay more attention to underrepresented genres.

---

# 11. Model Experiments and Comparison

We trained three versions of LinearSVC using different TF-IDF and model configurations.

## Experiment 1 – Basic TF-IDF + LinearSVC

### TF-IDF

```python
tfidf = TfidfVectorizer(max_features=50000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
```

### Model

```python
model = LinearSVC()

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
```

### Results

| Metric | Score |
|---|---:|
| Accuracy | 58.33% |
| Macro F1 | 0.34 |
| Weighted F1 | 0.56 |
| Macro Recall | 0.31 |

**Observation:** The basic model performed reasonably on majority genres but struggled with several minority genres.

For example, Biography, Musical and Mystery had very low recall.

## Experiment 2 – Advanced TF-IDF + Balanced LinearSVC

We changed multiple TF-IDF and model settings.

### TF-IDF

```python
tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
```

### Model

```python
model = LinearSVC(class_weight='balanced')

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
```

### New Concepts

**1. N-grams**

An n-gram is a sequence of n consecutive words.

- Unigram: One word
- Bigram: Two consecutive words
- Trigram: Three consecutive words

Example:

```text
The hero saves the world
```

Unigrams:

```text
The, hero, saves, the, world
```

Bigrams:

```text
The hero
hero saves
saves the
the world
```

In our implementation:

```python
ngram_range=(1, 2)
```

The vectorizer considers both unigrams and bigrams.

This can help capture short phrases instead of treating every word independently.

**2. `min_df=2`**

A term must appear in at least two documents to be included in the vocabulary.

This removes terms that occur in only one document.

**3. `sublinear_tf=True`**

Applies logarithmic scaling to term frequency.

Instead of allowing repeated occurrences of a word to increase its importance linearly, it reduces the impact of very high word counts.

**4. `class_weight='balanced'`**

Automatically assigns higher weights to less frequent classes and lower weights to more frequent classes.

### Results

| Metric | Score |
|---|---:|
| Accuracy | 56.75% |
| Macro F1 | 0.37 |
| Weighted F1 | 0.57 |
| Macro Recall | 0.39 |

**Observation:** Accuracy decreased slightly, but macro F1, weighted F1 and macro recall improved compared with Experiment 1.

The model became more balanced across genres.

## Experiment 3 – Basic TF-IDF + Balanced LinearSVC

The purpose of this experiment was to understand the effect of class balancing separately.

We returned to the basic TF-IDF configuration and changed only the model's class weights.

### TF-IDF

```python
tfidf_v3 = TfidfVectorizer(max_features=50000)

X_train_v3 = tfidf_v3.fit_transform(X_train)
X_test_v3 = tfidf_v3.transform(X_test)
```

### Model

```python
model_v3 = LinearSVC(class_weight='balanced')

model_v3.fit(X_train_v3, y_train)

y_pred_v3 = model_v3.predict(X_test_v3)
```

### Evaluation

```python
print("Accuracy:", accuracy_score(y_test, y_pred_v3))

print(classification_report(
    y_test,
    y_pred_v3,
    zero_division=0
))
```

### Results

| Metric | Score |
|---|---:|
| Accuracy | 55.07% |
| Macro F1 | 0.37 |
| Weighted F1 | 0.55 |
| Macro Recall | 0.40 |

### Important Observations

Compared with Experiment 1:

- Accuracy decreased from 58.33% to 55.07%.
- Macro F1 increased from 0.34 to 0.37.
- Macro recall increased from 0.31 to 0.40.

Some minority genre recall scores improved:

| Genre | Experiment 1 Recall | Experiment 3 Recall |
|---|---:|---:|
| Action | 0.37 | 0.48 |
| Adult | 0.47 | 0.66 |
| Crime | 0.06 | 0.17 |
| Romance | 0.07 | 0.24 |
| Sci-fi | 0.37 | 0.52 |
| Sport | 0.52 | 0.77 |

Biography still had a recall of 0.00.

### Conclusion

Class balancing encourages the model to identify minority genres more often.

However, it can also increase incorrect predictions and reduce overall accuracy.

This is a trade-off between overall correctness and balanced class performance.

## Final Experiment Comparison

| Experiment | Main Changes | Accuracy | Macro F1 | Weighted F1 | Macro Recall |
|---|---|---:|---:|---:|---:|
| 1 | Basic TF-IDF + LinearSVC | 58.33% | 0.34 | 0.56 | 0.31 |
| 2 | Bigrams, min_df, sublinear TF, balanced weights | 56.75% | 0.37 | 0.57 | 0.39 |
| 3 | Basic TF-IDF + balanced weights | 55.07% | 0.37 | 0.55 | 0.40 |

### Current Interpretation

- Experiment 1 has the highest accuracy.
- Experiment 2 has the highest weighted F1.
- Experiments 2 and 3 tie for the highest macro F1.
- Experiment 3 has the highest macro recall.

**Selected candidate: Experiment 2**

It was selected for further analysis because it achieved the highest weighted F1-score while tying for the highest macro F1-score.

However, the experiments used the same test set for comparison. Repeated model selection using test results can introduce selection bias.

A separate validation set would be better for further tuning.

The model has not been established as a completely unbiased final performance estimate.

---

# 12. Confusion Matrix Analysis

### Definition

A confusion matrix is a table used to evaluate a classification model by comparing actual labels with predicted labels.

It shows:

- Correct predictions.
- Incorrect predictions.
- Which classes the model confuses with one another.

### Understanding the Axes

- Rows represent actual labels (True labels).
- Columns represent predicted labels.
- Diagonal cells represent correct predictions.
- Off-diagonal cells represent incorrect predictions.

### Example

| Actual | Predicted | Count |
|---|---|---:|
| Drama | Drama | 1536 |
| Drama | Comedy | 265 |
| Comedy | Drama | 228 |
| Comedy | Comedy | 854 |

Interpretation:

- 1536 actual Drama movies were correctly predicted as Drama.
- 265 actual Drama movies were incorrectly predicted as Comedy.
- 228 actual Comedy movies were incorrectly predicted as Drama.
- 854 actual Comedy movies were correctly predicted as Comedy.

This indicates that the model sometimes confuses Drama and Comedy.

## Confusion Matrix Implementation

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

fig, ax = plt.subplots(figsize=(22, 20))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(
    ax=ax,
    xticks_rotation=90,
    cmap='Blues',
    values_format='d',
    colorbar=True
)

for text in disp.text_.ravel():
    text.set_fontsize(7)

ax.tick_params(axis='both', labelsize=9)

plt.title("Confusion Matrix - Experiment 2", fontsize=16)
plt.tight_layout()

plt.savefig(
    "confusion_matrix_exp2.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()
```

### Visualisation Improvements

- Figure size increased to 22 × 20.
- Annotation font size reduced to 7.
- Axis label font size set to 9.
- Image saved at 300 DPI for better resolution.

### Convert Confusion Matrix into DataFrame

```python
cm_df = pd.DataFrame(
    cm,
    index=model.classes_,
    columns=model.classes_
)
```

This converts the NumPy confusion matrix into a labelled Pandas DataFrame.

Example:

```python
cm_df.loc['drama', 'comedy']
```

Output:

```text
265
```

Meaning: 265 actual Drama movies were incorrectly predicted as Comedy.

---

# 13. Top 10 Most Confused Genre Pairs

### Objective

We wanted to identify which genre pairs were most frequently confused by the model.

For example:

- Actual Drama → Comedy: 265
- Actual Comedy → Drama: 228

Combined confusion:

265 + 228 = 493.

### Step 1: Combine Both Directions

```python
confusion_sum = cm_df + cm_df.T
```

**`.T` means transpose.**

It converts rows into columns and columns into rows.

Adding the original DataFrame and its transpose combines confusion in both directions.

### Step 2: Remove Duplicate Pairs

```python
confusion_sum = confusion_sum.where(
    np.triu(np.ones(confusion_sum.shape), k=1).astype(bool)
)
```

This keeps only the upper triangle of the matrix, removing duplicate pairs and diagonal values.

### Step 3: Extract Top 10

```python
top_10 = confusion_sum.stack().sort_values(
    ascending=False
).head(10)
```

Explanation:

- `stack()` converts the DataFrame into a Series with genre pairs as index.
- `sort_values(ascending=False)` sorts confusion counts from highest to lowest.
- `head(10)` selects the first 10 results.

### Results

| Rank | Genre Pair | Incorrect Predictions |
|---:|---|---:|
| 1 | Comedy – Drama | 493 |
| 2 | Documentary – Short | 325 |
| 3 | Drama – Short | 312 |
| 4 | Documentary – Drama | 288 |
| 5 | Drama – Thriller | 181 |
| 6 | Comedy – Short | 169 |
| 7 | Drama – Romance | 122 |
| 8 | Drama – Horror | 102 |
| 9 | Comedy – Documentary | 93 |
| 10 | Documentary – Reality-TV | 88 |

### Observations

- Comedy and Drama showed the highest confusion.
- Documentary and Short were also frequently confused.
- Drama appeared in several high-confusion pairs.
- Some labels describe different aspects of movies. For example, Short describes film format, whereas Drama describes a genre.

These overlapping characteristics make classification difficult.

---

# 14. Genre-wise Recall Analysis

Recall for each genre can be calculated as:

\[
Recall=\frac{Correct\ Predictions}{Total\ Actual\ Samples}
\]

### Best-performing Genres by Recall

| Genre | Correct / Total | Recall |
|---|---:|---:|
| Western | 167 / 206 | 81.07% |
| Documentary | 2070 / 2619 | 79.04% |
| Horror | 308 / 441 | 69.84% |
| Sport | 60 / 86 | 69.77% |
| Game-show | 27 / 39 | 69.23% |

### Lowest-performing Genres by Recall

| Genre | Correct / Total | Recall |
|---|---:|---:|
| Biography | 1 / 53 | 1.89% |
| Mystery | 3 / 64 | 4.69% |
| History | 3 / 49 | 6.12% |
| Musical | 4 / 55 | 7.27% |
| Fantasy | 10 / 65 | 15.38% |

### Observation

The model performs well on some genres but struggles with others.

Some low-performing genres also have fewer training examples, which may make it harder for the model to learn their patterns.

**Note:** Recall alone does not describe complete model performance. Precision and F1-score must also be considered.

---

# 15. Incorrect Prediction Analysis

### Definition

Incorrect prediction analysis involves inspecting examples where the model's predicted label differs from the actual label.

### Implementation

```python
wrong_predictions = []

for actual, predicted, description in zip(y_test, y_pred, X_test):

    if actual != predicted:
        wrong_predictions.append([
            actual,
            predicted,
            description
        ])

print("Total incorrect predictions:", len(wrong_predictions))
```

### Code Explanation

- `wrong_predictions = []`: Creates an empty list.
- `zip()`: Combines actual genres, predicted genres and descriptions.
- `actual != predicted`: Checks whether the prediction is incorrect.
- `append()`: Stores the actual genre, predicted genre and description.

**Total incorrect predictions: 4,690**

### Inspecting Examples

```python
for movie in wrong_predictions[:5]:

    print("Actual Genre:", movie[0])
    print("Predicted Genre:", movie[1])
    print("Description:", movie[2])
    print("-" * 80)
```

We inspected five incorrectly classified descriptions.

### Observations

1. Action predicted as Sci-fi: Scientific and biological terms influenced the prediction.
2. Horror predicted as Drama: Emotional and relationship-related language dominated the description.
3. Horror predicted as Comedy: Words describing childhood friends and a crazy weekend may have influenced the prediction.
4. Fantasy predicted as Crime: Fantasy-related clues were expressed indirectly.
5. Romance predicted as Comedy: Marriage and relationship-related events may have overlapped with comedy patterns.

### Conclusion

TF-IDF and LinearSVC identify statistical word patterns rather than understanding the complete meaning of a movie plot.

This is one reason the model can confuse genres with overlapping characteristics.

---

# 16. Testing on New Movie Descriptions

### Objective

We tested the trained model using new movie descriptions that were not taken from our test dataset.

### Implementation

```python
new_movie = [
    "A young wizard discovers magical powers and must save his kingdom from an evil force."
]

new_movie_tfidf = tfidf.transform(new_movie)

prediction = model.predict(new_movie_tfidf)

print("Predicted Genre:", prediction[0])
```

### Explanation

**Step 1:** `new_movie` stores the new movie plot description.

**Step 2:** `tfidf.transform()` converts the description into numerical TF-IDF features using the vocabulary and IDF values learned during training.

We use `transform()` rather than `fit_transform()` because we must not learn a new vocabulary from the test description.

**Step 3:** `model.predict()` uses the trained classifier to predict the genre.

**Step 4:** `prediction[0]` displays the first predicted genre.

### Result

Predicted Genre: Animation

The model predicted Animation instead of our expected Fantasy.

This demonstrates that model predictions can differ from human expectations.

---

# 17. Saving the Model and Vectorizer

### Why save them?

Training a model can take time. Saving allows us to reuse the trained model without training it again.

We need to save both:

1. TF-IDF Vectorizer
2. Trained LinearSVC Model

### What is Joblib?

Joblib is a Python library used to save and load Python objects.

### Implementation

```python
import joblib

joblib.dump(model, 'genre_model.pkl')

joblib.dump(tfidf, 'tfidf_vectorizer.pkl')

print("Model and vectorizer saved successfully!")
```

### Explanation

- `import joblib`: Imports the library.
- `joblib.dump()`: Saves an object into a file.
- `model`: The trained LinearSVC classifier.
- `tfidf`: The trained TF-IDF vectorizer.
- `.pkl`: Common file extension used for serialized Python objects.

Saved files:

- `genre_model.pkl`
- `tfidf_vectorizer.pkl`

---

# 18. Loading the Saved Model

### Definition

Loading means retrieving a previously saved Python object from a file.

### Implementation

```python
loaded_model = joblib.load('genre_model.pkl')

loaded_tfidf = joblib.load('tfidf_vectorizer.pkl')
```

### Explanation

- `joblib.load()` reads the saved file.
- `loaded_model` stores the trained classifier.
- `loaded_tfidf` stores the trained vectorizer.

This allows us to reuse the trained objects without retraining.

---

# 19. Testing the Loaded Model

We verified that the saved model and vectorizer work together.

### Implementation

```python
new_movie = [
    "A detective investigates a mysterious murder in a small town."
]

movie_features = loaded_tfidf.transform(new_movie)

prediction = loaded_model.predict(movie_features)

print("Predicted Genre:", prediction[0])
```

### Explanation

1. Store a new movie description.
2. Convert it into TF-IDF features using the loaded vectorizer.
3. Pass the numerical features to the loaded classifier.
4. Display the predicted genre.

### Result

Predicted Genre: Thriller

**Verification successful:** The saved model and vectorizer were loaded and used to make a new prediction without retraining.

---

# 20. Final Project Conclusion

In this project, we developed a movie genre classification system using plot descriptions.

We performed exploratory data analysis, cleaned text data, applied NLP preprocessing, converted text into numerical features using TF-IDF, and trained LinearSVC classification models.

We conducted three experiments and evaluated their performance using accuracy, precision, recall, F1-score and confusion matrices.

Experiment 2 achieved:

- Accuracy: 56.75%
- Macro F1: 0.37
- Weighted F1: 0.57
- Macro Recall: 0.39

It achieved the highest weighted F1-score and tied for the highest macro F1-score.

Further analysis revealed that the model struggled with genres having overlapping characteristics, particularly Comedy and Drama.

We also inspected incorrect predictions, tested the classifier on new movie descriptions and saved the trained model and vectorizer using Joblib for future reuse.

### Project Limitations

- Some genres have very few training examples.
- Genre imbalance affects classification performance.
- TF-IDF does not understand the semantic meaning of complete sentences.
- Movie descriptions can contain characteristics of multiple genres.
- The model sometimes confuses genres with similar vocabulary.
- Repeated selection using the same test set can introduce evaluation bias.

---

# 21. Important Learnings from Day 3

| Concept | What I Learned |
|---|---|
| NLP | Processing and understanding human language using computers |
| Text Vectorization | Converting text into numerical features |
| One-Hot Encoding | Representing categories using binary vectors |
| Bag of Words | Representing text using word frequencies |
| TF-IDF | Representing words according to their importance |
| Vocabulary | Collection of unique terms learned by the vectorizer |
| Sparse Matrix | Matrix containing mostly zero values |
| Train-Test Split | Dividing data for training and evaluation |
| Stratified Sampling | Maintaining class proportions across splits |
| Data Leakage | Unwanted use of test information during training |
| LinearSVC | Linear classification algorithm based on SVM |
| Accuracy | Proportion of correct predictions |
| Precision | Correctness of positive predictions |
| Recall | Ability to identify actual positive examples |
| F1-score | Harmonic mean of precision and recall |
| Macro Average | Gives equal importance to every class |
| Weighted Average | Considers the number of examples in every class |
| Class Imbalance | Unequal distribution of classes |
| Class Weighting | Gives more importance to less frequent classes |
| N-grams | Consecutive sequences of words |
| Confusion Matrix | Compares actual and predicted classes |
| Joblib | Saves and loads trained Python objects |

---

# 22. Final Project Status

### Completed

- [x] Dataset loading and inspection
- [x] Exploratory Data Analysis (EDA)
- [x] Genre distribution analysis
- [x] Description length analysis
- [x] Text preprocessing
- [x] Understanding NLP basics
- [x] One-Hot Encoding
- [x] Bag of Words
- [x] TF-IDF
- [x] Train-test split
- [x] TF-IDF vectorization
- [x] LinearSVC model training
- [x] Classification report
- [x] Three model experiments
- [x] Comparison of accuracy, macro F1 and weighted F1
- [x] Understanding class imbalance
- [x] Confusion matrix generation
- [x] Genre-wise recall analysis
- [x] Top 10 confused genre pairs
- [x] Incorrect prediction analysis
- [x] Testing on new movie descriptions
- [x] Saving and loading the model using Joblib
- [x] Testing the loaded model

### Pending / Future Improvements

- [ ] Create a separate validation set for unbiased model selection.
- [ ] Explore further improvements to minority genre performance.
- [ ] Finalise the model after validation.
- [ ] Prepare the final notebook and GitHub documentation.
- [ ] Perform final project cleanup.

---

# 23. Key Project Decisions

1. We are using the labelled training dataset and creating our own internal train-test split.
2. We are using `cleaned_description` as input and `Genre` as the target.
3. Genre labels are cleaned using `.str.strip()` to remove leading and trailing spaces.
4. TF-IDF is fitted only on training data to prevent data leakage.
5. We are using LinearSVC as our classification algorithm.
6. Our main objective is balanced performance across all 27 genres, not simply the highest accuracy.
7. Macro F1 is our primary comparison metric.
8. We selected Experiment 2 as the current candidate for further analysis.
9. We saved both the trained classifier and TF-IDF vectorizer because they are required together for future predictions.
10. We recognise that the current test results may contain selection bias because the same test set was reused during experimentation.

---

## Day 3 Takeaway

A model with higher accuracy is not automatically the best model.

For an imbalanced multiclass classification problem, we must evaluate how well the model performs across individual classes too.

We learned how to convert text into numerical features, train classification models, compare experiments, analyse prediction errors, and save a trained machine learning model for future use.
