# Project 1: IMDb Movie Genre Classification
## Day 2 – Exploratory Data Analysis, Text Preprocessing & NLP

---

# 1. Project Overview

### Objective
Build a Machine Learning model that predicts the genre of a movie using its plot description.

### Dataset Information

| Parameter | Details |
|---|---|
| Dataset | IMDb Genre Classification Dataset (Kaggle) |
| File | `train_data.txt` |
| Platform | Google Colab |
| Input Feature (X) | Description |
| Target Variable (y) | Genre |
| Total Records | 54,214 |
| Total Columns | 4 |
| Unique Genres | 27 |

### Libraries Used

- NumPy – Numerical operations
- Pandas – Data manipulation
- Matplotlib – Data visualization
- Seaborn – Statistical visualization
- Scikit-learn – Machine Learning and text vectorization

### Dataset Columns

| Column | Description |
|---|---|
| ID | Unique movie identifier |
| Title | Movie title |
| Genre | Actual movie genre |
| Description | Movie plot description |

---

# PART A: EXPLORATORY DATA ANALYSIS (EDA)

## 2. Loading the Dataset

**Definition:** Loading a dataset means importing data into Python so that we can inspect, manipulate and analyze it.

### Implementation

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

df = pd.read_csv(
    '/content/train_data.txt',
    sep=':::',
    engine='python',
    header=None,
    names=['ID', 'Title', 'Genre', 'Description'],
    skipinitialspace=True
)
```

**Important parameters:**

| Parameter | Purpose |
|---|---|
| `sep=':::'` | Specifies the separator used in the file |
| `engine='python'` | Uses Python's parsing engine |
| `header=None` | Indicates that the file has no header row |
| `names=[]` | Assigns column names |
| `skipinitialspace=True` | Skips spaces immediately after separators |

Successfully loaded the dataset into a Pandas DataFrame.

## 3. Understanding Dataset Structure

### 3.1 Dataset Shape

**Definition:** `shape` returns the number of rows and columns in a DataFrame.

```python
df.shape
```

**Output:**

```python
(54214, 4)
```

Meaning:
- 54,214 rows (records)
- 4 columns (attributes)

### 3.2 Column Names

```python
df.columns
```

**Output:**
- ID
- Title
- Genre
- Description

### 3.3 Viewing Records

**Definition:** `head()` displays the first few rows of a DataFrame. By default, it displays five rows.

```python
df.head()
```

To view specific columns:

```python
df[['Title', 'Genre', 'Description']].head()
```

**Observation:**
- Descriptions are written in natural English.
- They contain uppercase and lowercase letters.
- They contain punctuation marks, apostrophes and hyphens.
- Descriptions have different lengths.

## 4. Checking Missing Values

**Definition:** Missing values are data entries that are empty or unavailable.

Checking missing values is important because incomplete data can affect analysis and model performance.

### Implementation

```python
df.isnull().sum()
```

**Output:**

| Column | Missing Values |
|---|---:|
| ID | 0 |
| Title | 0 |
| Genre | 0 |
| Description | 0 |

**Conclusion:** No missing values were found.

## 5. Genre Distribution Analysis

**Definition:** Genre distribution tells us how many records belong to each genre.

It helps us understand whether the dataset contains a balanced number of examples for every class.

### Implementation

```python
df['Genre'].value_counts()
```

**Dataset contains 27 unique genres.**

Most frequent genres:

| Genre | Records |
|---|---:|
| Drama | 13,613 |
| Documentary | 13,096 |
| Comedy | 7,447 |
| Short | 5,073 |

Least frequent genres:

| Genre | Records |
|---|---:|
| War | 132 |
| News | 181 |
| Game-show | 194 |

### Important Concept: Class Imbalance

**Definition:** Class imbalance occurs when some classes have significantly more records than other classes in a dataset.

**Observation:** Our dataset is imbalanced because genres like Drama and Documentary have many more records than genres like War and News.

This may affect model performance because the model gets more examples of certain genres than others.

## 6. Visualizing Genre Distribution

**Definition:** A bar plot represents categorical data using rectangular bars. The length of each bar indicates the value or frequency of that category.

### Implementation

```python
genre_counts = df['Genre'].value_counts()

plt.figure(figsize=(12, 8))

sns.barplot(
    x=genre_counts.values,
    y=genre_counts.index
)

plt.title("Movie Genre Distribution")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")

plt.show()
```

### Understanding `figsize=(12, 8)`

- 12 = Width in inches.
- 8 = Height in inches.
- We selected this size to accommodate 27 genre labels.

**Observation:** Drama and Documentary have the highest number of records, while War, News and Game-show have comparatively fewer records.

## 7. Checking Duplicate Records

**Definition:** Duplicate records are repeated entries in a dataset.

Duplicates can affect analysis and may cause the model to learn repeated examples.

### 7.1 Complete Duplicate Records

```python
df.duplicated().sum()
```

**Output:** `0`

This checks whether complete rows are repeated.

### 7.2 Duplicate IDs

```python
df['ID'].duplicated().sum()
```

**Output:** `0`

This checks whether any movie ID is repeated.

**Conclusion:** No duplicate rows or duplicate IDs were found.

## 8. Character Length Analysis

**Definition:** Character length analysis measures the number of characters present in each movie description.

It helps us understand the length and variation of textual data.

### Implementation

```python
df['Description'].str.len().describe()
```

### Understanding the Methods

| Method | Definition |
|---|---|
| `.str` | Allows string operations on a Pandas column |
| `.len()` | Counts characters in each string, including spaces and punctuation |
| `.describe()` | Provides statistical information about numerical data |

### Output

| Statistic | Result |
|---|---:|
| Count | 54,214 |
| Mean | 600.45 |
| Std | 446.02 |
| Min | 42 |
| 25% | 325 |
| 50% | 464 |
| 75% | 713 |
| Max | 10,504 |

### Understanding Important Statistics

- **Mean:** Average character length is approximately 600.
- **Median (50%):** Half the descriptions contain 464 characters or fewer.
- **Max:** The longest description contains 10,504 characters.

### Finding the Longest Description

```python
longest_description = df['Description'].str.len().idxmax()

print(df.loc[longest_description, 'Title'])

print(df.loc[longest_description, 'Description'])
```

**Important concepts:**

| Method | Definition |
|---|---|
| `.idxmax()` | Returns the index of the maximum value |
| `.loc[]` | Accesses DataFrame data using row labels and column names |

For example:

- `df.loc[row, 'Title']` retrieves the title from that row.
- `df.loc[row, 'Description']` retrieves its description.

**Result:** The longest description belonged to *East L.A. Marine: The Untold True Story of Guy Gabaldon (2008)*.

## 9. Word Count Analysis

**Definition:** Word count analysis measures the number of words present in each movie description.

Unlike character count, it counts individual words rather than letters, spaces and punctuation.

### Implementation

```python
df['Description'].str.split().str.len().describe()
```

### Understanding the Methods

| Method | Definition |
|---|---|
| `.str.split()` | Splits text into individual words using whitespace |
| `.str.len()` | Counts the number of elements in each resulting list |
| `.describe()` | Provides statistical information |

### Output

| Statistic | Result |
|---|---:|
| Count | 54,214 |
| Mean | 101.91 |
| Std | 76.58 |
| Min | 6 |
| 25% | 55 |
| 50% | 79 |
| 75% | 121 |
| Max | 1,829 |

**Observations:**

- Average description length is approximately 102 words.
- Half the descriptions contain 79 words or fewer.
- The longest description contains 1,829 words.

### Character Count vs Word Count

| Character Count | Word Count |
|---|---|
| Counts individual characters | Counts individual words |
| Includes spaces and punctuation | Splits text using whitespace |
| Uses `.str.len()` | Uses `.str.split().str.len()` |

## 10. Histogram and Bins

### 10.1 What is a Histogram?

**Definition:** A histogram is a graphical representation of the frequency distribution of numerical data using bars.

It helps us understand how numerical values are distributed.

### 10.2 What are Bins?

**Definition:** Bins are groups or intervals into which numerical values are divided in a histogram.

For example:

- Bin 1: 0–100 words
- Bin 2: 100–200 words
- Bin 3: 200–300 words

Each bin represents a range of values, and its bar height represents the number of observations falling within that range.

### Implementation

```python
word_counts = df['Description'].str.split().str.len()

plt.figure(figsize=(10, 5))

plt.hist(word_counts, bins=50)

plt.title("Distribution of Movie Description Word Counts")
plt.xlabel("Number of Words")
plt.ylabel("Number of Descriptions")

plt.show()
```

### Understanding `bins=50`

`bins=50` means Python divides the complete word-count range into 50 intervals.

**Important difference:**

| Bins | X-axis Ticks |
|---|---|
| Groups of data | Labels/numbers on the axis |
| Controlled by `bins=50` | Automatically selected by Matplotlib |
| Determines how data is grouped | Determines which numbers are displayed |

For example:

```python
plt.xticks(range(0, 1900, 100))
```

This changes the X-axis labels to 0, 100, 200, 300, etc.

It does not change the number of bins.

### Histogram Observation

The distribution is right-skewed.

This means:
- Most descriptions have relatively fewer words.
- A few descriptions are exceptionally long.
- The distribution has a longer tail towards the right.

---

# PART B: TEXT PREPROCESSING

## 11. What is Text Preprocessing?

**Definition:** Text preprocessing is the process of cleaning and preparing raw text before providing it to a Machine Learning or NLP model.

Raw text may contain unnecessary punctuation, inconsistent capitalization and extra whitespace.

Preprocessing makes the text more consistent and easier to process.

### 11.1 Preserve Original Descriptions

We keep the original `Description` column unchanged and create a separate column for cleaned text.

This allows us to compare the original and processed descriptions whenever required.

### 11.2 Convert Text to Lowercase

**Definition:** Lowercasing converts all uppercase letters into lowercase letters.

**Why?**

Without lowercasing, words like `Hero`, `HERO` and `hero` may be treated as different words by a text-processing system.

### Implementation

```python
df['cleaned_description'] = df['Description'].str.lower()
```

**Example:**

Before:

```text
A Hero Saves The World
```

After:

```text
a hero saves the world
```

### 11.3 Removing Punctuation

**Definition:** Punctuation removal eliminates special punctuation marks from text while retaining the required characters.

We use Python's `re` module, which provides regular expression operations.

### Implementation

```python
df['cleaned_description'] = df['cleaned_description'].apply(
    lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', x)
)
```

**Understanding the regular expression:**

| Expression | Meaning |
|---|---|
| `a-z` | Lowercase letters |
| `A-Z` | Uppercase letters |
| `0-9` | Numbers |
| `\s` | Whitespace characters |
| `^` inside `[]` | Negation (anything NOT in the specified set) |

`re.sub()` replaces the characters that match the specified pattern.

Here, unwanted punctuation is replaced with an empty string `''`.

**Example:**

Before:

```text
Hello! The hero's back.
```

After:

```text
Hello The heros back
```

### 11.4 Removing Extra Whitespace

**Definition:** Whitespace cleaning removes unnecessary spaces, tabs and newline characters from text.

It ensures that words are separated by a single space.

### Implementation

```python
df['cleaned_description'] = df['cleaned_description'].apply(
    lambda x: " ".join(x.split())
)
```

**Understanding the methods:**

- `.split()` separates text using whitespace and removes unnecessary spacing between resulting words.
- `" ".join()` joins the words back together using a single space.

**Example:**

Before:

```text
"  hero    saves    the   world  "
```

After:

```text
"hero saves the world"
```

### 11.5 Complete Text Preprocessing Code

```python
# Convert to lowercase
df['cleaned_description'] = df['Description'].str.lower()

# Remove punctuation
df['cleaned_description'] = df['cleaned_description'].apply(
    lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', x)
)

# Remove extra whitespace
df['cleaned_description'] = df['cleaned_description'].apply(
    lambda x: " ".join(x.split())
)
```

**Important:** The original `Description` column remains unchanged. All cleaning operations are performed on `cleaned_description`.

---

# PART C: NATURAL LANGUAGE PROCESSING (NLP)

## 12. What is NLP?

**Full Form:** Natural Language Processing

**Definition:** NLP is a field of Artificial Intelligence that enables computers to process, analyze and work with human language.

Examples of NLP applications:

- Chatbots
- Language translation
- Sentiment analysis
- Spam detection
- Text classification

### Why do we need NLP in our project?

Our dataset contains movie descriptions written in natural English.

However, Machine Learning models cannot directly process human-readable text in the same way humans do.

We need to convert the descriptions into numerical features that a model can understand.

### Our Project Pipeline

```text
Movie Description
       ↓
Text Preprocessing
       ↓
Tokenization
       ↓
Vectorization
       ↓
Machine Learning Model
       ↓
Predicted Genre
```

---

## 13. Tokenization

**Definition:** Tokenization is the process of splitting text into smaller units called tokens.

Tokens can be words, characters or subwords, depending on the tokenization technique.

### Implementation

```python
text = "Hero saves the world"

text.split()
```

**Output:**

```python
['Hero', 'saves', 'the', 'world']
```

Here, each word is a token.

**Why is tokenization important?**

It breaks a complete sentence into smaller units so that text can be analyzed and processed.

---

## 14. Vectorization

**Definition:** Vectorization is the process of converting text into numerical representations (vectors) so that Machine Learning algorithms can process it.

Computers and traditional ML algorithms work with numerical data rather than raw human-readable sentences.

Two important text vectorization techniques are:

### 14.1 Bag of Words (BoW)

**Definition:** Bag of Words is a text vectorization technique that represents a document using the frequency (count) of words appearing in it.

It creates a vocabulary of unique words from the documents and counts how frequently each word appears.

**Example:**

Consider three documents:

```python
documents = [
    "hero saves world",
    "villain destroys world",
    "hero fights villain"
]
```

**Step 1: Create vocabulary**

Unique words:

```text
destroys, fights, hero, saves, villain, world
```

**Step 2: Count word occurrences**

| Document | destroys | fights | hero | saves | villain | world |
|---|---:|---:|---:|---:|---:|---:|
| Document 1 | 0 | 0 | 1 | 1 | 0 | 1 |
| Document 2 | 1 | 0 | 0 | 0 | 1 | 1 |
| Document 3 | 0 | 1 | 1 | 0 | 1 | 0 |

Each row represents one document, and each column represents a word.

**Important characteristics:**

- Creates a vocabulary of unique words.
- Counts word occurrences.
- Represents documents numerically.
- Does not understand word meaning or context.
- Ignores word order.

### 14.2 One-Hot Encoding vs Bag of Words

| One-Hot Encoding | Bag of Words |
|---|---|
| Represents an individual category or word using binary values | Represents an entire document using word counts |
| Uses 0 and 1 | Uses word frequencies |
| Each category gets a separate binary representation | Each document gets a frequency vector |

**Label Encoding:** Assigns numerical labels to categories.

### 14.3 TF-IDF (Term Frequency – Inverse Document Frequency)

**Definition:** TF-IDF is a text vectorization technique that assigns importance scores to words based on how frequently they appear in a document and how rare they are across the entire collection of documents.

Unlike simple Bag of Words, TF-IDF does not only count word occurrences. It also considers how common or rare a word is across all documents.

It has two components:

#### A. TF – Term Frequency

**Definition:** Term Frequency measures how frequently a word appears in a particular document.

A word appearing more frequently in a document can receive a higher TF score.

#### B. IDF – Inverse Document Frequency

**Definition:** Inverse Document Frequency measures how rare or common a word is across the entire collection of documents.

- Common words generally receive lower IDF scores.
- Rare words generally receive higher IDF scores.

#### TF-IDF Formula

\[
TF\text{-}IDF = TF \times IDF
\]

**Example:**

Consider movie descriptions:

- A common word appearing in almost every movie description may receive a lower score.
- A distinctive word appearing in fewer descriptions may receive a higher score.

**Important:** TF-IDF measures statistical importance, not actual meaning or understanding of words.

### Bag of Words vs TF-IDF

| Bag of Words | TF-IDF |
|---|---|
| Uses word frequency | Uses word frequency and inverse document frequency |
| Counts word occurrences | Assigns importance scores |
| Common words can have high counts | Common words generally receive lower IDF |
| Does not consider word importance across documents | Considers word importance across documents |

---

# PART D: TF-IDF IMPLEMENTATION USING SCIKIT-LEARN

## 15. TfidfVectorizer

**Definition:** `TfidfVectorizer` is a Scikit-learn class that converts a collection of text documents into numerical TF-IDF feature vectors.

It automatically:
- Learns the vocabulary.
- Calculates IDF values.
- Converts documents into TF-IDF vectors.

### 15.1 Importing TfidfVectorizer

```python
from sklearn.feature_extraction.text import TfidfVectorizer
```

### 15.2 Creating a Toy Dataset

We first use a small example to understand TF-IDF before applying it to our actual IMDb dataset.

```python
documents = [
    "hero saves world",
    "villain destroys world",
    "hero fights villain"
]
```

### 15.3 Creating the Vectorizer

```python
tfidf = TfidfVectorizer()
```

This creates an instance of the `TfidfVectorizer` class.

### 15.4 Applying TF-IDF

```python
X_tfidf = tfidf.fit_transform(documents)
```

This performs two operations:

1. Learns the vocabulary and IDF values from the documents.
2. Converts the documents into numerical TF-IDF vectors.

### 15.5 Important Methods

| Method | Definition |
|---|---|
| `fit()` | Learns the vocabulary and IDF values from the training text |
| `transform()` | Converts text into numerical vectors using the already learned vocabulary and IDF values |
| `fit_transform()` | Performs both fitting and transformation together |

---

## 16. Understanding TF-IDF Output

**Current learning stage:** Practical interpretation of TF-IDF output is in progress.

The following commands will help us inspect the vectorizer.

### 16.1 Displaying the Vocabulary

```python
tfidf.get_feature_names_out()
```

**Definition:** Returns the list of unique words learned by the vectorizer.

### 16.2 Checking Matrix Shape

```python
X_tfidf.shape
```

**Definition:** Returns the number of documents and the number of unique vocabulary features.

### 16.3 Viewing TF-IDF Values

```python
X_tfidf.toarray()
```

Converts the sparse matrix into a regular dense NumPy array so that we can inspect the numerical values.

### 16.4 Understanding Sparse Matrix

**Definition:** A sparse matrix is a matrix in which most values are zero.

In text vectorization, each document contains only a small portion of the complete vocabulary.

Therefore, most word-document combinations have zero values.

Storing all these zeros requires unnecessary memory. Sparse matrices store non-zero values efficiently.

**Why is it useful?**

- Saves memory.
- Handles large vocabularies efficiently.
- Makes text vectorization practical for large datasets.

---

# PART E: TRAINING PREPARATION

## 17. Understanding Data Leakage

**Definition:** Data leakage occurs when information from the testing dataset is unintentionally used during model training.

This can result in misleading evaluation scores because the model or preprocessing process has already learned information from the test data.

### Why is Data Leakage Important in TF-IDF?

When using TF-IDF, the vectorizer learns:
- Vocabulary
- IDF values

If we fit the vectorizer on the entire dataset before splitting, it also learns information from the testing descriptions.

This causes data leakage.

### Correct Workflow

**Step 1: Split the dataset**

Separate input descriptions and target genres into training and testing sets.

**Step 2: Fit TF-IDF on training data only**

```python
tfidf.fit(X_train)
```

The vectorizer learns vocabulary and IDF values only from training descriptions.

**Step 3: Transform training data**

```python
X_train_tfidf = tfidf.transform(X_train)
```

**Step 4: Transform testing data**

```python
X_test_tfidf = tfidf.transform(X_test)
```

The same fitted vectorizer is used for testing data.

**Step 5: Train the ML model**

Use the transformed training features and corresponding genre labels to train the classifier.

**Important rule:**

- Use `fit_transform()` on training data.
- Use only `transform()` on testing data.
- Never fit the vectorizer separately on testing data.

---

# 18. Overall Project Workflow

```text
IMDb Dataset
     ↓
Dataset Loading
     ↓
Exploratory Data Analysis
     ↓
Text Preprocessing
     ↓
Tokenization
     ↓
Train-Test Split
     ↓
TF-IDF Vectorization
     ↓
Model Training
     ↓
Genre Prediction
     ↓
Model Evaluation
```

---

# 19. Project Progress Tracker

| Task | Status |
|---|---|
| Dataset loading | Completed |
| Check shape and columns | Completed |
| Check missing values | Completed |
| Genre distribution | Completed |
| Visualize genre distribution | Completed |
| Check duplicate records | Completed |
| Inspect descriptions | Completed |
| Character length analysis | Completed |
| Word count analysis | Completed |
| Histogram | Completed |
| Text preprocessing | Completed |
| NLP foundations | Completed |
| Tokenization concept | Completed |
| Bag of Words concept | Completed |
| One-Hot Encoding comparison | Completed |
| TF-IDF concept | Completed |
| TfidfVectorizer introduction | Completed |
| Practical TF-IDF output interpretation | In Progress |
| Train-test split | Pending |
| Actual dataset vectorization | Pending |
| Model training | Pending |
| Predictions | Pending |
| Model evaluation | Pending |
| Final project documentation | Pending |

---

# 20. Next Steps

1. Understand `get_feature_names_out()`.
2. Understand `X_tfidf.shape`.
3. Interpret `X_tfidf.toarray()`.
4. Understand sparse matrices practically.
5. Perform train-test split.
6. Apply TF-IDF to the actual IMDb descriptions.
7. Train a baseline classification model.
8. Generate genre predictions.
9. Evaluate model performance.

**Project Deadline:** 2 days for Project 1.

**Current Stopping Point:** Understanding the practical output of `TfidfVectorizer` using the three-document toy dataset.

**Next Goal:** Complete TF-IDF output interpretation and move towards actual dataset vectorization and baseline model training.
