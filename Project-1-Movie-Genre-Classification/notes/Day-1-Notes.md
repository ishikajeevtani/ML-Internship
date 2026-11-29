Movie Genre Classification — Day 1 Notes
Day 1 completed
Beginner level

1. Project introduction
Project: Movie Genre Classification


Objective: Build a Machine Learning model that predicts a movie's genre using its plot description.

Example:
- Input: A detective investigates a mysterious murder.
- Expected output: Crime / Thriller.
Type of ML problem: Text Classification.
- Classification means predicting a category.
- Text classification means predicting a category using textual information.
- Our dataset may involve multi-class or multi-label classification. We'll verify this before selecting our final approach.
2. Tools and libraries
We're using Google Colab, not Anaconda or a local Python environment.
Library	Purpose
NumPy	Numerical operations
Pandas	Data manipulation and analysis
Matplotlib	Data visualisation
Seaborn	Statistical visualisation
Scikit-learn	Machine Learning algorithms

Importing libraries
import numpy as npimport pandas as pdimport matplotlib.pyplot as pltimport seaborn as snsimport sklearn



Important concepts:
- import brings a library into our program.
- as provides a shorter alias.
- pd is the alias for Pandas.
- We don't need to import the same library repeatedly in every cell.
- If the Colab runtime restarts, we must execute the import cell again.
3. Understanding the dataset
Our Kaggle dataset contains four files:
File	Purpose
train_data.txt	Movie descriptions with actual genres
test_data.txt	Movie descriptions for prediction
test_data_solution.txt	Actual genres corresponding to test data
description.txt	Dataset documentation

Training data: Used to teach our model.

Testing data: Used to evaluate predictions on unseen examples.

Test solution: Contains the correct answers for comparison.

We must not use test solutions to train our model.
4. Understanding delimiters
Delimiter: A character or sequence of characters that separates different pieces of information in a file.

Common examples:

| Delimiter | Meaning |
|---|---|
| , | Comma |
| ; | Semicolon |
| \t | Tab |
| | | Pipe |
| ::: | Custom separator |

Our dataset uses :::.

Example:
1 ::: Oscar et la dame rose (2009) ::: drama ::: Movie description...


This separates four pieces of information:
1. ID
2. Title
3. Genre
4. Description
Initially, we used sep='\t', which was incorrect because our dataset uses :::.
5. Understanding Pandas DataFrame
A DataFrame is a two-dimensional tabular data structure containing rows and columns.

Example:
ID	Title	Genre	Description
1	Oscar et la dame rose	Drama	Movie plot
2	Cupid	Thriller	Movie plot

Think of it as a table in Excel.
6. Loading our dataset
Our code:
df = pd.read_csv(    '/content/train_data.txt',    sep=':::',    engine='python',    header=None,    names=['ID', 'Title', 'Genre', 'Description'],    skipinitialspace=True)print(df.head())



Explanation of every parameter:
Parameter	Meaning
df	Variable storing our DataFrame
pd.read_csv()	Reads a file into a DataFrame
/content/	Directory where Colab stores uploaded files
sep=':::'	Specifies the separator
engine='python'	Uses Pandas' Python parsing engine
header=None	Tells Pandas that the file has no header row
names=[...]	Assigns column names manually
skipinitialspace=True	Skips spaces immediately after delimiters
df.head()	Displays the first five rows

Why /content/?
Google Colab runs code on a remote virtual machine.

Uploaded files are generally stored inside /content/.

We can check our current working directory using:
import osprint(os.getcwd())



os stands for Operating System.

The os module allows Python to interact with the file system.

Useful functions:
os.getcwd()                       # Current directoryos.listdir('/content')            # Files and foldersos.mkdir('folder_name')           # Create folderos.path.exists('/content/file')   # Check file existence



7. Understanding our DataFrame output
Our DataFrame has four columns:
Column	Meaning
ID	Movie identification number
Title	Movie name
Genre	Actual movie genre
Description	Movie plot

Important distinction:
- Index: Pandas automatically assigns row numbers starting from 0.
- ID: Original identification number provided by the dataset.
The Description column appeared below the other columns because the DataFrame was too wide to fit within the available display width.

This was only a display issue, not a dataset problem.

We can adjust display settings:
pd.set_option('display.max_columns', None)pd.set_option('display.width', 200)pd.set_option('display.max_colwidth', 50)



8. Our ML input and output
This is one of the most important concepts from today.
Term	Our project
X (Input feature)	Description
y (Target variable)	Genre

Our model will learn patterns from movie descriptions and use them to predict genres.

We won't initially use ID or Title as model inputs.
9. Important concepts learned today
- Dataset
- Training data
- Testing data
- Actual labels
- Classification
- Text classification
- Delimiter
- DataFrame
- Index
- Current working directory
- Operating System (os)
- Input features (X)
- Target variable (y)
- read_csv()
- head()

10. Our current project status
Day 1 progress
Completed



Day 1 learning checklist, not overall project completion.
- [x] Google Colab setup
- [x] Library imports
- [x] Dataset downloaded and organised
- [x] Dataset loaded using Pandas
- [x] Four columns identified
- [x] Input and target understood
