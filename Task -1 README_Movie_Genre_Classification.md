# Movie Genre Classification

Predicts a movie's genre from its plot summary / description text using classical NLP and machine learning techniques.

## Overview
Movie genres are often predictable from the language used in plot summaries — certain words, themes, and phrasing patterns repeat across genres (e.g. "wizard," "spaceship," "detective"). This project builds a text classification pipeline that learns these patterns from labeled training data and predicts the genre of unseen plot descriptions.

## Dataset
[IMDB Genre Classification Dataset](https://www.kaggle.com/datasets/hijest/genre-classification-dataset-imdb)

- File used: `train_data.txt`
- Format: `ID ::: TITLE ::: GENRE ::: DESCRIPTION` (colon-delimited text file)

## Tools & Techniques
- **Text vectorization:** TF-IDF (unigrams + bigrams)
- **Classifiers:** Multinomial Naive Bayes, Logistic Regression, Linear SVM
- **Libraries:** pandas, scikit-learn, matplotlib, seaborn, re (text cleaning)

## Methodology
1. Load and clean the raw plot descriptions (lowercase, remove punctuation/digits)
2. Explore genre distribution and plot-length patterns (EDA)
3. Split data into training and validation sets
4. Convert text to TF-IDF feature vectors
5. Train and compare three classifiers
6. Evaluate using accuracy, classification report, and confusion matrix
7. Select the best-performing model
8. Wrap the model in a simple prediction function for new plot summaries

## Summary of Findings
- Genre distribution in the dataset is imbalanced, with some genres (e.g. drama, documentary) far more common than others (e.g. war, western).
- TF-IDF with bigrams captures genre-specific phrasing better than unigrams alone.
- Model accuracy and per-genre performance are detailed in the notebook's evaluation section — see the confusion matrix for which genres are most often confused with each other.

## Report Screenshot
*(Add a screenshot of your notebook's output — e.g. the model comparison bar chart or confusion matrix — here once you've run it with the real dataset.)*

## Notebook
[genre_classification.ipynb](./genre_classification.ipynb)

## How to Run
1. Download `train_data.txt` from the Kaggle link above.
2. Open `genre_classification.ipynb` in Google Colab.
3. Upload `train_data.txt` to the Colab session (folder icon → upload).
4. Run all cells top to bottom.
