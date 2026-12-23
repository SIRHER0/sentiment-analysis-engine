# 🎬 Sentiment Analysis Engine

### End-to-End NLP & Machine Learning Project

A binary sentiment analysis system that classifies IMDB movie reviews as **Positive** or **Negative** using three classical machine learning algorithms and an interactive Streamlit web application.

The project demonstrates a complete machine learning workflow, including dataset validation, text preprocessing, TF-IDF feature extraction, model training, hyperparameter tuning, evaluation, and interactive predictions.

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [System Architecture](#-system-architecture)
4. [Dataset](#-dataset)
5. [Text Preprocessing](#-text-preprocessing)
6. [Feature Extraction](#-feature-extraction-tf-idf)
7. [Model Training](#-model-training)
8. [Evaluation Results](#-evaluation-results)
9. [Project Structure](#-project-structure)
10. [Installation](#-installation)
11. [Usage](#-usage)
12. [Web Application](#-web-application)
13. [Limitations](#-limitations)
14. [Future Improvements](#-future-improvements)
15. [Tech Stack](#-tech-stack)

---

## 🧠 Overview

The Sentiment Analysis Engine is a Natural Language Processing (NLP) application designed to analyze movie reviews and determine whether their sentiment is positive or negative.

The system uses three machine learning models:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)

Instead of relying on a single classifier, the application allows users to compare predictions and performance across all three models.

The project covers the following stages:

1. Dataset loading and validation.
2. Text cleaning and normalization.
3. Duplicate review removal.
4. TF-IDF feature extraction.
5. Model training and hyperparameter tuning.
6. Evaluation on an independent test set.
7. Single-review and batch predictions through a web interface.

---

## ✨ Key Features

- **Single Review Prediction:** Enter a movie review and receive predictions from all three models.
- **Confidence Scores:** View the predicted class probability for each model.
- **Model Comparison:** Compare Logistic Regression, Naive Bayes, and Linear SVM.
- **Evaluation Dashboard:** Explore model performance using evaluation metrics and charts.
- **Confusion Matrices:** Examine classification errors for each model.
- **Batch Prediction:** Upload a CSV file containing multiple reviews and download the prediction results.
- **Data Validation:** Validate dataset columns, sentiment labels, missing values, and duplicate reviews.
- **Reproducible Training:** Retrain all models using a consistent training pipeline.

---

## 🏗️ System Architecture

The project follows an end-to-end machine learning workflow:

**IMDB Dataset → Data Validation → Text Preprocessing → Train/Test Split → TF-IDF Feature Extraction → Model Training & Hyperparameter Tuning →  Model Evaluation → Saved Models → Prediction Engine →              Streamlit Application**

The three classifiers are trained using the same dataset preparation and feature extraction approach.

Each trained model is saved as a complete scikit-learn Pipeline containing:

- A TF-IDF vectorizer.
- A trained machine learning classifier.

This ensures that the same feature extraction configuration is applied during both training and prediction.

The Streamlit application uses the saved pipelines to provide:

- Single-review predictions.
- Batch predictions.
- Model performance comparisons.
- Evaluation reports and confusion matrices.

---

## 📊 Dataset

The project uses the **IMDB Dataset of 50K Movie Reviews**, a binary sentiment classification dataset containing movie reviews labeled as positive or negative.

### Dataset Source

The dataset is publicly available on Kaggle:

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

Download the CSV file and place it at:

`data/raw/imdb_dataset.csv`

### Dataset Information

| Property | Value |
|---|---:|
| Dataset | IMDB Movie Reviews |
| Original reviews | 50,000 |
| Original columns | `review`, `sentiment` |
| Original positive reviews | 25,000 |
| Original negative reviews | 25,000 |
| Missing required values | 0 |
| Duplicate normalized reviews removed | 424 |
| Final dataset size | 49,576 |
| Final positive reviews | 24,881 |
| Final negative reviews | 24,695 |

### Dataset Format

The CSV file must contain two columns:

| Column | Description |
|---|---|
| `review` | Movie review text |
| `sentiment` | Sentiment label: `positive` or `negative` |

### Dataset Preparation

The downloaded dataset should be placed at:

`data/raw/imdb_dataset.csv`

Before training, the data loader performs the following operations:

- Checks that the required columns exist.
- Removes rows with missing required values.
- Normalizes sentiment labels.
- Rejects unsupported sentiment labels.
- Applies text preprocessing.
- Removes empty reviews.
- Checks for conflicting labels among duplicate normalized reviews.
- Removes duplicate normalized reviews.

After cleaning, the final dataset contains **49,576 reviews**.

The original dataset is not included in the repository because of its file size. It must be downloaded separately.

---

## 🧹 Text Preprocessing

Implemented in `src/preprocessing.py`.

The preprocessing function applies the following operations:

1. **Input Validation:** Non-string values are converted into empty strings.
2. **HTML Entity Decoding:** Converts encoded HTML characters into readable text.
3. **Lowercasing:** Converts text to lowercase.
4. **HTML Tag Removal:** Removes HTML tags commonly found in IMDB reviews.
5. **URL Removal:** Removes web links.
6. **Contraction Expansion:** Expands common negation contractions.
7. **Negation Preservation:** Keeps negation words such as `not`.
8. **Punctuation Removal:** Replaces punctuation with spaces.
9. **Digit Removal:** Removes numerical characters.
10. **Whitespace Normalization:** Removes unnecessary spaces.

### Contraction Examples

| Original | Processed |
|---|---|
| `don't` | `do not` |
| `isn't` | `is not` |
| `wasn't` | `was not` |
| `can't` | `can not` |

### Why Preserve Negation?

Negation can completely change the meaning of a review.

For example:

- This movie is good.
- This movie is not good.

Removing the word `not` could make these two reviews appear much more similar than they actually are.

For this reason, the preprocessing pipeline preserves negation words and expands common negation contractions instead of removing them.

---

## 🔢 Feature Extraction: TF-IDF

Machine learning algorithms require numerical input rather than raw text.

The project uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to transform movie reviews into numerical feature vectors.

The vectorizer is configured with the following parameters:

| Parameter | Value | Purpose |
|---|---|---|
| `max_features` | 50,000 | Limits the vocabulary size |
| `ngram_range` | (1, 2) | Uses unigrams and bigrams |
| `min_df` | 2 | Ignores terms appearing in fewer than two documents |
| `max_df` | 0.95 | Ignores terms appearing in more than 95% of documents |
| `sublinear_tf` | True | Applies logarithmic term-frequency scaling |

### Why Use Bigrams?

Unigrams represent individual words, while bigrams represent two consecutive words.

For example:

- Unigrams: `good`, `movie`
- Bigrams: `good movie`, `not good`

Bigrams help the models capture short expressions where word order and neighboring words matter.

---

## 🤖 Model Training

Three machine learning algorithms are trained and evaluated using scikit-learn.

### 1. Logistic Regression

A linear classification algorithm that estimates the probability of a review belonging to a sentiment class.

Hyperparameter search:

`C = [0.1, 1.0, 10.0]`

### 2. Multinomial Naive Bayes

A probabilistic classification algorithm commonly used for text classification.

Hyperparameter search:

`alpha = [0.1, 0.5, 1.0]`

### 3. Linear Support Vector Machine (SVM)

A Support Vector Machine that learns a decision boundary separating positive and negative reviews.

The model uses `CalibratedClassifierCV` to obtain probability estimates.

Hyperparameter search:

`C = [0.1, 1.0, 10.0]`

### Training Configuration

| Setting | Value |
|---|---|
| Train/test split | 80% / 20% |
| Random state | 42 |
| Cross-validation folds | 3 |
| Hyperparameter tuning | GridSearchCV |
| Scoring metric | Macro F1 |
| Parallel jobs | 1 |
| Training samples | 39,660 |
| Test samples | 9,916 |

### Preventing Data Leakage

The TF-IDF vectorizer and classifier are placed inside a single scikit-learn Pipeline.

GridSearchCV evaluates the complete Pipeline during cross-validation. This ensures that the vectorizer learns its vocabulary from each training fold rather than using information from its validation fold.

After hyperparameter selection, GridSearchCV refits the best Pipeline on the complete training set.

The selected models are then evaluated on the independent test set.

### Saved Models

The trained models are saved using Joblib:

- `models/logistic_regression.pkl`
- `models/naive_bayes.pkl`
- `models/linear_svm.pkl`

Each file contains the complete trained Pipeline, including its TF-IDF vectorizer and classifier.

---

## 📈 Evaluation Results

All three models are evaluated using the same independent test set containing **9,916 reviews**.

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | Macro F1 | CV Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 91.46% | 90.78% | 92.36% | 91.56% | 91.46% | 90.81% |
| Naive Bayes | 88.79% | 88.11% | 89.77% | 88.93% | 88.78% | 88.34% |
| Linear SVM | 91.42% | 90.95% | 92.06% | 91.50% | 91.42% | 90.93% |

### Understanding the Results

- **Logistic Regression** achieved the highest test accuracy, recall, F1-score, and Macro F1.
- **Linear SVM** achieved the highest precision and cross-validation Macro F1.
- **Naive Bayes** provides a useful probabilistic baseline, although its performance is lower than the other two models.

The performance difference between Logistic Regression and Linear SVM is small.

### Evaluation Metrics

The project reports the following metrics:

- **Accuracy:** The proportion of all predictions that are correct.
- **Precision:** The proportion of positive predictions that are actually positive.
- **Recall:** The proportion of actual positive reviews correctly identified.
- **F1-Score:** The harmonic mean of precision and recall.
- **Macro F1:** The average F1-score across both sentiment classes, giving each class equal weight.
- **CV Macro F1:** The average Macro F1 obtained during cross-validation.

**Note:** Precision, Recall, and F1-Score in the comparison table use the positive class as the target class. Macro F1 summarizes performance across both classes.

### Evaluation Artifacts

Training generates the following files:

- `outputs/logistic_regression_classification_report.txt`
- `outputs/naive_bayes_classification_report.txt`
- `outputs/linear_svm_classification_report.txt`
- `outputs/logistic_regression_confusion_matrix.png`
- `outputs/naive_bayes_confusion_matrix.png`
- `outputs/linear_svm_confusion_matrix.png`
- `outputs/model_comparison.csv`
- `outputs/training_metadata.json`

These artifacts provide detailed information about model performance and are used by the evaluation dashboard.

---

## 📂 Project Structure

The main project structure is organized as follows:

- `app/`
  - `streamlit_app.py` — Main Streamlit application.
  - `evaluation_dashboard.py` — Model evaluation dashboard.
- `src/`
  - `config.py` — Project paths and configuration.
  - `data_loader.py` — Dataset loading and validation.
  - `preprocessing.py` — Text preprocessing functions.
  - `trainer.py` — Model training and hyperparameter tuning.
  - `evaluation.py` — Model evaluation utilities.
  - `predictor.py` — Prediction interface for saved models.
  - `utils.py` — Shared utility functions.
- `data/`
  - `raw/` — Downloaded dataset location.
- `models/`
  - `logistic_regression.pkl` — Trained Logistic Regression pipeline.
  - `naive_bayes.pkl` — Trained Multinomial Naive Bayes pipeline.
  - `linear_svm.pkl` — Trained calibrated Linear SVM pipeline.
- `outputs/` — Evaluation reports, confusion matrices, comparison results, and training metadata.
- `screenshots/` — Screenshots of the Streamlit application.
- `main.py` — Entry point for training all models.
- `requirements.txt` — Python dependencies.
- `README.md` — Project documentation.

---

## ⚙️ Installation

### Prerequisites

- Python 3.11
- pip
- Git

### 1. Clone the Repository

`git clone https://github.com/SIRHER0/sentiment-analysis-engine.git`

Navigate into the project directory:

`cd sentiment-analysis-engine`

### 2. Create a Virtual Environment

`python3.11 -m venv .venv`

Activate it:

`source .venv/bin/activate`

### 3. Upgrade pip

`python -m pip install --upgrade pip`

### 4. Install Dependencies

`python -m pip install -r requirements.txt`

### 5. Prepare the Dataset

Ensure the dataset exists at:

`data/raw/imdb_dataset.csv`

If it is not included in your local project copy, download the IMDB Dataset of 50K Movie Reviews from Kaggle and place the CSV file at that location.

---

## 🚀 Usage

### 1. Train All Models

From the project root directory, run:

`python main.py`

This command runs `main.py` to:

1. Loads and validates the dataset.
2. Preprocesses the reviews.
3. Removes duplicate normalized reviews.
4. Splits the data into training and test sets.
5. Builds TF-IDF and classifier Pipelines.
6. Tunes model hyperparameters using GridSearchCV.
7. Evaluates the selected models.
8. Saves trained Pipelines and evaluation artifacts.

Training all three models takes several minutes depending on the computer.

### 2. Launch the Streamlit Application

Run:

`python -m streamlit run app/streamlit_app.py`

Open the application in your browser:

`http://localhost:8501`

---

## 🖥️ Web Application

The Streamlit application contains four main sections.

### 1. Single Review Analysis

Enter a movie review and receive predictions from:

- Logistic Regression
- Naive Bayes
- Linear SVM

The application displays the predicted sentiment and its confidence score for each model.

### 2. Model Evaluation

Explore the performance of the trained models through:

- Accuracy
- Precision
- Recall
- F1-Score
- Macro F1
- Cross-validation Macro F1
- Model comparison charts
- Confusion matrices

The dashboard reads the generated evaluation artifacts from the `outputs/` directory.

### 3. Batch Prediction

Upload a CSV file containing a column named `review`.

The application:

- Reads the uploaded CSV.
- Allows encoding and separator selection.
- Validates review values.
- Runs predictions using all three models.
- Preserves the input rows.
- Reports skipped or failed rows.
- Provides a downloadable CSV containing the predictions.

#### Batch Upload Limits

| Setting | Limit |
|---|---|
| Maximum file size | 10 MB |
| Maximum number of rows | 5,000 |
| Required column | `review` |

### 4. Model Information

View information about the three machine learning models used in the project.

---

## ⚠️ Limitations

The current system has several limitations:

1. **Binary Classification:** The models classify reviews as Positive or Negative. There is no Neutral class.
2. **English Dataset:** The system is trained on English-language movie reviews and is not designed for multilingual sentiment analysis.
3. **Domain Specificity:** The training dataset contains movie reviews, so performance may differ on reviews from other domains.
4. **Confidence Interpretation:** Confidence scores are model probability estimates, not guarantees that a prediction is correct.
5. **Context and Sarcasm:** Classical TF-IDF-based models may struggle with sarcasm, complex context, and subtle language.
6. **Dataset Dependence:** Prediction quality depends on the quality and representativeness of the training dataset.

---

## 🔮 Future Improvements

Potential extensions include:

- Adding a Neutral sentiment class.
- Comparing classical machine learning models with transformer-based models such as BERT or DistilBERT.
- Supporting additional languages.
- Improving sarcasm and contextual sentiment detection.
- Adding automated unit and integration tests.
- Deploying the application to a cloud platform.
- Adding a REST API as a separate, fully tested application component.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Machine Learning | scikit-learn |
| Data Processing | pandas |
| Feature Extraction | TF-IDF |
| Model Serialization | Joblib |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Experimentation | Jupyter Notebook |

---

## 👨‍💻 Project

**Sentiment Analysis Engine**

An end-to-end NLP and machine learning project demonstrating how text data can be processed, transformed into numerical features, classified using multiple algorithms, and presented through an interactive web application.