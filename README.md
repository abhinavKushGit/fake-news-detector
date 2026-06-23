# Fake News Generator and Detector

This project is a machine learning-based system for fake news detection and adversarial content generation. It uses the WELFake dataset and combines traditional NLP techniques with supervised learning models to classify news articles as real or fake.

A Streamlit application is provided for interactive testing, allowing users to paste news content, view predictions, inspect important contributing words, and generate synthetic fake articles for evaluation purposes.

## Project Structure

```text
fake-news-detector/
├── app/
│   ├── app.py
│   ├── utils.py
│   └── generator.py
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_classical_ml.ipynb
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   └── xgboost_model.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

The project uses the WELFake dataset containing over 72,000 news articles labeled as real or fake.

Dataset processing includes:

* Missing value handling
* Duplicate removal
* Text cleaning
* Stopword removal
* Feature engineering
* Train, validation, and test splitting

## Project Workflow

### 1. Exploratory Data Analysis

Notebook: `01_eda.ipynb`

Performed:

* Dataset inspection
* Class distribution analysis
* Text length analysis
* Frequent word analysis
* Linguistic feature analysis
* Sample article inspection

### 2. Data Preprocessing

Notebook: `02_preprocessing.ipynb`

Performed:

* Data cleaning
* Text normalization
* Stopword removal
* Feature engineering
* Dataset splitting
* Processed dataset generation

### 3. Classical Machine Learning Models

Notebook: `03_classical_ml.ipynb`

Models trained:

* Logistic Regression
* Random Forest
* XGBoost

Features used:

* TF-IDF vectors
* Linguistic features
* Structural text features

Evaluation includes:

* Accuracy
* ROC-AUC
* Classification report
* Confusion matrix
* ROC comparison

The deployed application uses Logistic Regression and XGBoost for inference.

## Streamlit Application

The application provides two main functions:

### Fake News Detection

Users can:

* Enter a title and article text
* Select a model
* View prediction results
* View confidence scores
* Inspect influential words
* Review extracted linguistic features

### Adversarial Article Generation

Users can:

* Generate synthetic fake articles
* Select writing style
* Test generated content against the detector
* Evaluate model robustness

## BERT Experiment

A separate BERT fine-tuning experiment was conducted using Google Colab GPU resources for comparison with the classical machine learning models.

The purpose of this experiment was to compare transformer-based performance against traditional NLP approaches.

The deployed application currently uses Logistic Regression and XGBoost because they provide fast inference, low resource requirements, and simple deployment while maintaining strong performance on the dataset.

## Results

Key outcomes of the project include:

* Successful preprocessing of a large news dataset
* Development of multiple fake news classification models
* Interactive Streamlit-based deployment
* Adversarial content generation for testing
* Model explainability through feature contribution analysis

The system performs well on content similar to the WELFake dataset. Performance may decrease on topics that are significantly different from the training distribution, which is a common limitation of supervised machine learning systems.

## Running the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app/app.py
```


