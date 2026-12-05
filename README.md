# Disaster Tweet Classification Using NLP

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify tweets into two categories:

- **Disaster:** Tweets related to real disaster events.
- **Non-Disaster:** Tweets that are not related to real disaster events.

The project implements an end-to-end machine learning workflow, including exploratory data analysis, text preprocessing, feature engineering, sentiment analysis, model training, cross-validation, hyperparameter tuning, robustness testing, and deployment through a Flask web application.

## Live Demo

**[Disaster Tweet Classification — Live Application](https://disaster-tweet-classification-nlp.onrender.com)**

The application is hosted on Render. The free service may take longer to respond after periods of inactivity.

## Dataset

| Attribute | Description |
|---|---|
| Dataset | Disaster Tweets |
| Total Records | 7,613 |
| Original Columns | 5 |
| Non-Disaster Tweets | 4,342 |
| Disaster Tweets | 3,271 |
| Training Records | 6,090 |
| Testing Records | 1,523 |
| Training Ratio | 80% |
| Testing Ratio | 20% |

### Dataset Columns

- `id`: Unique tweet identifier.
- `keyword`: Disaster-related keyword.
- `location`: Reported tweet location.
- `text`: Original tweet content.
- `target`: Classification label.

### Target Classes

- `0` — Non-Disaster
- `1` — Disaster

**Dataset Note:** The project instructions mention 10,000 tweets, but the supplied dataset contains 7,613 records.

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TextBlob
- TF-IDF Vectorization
- Logistic Regression
- Multinomial Naive Bayes
- Random Forest
- Flask
- HTML and CSS
- Joblib
- Git and GitHub
- Render

## Project Workflow

1. Data loading and exploration
2. Missing value analysis
3. Target class distribution analysis
4. Disaster keyword frequency analysis
5. Disaster phrase frequency analysis
6. Tweet length analysis
7. Sentiment analysis
8. Additional numerical feature extraction
9. Text cleaning and tokenization
10. Stratified train-test splitting
11. TF-IDF feature extraction
12. Model training and comparison
13. Five-fold cross-validation
14. Hyperparameter tuning
15. Enhanced feature engineering experiment
16. Final model evaluation
17. Confusion matrix, ROC and precision-recall analysis
18. Robustness testing
19. Model serialization
20. Flask application development and deployment

## Exploratory Data Analysis

The exploratory data analysis includes:

- Dataset structure and statistical summaries
- Missing value identification
- Target class distribution
- Frequent disaster-related keywords
- Top 15 disaster-related bigrams
- Tweet length distribution
- Sentiment polarity and subjectivity
- Hashtag and user mention analysis

## Feature Engineering

The primary text representation uses TF-IDF vectorization with up to 10,000 features.

An additional experiment was conducted using the following numerical features:

| Feature | Description |
|---|---|
| Sentiment Polarity | Estimated positive or negative sentiment |
| Sentiment Subjectivity | Estimated subjectivity of the tweet |
| Hashtag Count | Number of hashtags |
| Mention Count | Number of user mentions |
| Word Count | Number of words |
| Character Count | Number of characters |

All six numerical features were validated and contained no missing values.

### Sentiment Analysis Results

| Feature | Non-Disaster | Disaster |
|---|---:|---:|
| Average Polarity | 0.070622 | 0.018631 |
| Average Subjectivity | 0.323823 | 0.265129 |

Disaster tweets demonstrated lower average sentiment polarity and subjectivity than non-disaster tweets.

### Additional Feature Analysis

| Feature | Non-Disaster | Disaster |
|---|---:|---:|
| Average Hashtags | 0.3892 | 0.5032 |
| Average Mentions | 0.4205 | 0.2721 |
| Average Word Count | 14.70 | 15.17 |
| Average Character Count | 96.30 | 108.83 |

Disaster tweets were generally longer and contained more hashtags, while non-disaster tweets contained more user mentions.

## Machine Learning Models

The following classification algorithms were evaluated:

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest
- Hyperparameter-Tuned Logistic Regression

### Original Model Cross-Validation Results

| Model | Mean F1-Score | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.7401 | 0.0137 |
| Multinomial Naive Bayes | 0.7161 | 0.0177 |
| Random Forest | 0.7060 | 0.0170 |

### Original Model Test F1-Scores

| Model | F1-Score |
|---|---:|
| Logistic Regression | 0.7720 |
| Tuned Logistic Regression | 0.7676 |
| Multinomial Naive Bayes | 0.7557 |
| Random Forest | 0.7208 |

## Enhanced Feature Engineering Experiment

An additional experiment investigated whether combining TF-IDF with sentiment and numerical features could improve classification performance.

The experiment used:

- ColumnTransformer
- TfidfVectorizer
- StandardScaler
- Scikit-learn Pipeline
- Logistic Regression
- Stratified Five-Fold Cross-Validation

Preprocessing was fitted within each cross-validation fold to reduce data leakage.

### Experimental Cross-Validation Results

| Model | Mean F1-Score | Standard Deviation |
|---|---:|---:|
| TF-IDF Only | 0.734376 | 0.006896 |
| TF-IDF + Numerical Features | 0.733424 | 0.011850 |

### Experimental Test Results

| Metric | TF-IDF Only | Enhanced Model |
|---|---:|---:|
| Accuracy | 0.8188 | 0.8096 |
| Precision | 0.8449 | 0.8204 |
| Recall | 0.7080 | 0.7125 |
| F1-Score | 0.7704 | 0.7627 |
| ROC-AUC | 0.8706 | 0.8655 |

### Experimental Conclusion

The additional numerical features slightly improved recall but did not improve the average cross-validation F1-score.

The TF-IDF-only approach was preferred in this experiment because of its slightly higher mean F1-score, lower variation across validation folds, and simpler feature requirements.

The small performance difference does not establish statistical superiority.

These experimental models are separate from the original saved Logistic Regression model used by the Flask application.

## Final Saved Model Performance

The original Logistic Regression model was retained for the Flask application.

The following metrics were calculated using the saved model and its corresponding TF-IDF vectorizer.

| Metric | Score |
|---|---:|
| Accuracy | 82.01% |
| Precision | 84.67% |
| Recall | 70.95% |
| F1-Score | 77.20% |
| ROC-AUC | 86.89% |
| Average Precision | 86.65% |

### Confusion Matrix

| Actual / Predicted | Non-Disaster | Disaster |
|---|---:|---:|
| Non-Disaster | 785 | 84 |
| Disaster | 190 | 464 |

- True Negatives: 785
- False Positives: 84
- False Negatives: 190
- True Positives: 464
- Correct Predictions: 1,249
- Incorrect Predictions: 274

The notebook includes the final confusion matrix, ROC curve, and precision-recall curve.

## Robustness Testing

The saved model was evaluated using 20 manually labelled examples covering different language patterns.

| Category | Correct Predictions | Accuracy |
|---|---:|---:|
| Clear Disaster Tweets | 5/5 | 100% |
| Clear Non-Disaster Tweets | 5/5 | 100% |
| Metaphorical Language | 4/5 | 80% |
| Slang, Hashtags and Abbreviations | 5/5 | 100% |
| Overall | 19/20 | 95% |

The model incorrectly classified the sentence "That exam was a complete disaster." as a disaster-related tweet.

This illustrates the limitations of TF-IDF-based models when interpreting metaphorical language.

The robustness result is based on a small manually created sample and does not replace the original test accuracy of 82.01%.

## Web Application

The Flask web application allows users to enter tweet content and receive one of two predictions:

- Disaster
- Non-Disaster

### Application Workflow

User Input → Text Preprocessing → TF-IDF Transformation → Logistic Regression → Classification Result

## Installation and Local Execution

### Clone the Repository

```bash
git clone https://github.com/mahimathorecha/disaster-tweet-classification-nlp.git
cd disaster-tweet-classification-nlp
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the Flask Application

```bash
python App/app.py
```

Open the following address in your browser:

http://127.0.0.1:5000

## Project Structure

```text
P7/
|
|-- App/
|   |-- app.py
|   |-- templates/
|       |-- index.html
|
|-- Dataset/
|   |-- disaster_tweets.csv.xlsx
|
|-- Models/
|   |-- logistic_regression_model.pkl
|   |-- tfidf_vectorizer.pkl
|
|-- Notebooks/
|   |-- 01_data_exploration.ipynb
|
|-- Reports/
|   |-- project_report.md
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## Duplicate-Aware Validation

A final dataset quality audit was performed to investigate potential data leakage caused by identical cleaned tweets appearing in both training and testing datasets.

### Duplicate Analysis

| Metric | Result |
|---|---:|
| Total Dataset Records | 7,613 |
| Original Duplicate Tweets | 110 |
| Cleaned Duplicate Tweets | 763 |
| Overlapping Test Records | 221 |
| Unique Overlapping Cleaned Texts | 155 |
| Conflicting Label Groups | 80 |
| Original Test Overlap | 14.51% |

### Duplicate-Aware Splitting

StratifiedGroupKFold was used to keep identical cleaned tweets together during dataset splitting and cross-validation.

| Metric | Original Split | Duplicate-Aware Split |
|---|---:|---:|
| Training Records | 6,090 | 6,091 |
| Testing Records | 1,523 | 1,522 |
| Total Records | 7,613 | 7,613 |
| Overlapping Test Records | 221 | 0 |

All dataset records were preserved, and identical cleaned-text overlap was eliminated.

### Duplicate-Aware Cross-Validation

The TF-IDF vectorizer and Logistic Regression classifier were combined into a pipeline to ensure that preprocessing was fitted independently within each training fold.

| Metric | Result |
|---|---:|
| Number of Folds | 5 |
| Mean F1-Score | 0.7286 |
| Standard Deviation | 0.0146 |
| Identical Text Overlap Across Folds | 0 |

### Model Performance Comparison

| Metric | Original Model | Duplicate-Aware Model |
|---|---:|---:|
| Accuracy | 82.01% | 81.21% |
| Precision | 84.67% | 87.10% |
| Recall | 70.95% | 66.06% |
| F1-Score | 77.20% | 75.13% |
| ROC-AUC | 86.89% | 86.88% |
| Average Precision | 86.65% | 86.70% |
| Cross-Validation F1 | 74.01% | 72.86% |

### Findings

The duplicate-aware model retained useful predictive performance under stricter evaluation conditions, achieving higher precision but lower recall and F1-score.

ROC-AUC remained almost unchanged.

Performance differences cannot be attributed exclusively to duplicate-text leakage because the dataset partitions and preprocessing procedures differ.

Near-duplicate tweets and conflicting labels remain potential limitations.

The original saved Logistic Regression model remains deployed in the Flask application. The duplicate-aware model was developed as a separate validation experiment.

### Saved Model Artifact Verification

The regenerated TF-IDF vectorizer was compared against the latest committed version.

| Verification | Result |
|---|---|
| Vocabulary Mapping | Identical |
| Feature Order | Identical |
| IDF Weights | Identical |
| Maximum IDF Difference | 0.0 |
| Logistic Regression Model File | Unchanged |

The checked learned vectorizer features remained identical. Local and cloud application prediction tests were also completed successfully before the additional audit.

## Model Limitations

- Limited understanding of semantic context.
- Difficulty interpreting metaphors, sarcasm and unfamiliar slang.
- Dependence on training dataset vocabulary.
- Approximately 29% of actual disaster tweets in the test dataset were missed.
- The robustness sample is small and not representative of all real-world tweets.
- The original model selection considered previously observed test performance.
- The reused test dataset is not a completely untouched holdout dataset.
- Real-time scalability has not been independently benchmarked.

## Future Improvements

- Contextual embeddings using Word2Vec or GloVe.
- Transformer-based models such as BERT and DistilBERT.
- Larger and more diverse training datasets.
- Improved detection of metaphorical expressions.
- Classification threshold optimization.
- Independent holdout dataset validation.
- Real-time tweet processing.
- Application scalability and latency testing.
- Model monitoring and explainability.

## Conclusion

This project demonstrates an end-to-end NLP classification workflow using machine learning, feature engineering, experimental model comparison, model evaluation, robustness testing, and web application development.

The final saved Logistic Regression model achieved 82.01% test accuracy, a 77.20% F1-score, and a ROC-AUC score of 86.89%.

The additional feature engineering experiment demonstrated that adding more features does not necessarily improve predictive performance.

## Disclaimer

This project is developed for educational purposes. The application is a disaster tweet classification prototype and should not be used as the sole basis for emergency detection or real-world emergency response decisions.