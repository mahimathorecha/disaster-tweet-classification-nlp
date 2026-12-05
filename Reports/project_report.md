# Disaster Tweet Classification Using NLP

## 1. Introduction

### 1.1 Background

Social media platforms provide a valuable source of information during emergencies and natural disasters. However, identifying tweets that describe actual disaster events can be challenging because disaster-related words are frequently used in everyday conversations and metaphorical expressions.

Natural Language Processing (NLP) and Machine Learning can help automate the classification of such textual information.

### 1.2 Project Objective

The objective of this project is to develop an end-to-end machine learning system capable of classifying tweets into two categories:

- Disaster-related tweets
- Non-disaster-related tweets

The project covers exploratory data analysis, text preprocessing, sentiment analysis, feature engineering, model development, cross-validation, hyperparameter tuning, model evaluation, robustness testing, and web application deployment.

## 2. Dataset Description

The supplied dataset contains 7,613 tweet records and five original columns.

| Column | Description |
|---|---|
| id | Unique tweet identifier |
| keyword | Disaster-related keyword |
| location | Reported tweet location |
| text | Original tweet content |
| target | Binary classification label |

The target variable represents:

- 0: Non-Disaster
- 1: Disaster

**Dataset Note:** The project instructions mention 10,000 tweets, but the supplied dataset contains 7,613 records. The analysis was therefore conducted using the 7,613 available records.

### 2.1 Target Distribution

| Category | Records | Percentage |
|---|---:|---:|
| Non-Disaster | 4,342 | 57.03% |
| Disaster | 3,271 | 42.97% |
| Total | 7,613 | 100% |

The dataset exhibits a moderate class imbalance, with non-disaster tweets representing the majority class.

## 3. Exploratory Data Analysis

Exploratory data analysis was performed to understand dataset characteristics, identify patterns, and investigate potentially useful classification features.

The analysis included:

- Dataset structure and data types
- Missing value analysis
- Statistical summaries
- Target class distribution
- Disaster keyword frequency
- Disaster phrase frequency
- Tweet length analysis
- Sentiment analysis
- Hashtag and user mention analysis

### 3.1 Keyword Frequency Analysis

The 15 most frequent keywords associated with disaster-related tweets were identified and visualized using a bar chart.

This analysis provided insights into commonly occurring disaster-related terms.

### 3.2 Phrase Frequency Analysis

Bigram analysis was performed to identify frequently occurring two-word combinations in disaster-related tweets.

CountVectorizer was used to extract bigrams, calculate their frequencies, and visualize the 15 most frequent phrases.

This analysis extended the keyword investigation by considering short word combinations.

### 3.3 Tweet Length Analysis

Tweet length distributions were examined across the two target classes to investigate differences in textual characteristics.

### 3.4 Sentiment Analysis

TextBlob was used to calculate sentiment polarity and sentiment subjectivity for each tweet.

Sentiment polarity estimates positive or negative sentiment, while subjectivity estimates the degree of subjective language.

| Sentiment Feature | Non-Disaster | Disaster |
|---|---:|---:|
| Average Polarity | 0.070622 | 0.018631 |
| Average Subjectivity | 0.323823 | 0.265129 |

Disaster-related tweets exhibited lower average sentiment polarity and subjectivity than non-disaster-related tweets.

A box plot was generated to visualize sentiment polarity distributions across both target classes.

### 3.5 Hashtag and User Mention Analysis

Additional textual characteristics were extracted from the original tweets.

| Feature | Non-Disaster | Disaster |
|---|---:|---:|
| Average Hashtag Count | 0.3892 | 0.5032 |
| Average Mention Count | 0.4205 | 0.2721 |
| Average Word Count | 14.70 | 15.17 |
| Average Character Count | 96.30 | 108.83 |

Disaster-related tweets contained more hashtags and were generally longer, while non-disaster tweets contained more user mentions.

These differences motivated an additional feature engineering experiment.

## 4. Data Preprocessing

The following preprocessing operations were performed:

1. Converted tweet text to lowercase.
2. Removed URLs and website links.
3. Removed user mentions.
4. Removed hashtag symbols.
5. Removed special characters.
6. Normalized extra whitespace.
7. Tokenized cleaned tweet text.

The dataset was divided into training and testing sets using an 80:20 stratified split.

| Dataset | Records |
|---|---:|
| Training Set | 6,090 |
| Testing Set | 1,523 |
| Total | 7,613 |

The same training and testing records were reused during the additional feature engineering experiment to support consistent model comparisons.

## 5. Feature Engineering

### 5.1 TF-IDF Feature Extraction

Term Frequency-Inverse Document Frequency (TF-IDF) was used to convert cleaned tweet text into numerical representations suitable for machine learning algorithms.

The original vectorizer configuration was:

| Parameter | Configuration |
|---|---|
| Maximum Features | 10,000 |
| N-gram Range | (1, 2) |
| Minimum Document Frequency | 2 |
| Maximum Document Frequency | 0.95 |
| Sublinear Term Frequency | Enabled |

Unigrams and bigrams were included to capture individual words and short word combinations.

### 5.2 Additional Numerical Features

Six additional features were extracted from the original tweet text.

| Feature | Description |
|---|---|
| Sentiment Polarity | Estimated positive or negative sentiment |
| Sentiment Subjectivity | Estimated subjective language |
| Hashtag Count | Number of hashtags |
| Mention Count | Number of user mentions |
| Word Count | Number of words |
| Character Count | Number of characters |

The numerical feature dataset contained 7,613 records and six numerical columns.

Feature validation confirmed that all six columns contained numerical data types and no missing values.

### 5.3 Enhanced Feature Processing

An additional machine learning pipeline was developed using:

- TfidfVectorizer
- StandardScaler
- ColumnTransformer
- Scikit-learn Pipeline
- Logistic Regression

The pipeline combined TF-IDF text features with standardized numerical features.

Preprocessing was fitted independently within each cross-validation fold to reduce preprocessing-related data leakage.

## 6. Machine Learning Model Development

Three original machine learning algorithms were trained and evaluated:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Random Forest

A hyperparameter-tuned Logistic Regression model was also evaluated.

### 6.1 Original Cross-Validation Results

Five-fold cross-validation was performed to assess model performance and consistency.

| Model | Mean F1-Score | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.7401 | 0.0137 |
| Multinomial Naive Bayes | 0.7161 | 0.0177 |
| Random Forest | 0.7060 | 0.0170 |

Logistic Regression achieved the highest mean cross-validation F1-score among the three original models.

### 6.2 Hyperparameter Tuning

GridSearchCV was used to optimize Logistic Regression across 24 parameter combinations using five-fold cross-validation.

The best parameters were:

- C: 1
- class_weight: balanced
- solver: lbfgs

The best GridSearchCV F1-score was 0.7495.

The tuned model achieved the following test results:

| Metric | Score |
|---|---:|
| Accuracy | 80.04% |
| Precision | 76.76% |
| Recall | 76.76% |
| F1-Score | 76.76% |

The tuned model improved recall compared with the original Logistic Regression model but achieved lower test accuracy and F1-score.

### 6.3 Original Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.01% | 84.67% | 70.95% | 77.20% |
| Tuned Logistic Regression | 80.04% | 76.76% | 76.76% | 76.76% |
| Multinomial Naive Bayes | 81.75% | 88.84% | 65.75% | 75.57% |
| Random Forest | 78.79% | 82.90% | 63.76% | 72.08% |

The original Logistic Regression model was retained for the Flask application based on its previously observed test accuracy and F1-score.

This selection considered test-set performance, which represents a methodological limitation. Future model selection should rely on cross-validation or an independent validation dataset.

## 7. Enhanced Feature Engineering Experiment

An additional experiment was conducted to investigate whether sentiment and numerical features could improve the classification performance of Logistic Regression.

Two comparable pipelines were evaluated:

- TF-IDF-only Logistic Regression
- TF-IDF combined with six numerical features

Both pipelines used matching text vectorization settings, classifier settings, and stratified five-fold cross-validation splits.

### 7.1 Experimental Cross-Validation Results

| Model | Mean F1-Score | Standard Deviation |
|---|---:|---:|
| TF-IDF Only | 0.734376 | 0.006896 |
| TF-IDF + Numerical Features | 0.733424 | 0.011850 |

The additional numerical features resulted in a decrease of approximately 0.10 percentage points in mean cross-validation F1-score.

The TF-IDF-only pipeline also demonstrated lower variation across validation folds.

### 7.2 Experimental Test Results

| Metric | TF-IDF Only | Enhanced Model |
|---|---:|---:|
| Accuracy | 81.88% | 80.96% |
| Precision | 84.49% | 82.04% |
| Recall | 70.80% | 71.25% |
| F1-Score | 77.04% | 76.27% |
| ROC-AUC | 87.06% | 86.55% |

### 7.3 Experimental Findings

The enhanced model achieved slightly higher recall but lower accuracy, precision, F1-score, and ROC-AUC.

The additional features did not improve the average cross-validation F1-score.

Based on the cross-validation results, the TF-IDF-only approach was preferred in this experiment because of its slightly higher mean F1-score, lower variation across folds, and simpler feature requirements.

The small difference does not establish statistical superiority.

The experiment demonstrates that adding more features does not necessarily improve classification performance.

These experimental pipelines are separate from the original saved Logistic Regression model used by the Flask application.

The previously evaluated test dataset was reused for comparison and should not be considered a completely untouched holdout dataset.

## 8. Final Saved Model Evaluation

The original Logistic Regression model and its corresponding saved TF-IDF vectorizer were loaded and evaluated using the 1,523 test records.

### 8.1 Final Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 82.01% |
| Precision | 84.67% |
| Recall | 70.95% |
| F1-Score | 77.20% |
| ROC-AUC | 86.89% |
| Average Precision | 86.65% |

The evaluation metrics were calculated directly from the locally saved model artifacts.

### 8.2 Confusion Matrix

| Actual / Predicted | Non-Disaster | Disaster |
|---|---:|---:|
| Non-Disaster | 785 | 84 |
| Disaster | 190 | 464 |

| Classification Type | Records |
|---|---:|
| True Negatives | 785 |
| True Positives | 464 |
| False Positives | 84 |
| False Negatives | 190 |
| Correct Predictions | 1,249 |
| Incorrect Predictions | 274 |
| Total Predictions | 1,523 |

The model correctly classified 1,249 of the 1,523 test records.

However, 190 disaster-related tweets were incorrectly classified as non-disaster tweets, representing approximately 29% of the actual disaster tweets in the test dataset.

This limitation is important for applications where missed disaster events could have significant consequences.

### 8.3 ROC Curve

The Receiver Operating Characteristic curve was generated using probability estimates from the saved Logistic Regression model.

The model achieved a ROC-AUC score of 0.8689, indicating useful discrimination between the two target classes.

### 8.4 Precision-Recall Curve

The precision-recall curve was generated to examine the relationship between precision and recall across classification thresholds.

The saved model achieved an Average Precision score of 0.8665.

All three final evaluation visualizations are included in the Jupyter notebook.

## 9. Generalization and Overfitting Analysis

The original Logistic Regression model achieved the following training and testing results:

| Metric | Training | Testing |
|---|---:|---:|
| Accuracy | 87.73% | 82.01% |
| F1-Score | 84.40% | 77.20% |

The difference between training and testing performance suggests some overfitting or generalization loss.

The model nevertheless maintains reasonable performance on the available test dataset.

Four additional sample tweets were initially evaluated as a basic functional sanity check. All four predictions matched their expected categories.

A more detailed robustness experiment was subsequently performed.

## 10. Robustness Testing

The saved Logistic Regression model was evaluated using 20 manually labelled examples representing different textual patterns.

### 10.1 Robustness Results

| Test Category | Total Samples | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Clear Disaster Tweets | 5 | 5 | 100% |
| Clear Non-Disaster Tweets | 5 | 5 | 100% |
| Metaphorical Language | 5 | 4 | 80% |
| Slang, Hashtags and Abbreviations | 5 | 5 | 100% |
| Overall | 20 | 19 | 95% |

The model correctly classified 19 of the 20 manually created examples.

### 10.2 Misclassification Analysis

The following example was incorrectly classified:

Tweet: "That exam was a complete disaster."

- Expected Classification: Non-Disaster
- Predicted Classification: Disaster
- Error Type: False Positive

The incorrect prediction illustrates the difficulty of distinguishing literal disaster-related statements from metaphorical expressions using TF-IDF-based features.

### 10.3 Robustness Limitations

The robustness experiment contains only 20 manually created examples.

Its 95% accuracy should not be interpreted as representative real-world accuracy or as a replacement for the original test accuracy of 82.01%.

More extensive testing with diverse language patterns and independently collected data would be required to establish broader robustness.

## 11. Model Saving and Deployment

### 11.1 Model Serialization

The trained Logistic Regression model and TF-IDF vectorizer were saved using Joblib for reuse during prediction.

The saved artifacts are:

- logistic_regression_model.pkl
- tfidf_vectorizer.pkl

The saved artifacts were loaded successfully and evaluated on the original test dataset.

### 11.2 Flask Web Application

A Flask web application was developed to provide a user-friendly interface for disaster tweet classification.

Users can enter or paste tweet content and receive one of the following predictions:

- Disaster
- Non-Disaster

### 11.3 Application Architecture

The prediction workflow consists of:

1. User enters tweet content.
2. Flask receives the input.
3. Text preprocessing is applied.
4. The saved TF-IDF vectorizer transforms the text.
5. The saved Logistic Regression model generates a prediction.
6. The classification result is displayed to the user.

### 11.4 Cloud Deployment

The application was deployed using Render and uses Gunicorn as its production web server.

The application was previously tested using disaster-related and non-disaster-related sample tweets, with both examples returning the expected classifications.

**Live Application:** [Disaster Tweet Classification](https://disaster-tweet-classification-nlp.onrender.com)

The free hosting service may require additional startup time after periods of inactivity.

## 12. Project Limitations

- The supplied dataset contains 7,613 records instead of the 10,000 mentioned in the assignment.
- Predictions depend on patterns learned from the supplied training dataset.
- TF-IDF has limited understanding of semantic context.
- Metaphorical expressions, sarcasm, and unfamiliar slang may cause incorrect predictions.
- Approximately 29% of actual disaster tweets in the original test dataset were missed.
- The training and testing performance difference suggests some overfitting.
- The original model selection considered previously observed test-set performance.
- The reused test dataset is not a completely untouched holdout dataset.
- The robustness experiment contains only 20 manually created examples.
- Generalization across different languages and cultural contexts has not been established.
- Pretrained word embeddings were not implemented in this project.
- Large-scale real-time tweet processing, application latency, and scalability have not been independently benchmarked.
- The application should not be used as the sole basis for real-world emergency decisions.

## 13. Future Improvements

Future development could investigate:

- Pretrained word embeddings such as Word2Vec and GloVe.
- Transformer-based language models such as BERT and DistilBERT.
- Improved understanding of semantic context and metaphorical expressions.
- Larger and more diverse training datasets.
- Duplicate-aware dataset splitting.
- Independent holdout dataset evaluation.
- Classification threshold optimization to improve disaster recall.
- Real-time tweet processing.
- Application latency and scalability testing.
- Model monitoring and explainability.

## 14. Tools and Technologies

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | VS Code, Jupyter Notebook |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Natural Language Processing | TF-IDF, CountVectorizer, TextBlob |
| Machine Learning | Scikit-learn |
| Algorithms | Logistic Regression, Multinomial Naive Bayes, Random Forest |
| Feature Processing | ColumnTransformer, StandardScaler |
| Model Optimization | GridSearchCV, Cross-Validation |
| Model Persistence | Joblib |
| Web Framework | Flask |
| Frontend | HTML, CSS |
| Production Server | Gunicorn |
| Version Control | Git, GitHub |
| Deployment Platform | Render |

## 15. Conclusion

This project demonstrates an end-to-end Natural Language Processing and Machine Learning workflow for disaster tweet classification.

The project includes exploratory data analysis, disaster keyword and phrase analysis, sentiment analysis, text preprocessing, feature engineering, model development, cross-validation, hyperparameter tuning, evaluation visualizations, robustness testing, and web application deployment.

The original saved Logistic Regression model achieved:

- Accuracy: 82.01%
- Precision: 84.67%
- Recall: 70.95%
- F1-Score: 77.20%
- ROC-AUC: 86.89%
- Average Precision: 86.65%

The additional feature engineering experiment demonstrated that combining sentiment and numerical features with TF-IDF did not improve average cross-validation F1-score.

The robustness experiment achieved 95% accuracy on 20 manually created examples while identifying limitations in interpreting metaphorical language.

The resulting Flask application provides an accessible interface for classifying tweet content into disaster-related and non-disaster-related categories.

Overall, the project demonstrates the practical application of NLP, machine learning experimentation, model validation, software development, and cloud deployment.

The system should be considered an educational classification prototype rather than a standalone emergency detection system.

## 16. Project Links

- **GitHub Repository:** [Disaster Tweet Classification Using NLP](https://github.com/mahimathorecha/disaster-tweet-classification-nlp)
- **Live Application:** [Open Deployed Application](https://disaster-tweet-classification-nlp.onrender.com)

## 17. Final Dataset Quality and Validation Audit

### 17.1 Objective

A final dataset quality audit was conducted to investigate potential data leakage, evaluate model generalization under stricter validation conditions, and verify the consistency of the saved machine learning artifacts.

### 17.2 Duplicate Tweet Analysis

The original and cleaned tweet text were analyzed to identify duplicate records and overlapping text between the original training and testing datasets.

| Metric | Result |
|---|---:|
| Total Dataset Records | 7,613 |
| Original Duplicate Tweets | 110 |
| Cleaned Duplicate Tweets | 763 |
| Overlapping Test Records | 221 |
| Unique Overlapping Cleaned Texts | 155 |
| Conflicting Label Groups | 80 |
| Original Test Overlap Percentage | 14.51% |

The analysis identified identical cleaned tweets appearing in both the training and testing datasets.

This overlap represents a potential source of data leakage and may contribute to optimistic performance estimates in the original evaluation.

### 17.3 Duplicate-Aware Dataset Splitting

StratifiedGroupKFold was used to keep identical cleaned tweets within the same dataset partition while approximately preserving the original target class distribution.

No records were deleted during this process.

| Metric | Original Split | Duplicate-Aware Split |
|---|---:|---:|
| Training Records | 6,090 | 6,091 |
| Testing Records | 1,523 | 1,522 |
| Total Records | 7,613 | 7,613 |
| Overlapping Cleaned Tweets | 221 | 0 |
| Test Overlap Percentage | 14.51% | 0.00% |

The grouped dataset preserved the approximate target distribution of 57.03% non-disaster tweets and 42.97% disaster tweets.

### 17.4 Duplicate-Aware Cross-Validation

A separate machine learning pipeline was created using the original TF-IDF vectorizer and Logistic Regression classifier configurations.

The pipeline fitted preprocessing independently within each training fold.

Five-fold StratifiedGroupKFold cross-validation was performed using only the grouped training dataset.

| Fold | F1-Score | Identical Text Overlap |
|---|---:|---:|
| Fold 1 | 0.7311 | 0 |
| Fold 2 | 0.7254 | 0 |
| Fold 3 | 0.7257 | 0 |
| Fold 4 | 0.7076 | 0 |
| Fold 5 | 0.7532 | 0 |
| Mean F1-Score | 0.7286 | |
| Standard Deviation | 0.0146 | |

All five validation folds contained zero identical cleaned-text overlap.

### 17.5 Duplicate-Aware Model Evaluation

The separate Logistic Regression pipeline was trained using 6,091 grouped training records and evaluated using 1,522 grouped testing records.

| Metric | Original Model | Duplicate-Aware Model | Difference (Percentage Points) |
|---|---:|---:|---:|
| Accuracy | 82.01% | 81.21% | -0.80 |
| Precision | 84.67% | 87.10% | +2.43 |
| Recall | 70.95% | 66.06% | -4.89 |
| F1-Score | 77.20% | 75.13% | -2.07 |
| ROC-AUC | 86.89% | 86.88% | -0.01 |
| Average Precision | 86.65% | 86.70% | +0.05 |
| Cross-Validation F1 | 74.01% | 72.86% | -1.15 |

The duplicate-aware model demonstrated higher precision but lower recall and F1-score.

ROC-AUC remained almost unchanged.

The results indicate that useful predictive performance was retained under stricter evaluation conditions.

However, the performance differences cannot be attributed exclusively to duplicate-text leakage because the dataset partitions and preprocessing procedures differ.

### 17.6 Duplicate-Aware Confusion Matrix

| Actual / Predicted | Non-Disaster | Disaster |
|---|---:|---:|
| Non-Disaster | 804 | 64 |
| Disaster | 222 | 432 |

| Classification Type | Records |
|---|---:|
| True Negatives | 804 |
| True Positives | 432 |
| False Positives | 64 |
| False Negatives | 222 |
| Correct Predictions | 1,236 |
| Incorrect Predictions | 286 |
| Total Predictions | 1,522 |

Approximately 33.94% of actual disaster tweets in the grouped test dataset were incorrectly classified as non-disaster tweets.

This highlights the need for further recall improvement before considering real-world emergency detection applications.

### 17.7 Saved Model Artifact Verification

The regenerated TF-IDF vectorizer was compared against the version stored in the latest Git commit.

The verification examined vocabulary mappings, feature ordering, and learned inverse document frequency weights.

| Verification | Result |
|---|---|
| Vocabulary Mapping | Identical |
| Feature Order | Identical |
| IDF Weights | Identical |
| Maximum IDF Difference | 0.0 |
| Logistic Regression Model File | Unchanged |

Although Git detected a binary modification in the TF-IDF vectorizer file, all checked learned features remained identical.

The reason for the binary file difference was not independently established.

The original saved Logistic Regression model and TF-IDF vectorizer remain the artifacts used by the Flask application.

### 17.8 Deployment Verification

The Flask application was successfully tested in both local and cloud environments before the additional dataset quality audit.

The previously deployed Render version was verified against GitHub commit 4eba874.

Three application test cases were evaluated:

| Test Category | Result |
|---|---|
| Disaster Tweet | Passed |
| Non-Disaster Tweet | Passed |
| Metaphorical Tweet | Passed |

The duplicate-aware validation pipeline was developed as a separate experiment and did not replace the original deployed classifier.

### 17.9 Remaining Methodological Limitations

- Near-duplicate tweets may still occur across dataset partitions.
- The dataset contains 80 cleaned-text groups with conflicting classification labels.
- The original model evaluation may be affected by identical cleaned-text overlap.
- The grouped testing dataset was obtained from the existing supplied dataset rather than an independently collected external dataset.
- The duplicate-aware model missed approximately 33.94% of actual disaster tweets in its test dataset.
- Large-scale real-time performance and cross-cultural generalization have not been independently established.
- The system remains an educational classification prototype.

### 17.10 Final Audit Conclusion

The final quality audit improved the methodological transparency of the project by identifying duplicate-text leakage and introducing grouped dataset splitting and cross-validation.

Identical cleaned-text overlap was reduced from 221 testing records to zero while preserving all 7,613 dataset records.

The duplicate-aware Logistic Regression model achieved 81.21% accuracy, a 75.13% F1-score, and a ROC-AUC score of 86.88%.

The original deployed model and the duplicate-aware validation results are both retained to provide a transparent comparison of model performance under different evaluation conditions.

The project demonstrates an end-to-end NLP workflow supported by exploratory data analysis, feature engineering, model experimentation, rigorous validation, artifact verification, documentation, version control, and cloud deployment.

---
**End of Project Report**