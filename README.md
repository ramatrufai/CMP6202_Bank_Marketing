
# CMP6202 Artificial Intelligence and Machine Learning Project
## Bank Marketing Campaign Subscription Prediction

**Module:** CMP6202 Artificial Intelligence and Machine Learning  
**Academic Year:** 2026–2027

## 1. Project Overview

This project applies supervised machine learning techniques to the UCI Bank Marketing dataset. The aim is to predict whether a client will subscribe to a term deposit following a bank marketing campaign.

The project investigates how customer information, previous campaign outcomes and economic indicators can be used to support marketing decisions. As the target variable is imbalanced, the project evaluates model performance using several metrics rather than relying on accuracy alone.

## 2. Project Objectives

The objectives of this project are to:

- Explore and understand the Bank Marketing dataset.
- Identify patterns and relationships between customer features and subscription outcomes.
- Develop supervised machine learning classification models.
- Compare model performance using appropriate evaluation metrics.
- Investigate how changing the classification threshold affects prediction performance.
- Evaluate the limitations of the models and identify potential improvements.

## 3. Dataset

The dataset used is the **Bank Marketing dataset** from the UCI Machine Learning Repository.

- **Dataset:** Bank Marketing (`bank-additional.csv`)
- **Source:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Number of observations:** 4,119
- **Number of original features:** 20 input features
- **Target variable:** `y`
- **Target classes:** `yes` and `no`

The target variable indicates whether the client subscribed to a term deposit.

The dataset contains customer demographic information, campaign information, previous contact outcomes and economic indicators.

### Target distribution

- No subscription (`no`): 3,668 observations (89.05%)
- Subscription (`yes`): 451 observations (10.95%)

This represents an imbalanced classification problem, as the majority of clients did not subscribe.

## 4. Data Preprocessing

The following preprocessing steps were performed:

- The target variable `y` was separated from the input features.
- The `duration` feature was excluded from modelling because call duration is only known after the marketing call. Including it would introduce data leakage for a prediction made before the call.
- Numerical features were standardised using `StandardScaler`.
- Categorical features were transformed using `OneHotEncoder` with `handle_unknown="ignore"`.
- Preprocessing was implemented using a `ColumnTransformer` and `Pipeline`.
- The data was divided into training and test sets using an 80:20 split.
- Stratified splitting was used to preserve the target class proportions.
- A fixed random state of 42 was used to support reproducibility.

The training set contains 3,295 observations and the test set contains 824 observations.

## 5. Machine Learning Models

The following models were developed and evaluated:

### Dummy Classifier

A majority-class baseline model was used to establish a reference performance level.

### Logistic Regression

Logistic Regression was used as a baseline supervised classification model. It also allowed the investigation of feature coefficients and classification threshold adjustments.

### Random Forest Classifier

A Random Forest model was evaluated to investigate whether a non-linear ensemble model could improve predictive performance.

### Additional experiments

Further experiments investigated:

- Changing the Logistic Regression decision threshold from 0.50 to 0.20.
- Using `class_weight="balanced"` to address the class imbalance.

## 6. Evaluation Method

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrices

Five-fold stratified cross-validation was applied to the training dataset to evaluate model performance during development.

The final models were also evaluated using the held-out test set.

Precision, recall and F1-score for the positive class (`yes`) were particularly important because the dataset contained substantially fewer subscription cases than non-subscription cases.

## 7. Results

### Test-set results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.8908 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression (0.50 threshold) | 0.8993 | 0.6522 | 0.1667 | 0.2655 | 0.7682 |
| Random Forest (0.50 threshold) | 0.8981 | 0.6000 | 0.2000 | 0.3000 | 0.7417 |
| Logistic Regression (0.20 threshold) | 0.8883 | 0.4884 | 0.4667 | 0.4773 | 0.7682 |
| Logistic Regression (balanced weights) | 0.8337 | 0.3423 | 0.5667 | 0.4268 | 0.7599 |

### Key findings

- The Dummy Classifier achieved high accuracy due to the class imbalance but failed to identify any subscribing clients.
- Logistic Regression achieved the highest accuracy among the tested models using the default 0.50 threshold.
- Random Forest achieved a higher positive-class recall than default Logistic Regression, although its overall performance was slightly lower.
- Reducing the Logistic Regression threshold to 0.20 increased recall and F1-score.
- The class-weighted Logistic Regression model achieved the highest recall among the evaluated test-set models, identifying more subscribing clients but generating more false positives.
- The results demonstrate the importance of considering the business objective when selecting a classification model and decision threshold.

## 8. Conclusion

The project demonstrates the application of supervised machine learning to a bank marketing prediction problem.

Although the default Logistic Regression model achieved good accuracy, accuracy alone was not sufficient to assess performance because of the imbalance in the target variable.

Threshold adjustment improved the balance between precision and recall, while class weighting further increased recall. The results suggest that the choice of model depends on whether the bank prioritises identifying more potential subscribers or reducing unnecessary marketing contacts.

## 9. Limitations and Future Improvements

Potential limitations and improvements include:

- The dataset is relatively small and contains an imbalanced target variable.
- The dataset represents historical marketing campaigns, so patterns may not reflect future customer behaviour.
- Some categorical values are recorded as `unknown`.
- Economic variables may be correlated with one another.
- Additional model types and hyperparameter tuning could be investigated.
- Further threshold optimisation could be conducted using validation data.
- Cost-sensitive evaluation could be used to represent the cost of false positives and false negatives more directly.
- Further external validation would be required before applying the model in a real banking environment.

## 10. Repository Structure

```text
CMP6202-Bank-Marketing-Project/
│
├── README.md
├── bank-additional.csv
├── Bank_Marketing_Classification.ipynb
└── EDA_01_Target_Distribution.png
```

*Update the filenames above to match the files actually included in your repository.*

## 11. Reproducibility

The project was developed using Python in Google Colab.

To reproduce the analysis:

1. Clone or download this repository.
2. Open the Jupyter Notebook in Google Colab or a compatible Jupyter environment.
3. Ensure the dataset is available in the notebook's expected location.
4. Install any required packages if they are not already available.
5. Run the notebook cells sequentially from beginning to end.

The train/test split and cross-validation procedures use fixed random seeds to improve reproducibility.

### Main libraries

- Python
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn

## 12. References

Moro, S., Rita, P. and Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository.

Dataset DOI: https://doi.org/10.24432/C5K306

Dataset URL: https://archive.ics.uci.edu/dataset/222/bank+marketing

## 13. Generative AI Declaration

Generative AI tools were used as an aid during the development of this project for learning support, code explanations, debugging assistance and support with report preparation.

The dataset selection, execution of the analysis, evaluation of the models and review of the results were undertaken as part of the project work. The use of Generative AI is acknowledged in accordance with the university's requirements.
