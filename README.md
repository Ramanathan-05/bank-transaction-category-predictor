# Bank Transaction Category Predictor

A machine learning project that predicts a category for a bank transaction using its amounts, transaction type, country, and description. It includes a Streamlit app for trying individual predictions.

## Example

The app predicted **Groceries** for a transaction with the description “LIDL GB NOTTINGHAM.” The model assigned that prediction a score of 92.4%.

## Model and evaluation

The model uses:

- Numeric transaction features: debit amount, credit amount, and balance
- Categorical features: transaction type and country
- Text features: transaction description, converted with TF-IDF
- A logistic regression classifier

On an **80/20 stratified random holdout split**, it achieved:

| Metric | Score |
|---|---:|
| Accuracy | 95.2% |
| Macro F1 | 0.88 |
| Weighted F1 | 0.95 |

The dataset contains repeated merchant descriptions, and similar descriptions may appear in both the training and test sets. Performance on future transactions or unfamiliar merchants may be lower. The model scores shown in the app are estimates, not guarantees.

## Run the app

1. Install Python.
2. Clone or download this repository.
3. In a terminal, open the project folder.
4. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
