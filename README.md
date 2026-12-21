# Credit Card Fraud Detection

Detects fraudulent card transactions in the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284,807 transactions, 0.17% fraud).

- `fraud_detection.py`: the full pipeline. It runs EDA, a train / validation / test split, and class balancing
  (class weights, undersampling or oversampling, applied inside each training fold). Models are Logistic Regression,
  Random Forest, Gradient Boosting, SVM, KNN and K-Means, plus PR-AUC tuning, a cost-based threshold and Isolation Forest.
- `app.py`: a Streamlit app to explore the data, train and compare models, and score transactions.

Models are ranked by **PR-AUC**. The decision threshold is chosen on the validation set and minimises
cost: each missed fraud costs its amount, and each false alarm costs $5 of review. Accuracy and ROC-AUC
are not used for ranking, because they look excellent for almost any model at this fraud rate.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py                      # web app
python fraud_detection.py --data creditcard.csv   # full pipeline, plots go to outputs/
```

`creditcard.csv` is stored with Git LFS (run `git lfs pull` after cloning). It's the
[OpenML copy](https://www.openml.org/d/1597) of the dataset, which has no `Time` column. If the file is
missing, the app downloads it from OpenML on first start. The Kaggle original, which includes `Time`,
also works.

## Deploy

On [Streamlit Community Cloud](https://share.streamlit.io), choose **New app**, then this repo, then `app.py`.
