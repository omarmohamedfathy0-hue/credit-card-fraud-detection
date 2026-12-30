# Credit card fraud detection

Which balancing strategy finds rare fraud while limiting false alarms? This experiment compares three logistic regression pipelines on transactions in chronological order. The winning model flagged 35 transactions in the last window. **33 were fraud, 2 were false alarms and 19 frauds were missed.**

[Experiment](experiment.py) · [Reproducible results](reports/baseline.json) · [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Results

| Training strategy | Validation average precision |
| --- | ---: |
| Ordinary logistic regression | 0.7773 |
| Balanced class weights | 0.8375 |
| SMOTE on the training window | **0.8414** |

The final window contains 42,561 transactions and 52 frauds. Average precision is **0.7246**. At the cutoff that maximized validation F1, test precision is **94.29%** and recall is **63.46%**.

| Actual class | Predicted normal | Predicted fraud |
| --- | ---: | ---: |
| Normal | 42,507 | 2 |
| Fraud | 19 | 33 |

## Reproduce the run

Use Python 3.12 in a fresh virtual environment. Download the ULB credit card dataset under its original terms and save the CSV as `data/creditcard.csv`. A ZIP containing just that CSV also works.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py data/creditcard.csv --output runs/metrics.json
~~~

## Evaluation design

1. Remove 1,081 exact duplicate rows from 284,807 source transactions. Sort by elapsed seconds. Keep equal timestamps together at the 70% and 85% boundaries.
2. Fit the robust scaler and any resampling step on the first window only. The classifier uses V1–V28 and Amount. Time determines the split.
3. Rank the pipelines by validation average precision and choose a score threshold on the same window. Evaluate the selected model once on the final window.

## Interpretation

With only 55 positive validation cases, the optimal cutoff is unstable. The SMOTE score is near one at the selected threshold and should not be interpreted as a calibrated probability. A larger deployment study would compare rolling windows, alert budgets and the costs of missed transactions. Identical records may also represent legitimate repeated purchases, so the deduplication assumption deserves a sensitivity check.

Developed from Omar Mohamed Fathy’s Kaggle and local fraud experiments. Only aggregate counts and scores are included.
