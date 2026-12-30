"""A reproducible, time-ordered credit card fraud experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.preprocessing import RobustScaler

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SEED = 42


def split_time(frame):
    """Keep transactions with identical timestamps in a single partition."""
    required = ["Time", *FEATURES, "Class"]
    if missing := set(required) - set(frame):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = frame[required].drop_duplicates().sort_values("Time", kind="stable")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Expected finite numeric features and labels")
    t = df.Time.to_numpy()
    if len(t) < 20:
        raise ValueError("Too few transactions")
    a, b = t.searchsorted(t[[int(.70 * len(t)), int(.85 * len(t))]])
    parts = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    if any(set(part.Class) != {0, 1} for part in parts) or parts[0].Class.sum() < 6:
        raise ValueError("Both classes required in every window, with at least 6 train positives")
    return parts


def iqr_summary(train):
    """Count unusual values, retaining those rows in the experiment."""
    x = train[FEATURES]
    q1, q3 = x.quantile(.25), x.quantile(.75)
    margin = (q3 - q1) * 1.5
    outside = x.lt(q1 - margin) | x.gt(q3 + margin)
    return pd.DataFrame({"outside": outside.sum(),
                         "fraud_outside": outside.loc[train.Class == 1].sum()})


def best_f1_threshold(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])


def run(frame):
    train, val, test = split_time(frame)
    trials = {}
    for name, balancing in [("plain", None), ("class_weight", "balanced"), ("smote", None)]:
        model = Pipeline([
            ("scale", RobustScaler()),
            ("sample", SMOTE(random_state=SEED) if name == "smote" else "passthrough"),
            ("model", LogisticRegression(max_iter=1500, class_weight=balancing, random_state=SEED)),
        ])
        model.fit(train[FEATURES], train.Class)
        scores = model.predict_proba(val[FEATURES])[:, 1]
        ap = float(average_precision_score(val.Class, scores))
        trials[name] = (ap, model, best_f1_threshold(val.Class, scores))
    winner = max(trials, key=lambda n: trials[n][0])
    _, model, threshold = trials[winner]
    test_scores = model.predict_proba(test[FEATURES])[:, 1]
    predicted = test_scores >= threshold
    tn, fp, fn, tp = confusion_matrix(test.Class, predicted, labels=[0, 1]).ravel()
    report = {
        "source_rows": len(frame),
        "windows": {n: {"rows": len(d), "positives": int(d.Class.sum()),
                        "first_second": float(d.Time.min()), "last_second": float(d.Time.max())}
                    for n, d in zip(("train", "validation", "test"), (train, val, test))},
        "validation_ap": {n: result[0] for n, result in trials.items()},
        "selected": winner, "validation_f1_threshold": threshold,
        "test": {"prevalence": float(test.Class.mean()),
                 "average_precision": float(average_precision_score(test.Class, test_scores)),
                 "precision": float(precision_score(test.Class, predicted, zero_division=0)),
                 "recall": float(recall_score(test.Class, predicted, zero_division=0)),
                 "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="creditcard.csv or a single-CSV ZIP")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = run(pd.read_csv(args.data))
    summary = json.dumps(result, indent=2, allow_nan=False)
    print(summary)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary + "\n", encoding="utf-8")
