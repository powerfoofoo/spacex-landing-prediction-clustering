"""Reproduce the Falcon 9 audit, chronological evaluation, and clustering."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, roc_auc_score, silhouette_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
NUMERIC = ["Flights", "Block"]
CATEGORICAL = ["GridFins", "Legs", "Reused", "Orbit", "LaunchSite"]
FEATURES = NUMERIC + CATEGORICAL


def read_data(path):
    if not path.is_file():
        raise FileNotFoundError("Supply an authorized SpaceX.csv with --data. See data/README.md.")
    raw = pd.read_csv(path)
    required = set(FEATURES + ["Date", "Class", "FlightNumber", "Serial", "Outcome",
                               "LandingPad", "ReusedCount", "PayloadMass"])
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Required columns missing: {', '.join(missing)}")
    data = raw.drop(columns=raw.filter(regex=r"^Unnamed:").columns).drop_duplicates()
    data = data.assign(Date=pd.to_datetime(data["Date"], format="%Y-%m-%d"))
    if data["Date"].isna().any() or not data["Class"].isin([0, 1]).all():
        raise ValueError("Every row needs a valid date and a binary Class label.")
    if data["FlightNumber"].isna().any() or data["FlightNumber"].duplicated().any():
        raise ValueError("Missing or conflicting flight numbers require source review.")
    return raw, data.sort_values(["Date", "FlightNumber"]).reset_index(drop=True)


def audit(path, raw, data, output):
    result = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "raw_shape": list(raw.shape),
        "columns": raw.columns.tolist(),
        "duplicate_rows_excluding_export_index": len(raw) - len(data),
        "unique_launches": len(data),
        "missing_raw": raw.isna().sum().to_dict(),
        "missing_deduplicated": data.isna().sum().to_dict(),
        "date_range": [str(data.Date.min().date()), str(data.Date.max().date())],
        "class_counts_raw": raw.Class.value_counts().sort_index().to_dict(),
        "class_counts": data.Class.value_counts().sort_index().to_dict(),
        "outcome_by_class": pd.crosstab(data.Outcome, data.Class).to_dict(orient="index"),
        "outcome_true_matches_class": bool(data.Outcome.str.startswith("True ").eq(data.Class).all()),
    }
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    annual = pd.crosstab(data.Date.dt.year, data.Class).reindex(columns=[0, 1], fill_value=0)
    ax = annual.rename(columns={0: "Class 0", 1: "Class 1"}).plot.bar(
        stacked=True, color=["#c0503e", "#287b85"], figsize=(8, 4), rot=0
    )
    ax.set(xlabel="Launch year", ylabel="Launches", title="Falcon 9 outcomes by launch year")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "launch_history.png", dpi=150)
    plt.close(ax.figure)
    return result


def preprocessing():
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categories", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         CATEGORICAL),
    ])


def evaluate(data, output):
    cutoff = data.Date.iloc[int(len(data) * 0.8)]
    train, test = data[data.Date < cutoff], data[data.Date >= cutoff]
    if train.Class.nunique() != 2 or test.Class.nunique() != 2:
        raise ValueError("Both chronological partitions need both classes.")
    models = {
        "Most frequent": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                 eval_metric="logloss", random_state=SEED, n_jobs=1),
    }
    metrics = {}
    for name, model in models.items():
        fitted = make_pipeline(preprocessing(), model).fit(train[FEATURES], train.Class)
        predictions = fitted.predict(test[FEATURES])
        probabilities = fitted.predict_proba(test[FEATURES])[:, 1]
        metrics[name] = {
            "accuracy": accuracy_score(test.Class, predictions),
            "balanced_accuracy": balanced_accuracy_score(test.Class, predictions),
            "macro_f1": f1_score(test.Class, predictions, average="macro", zero_division=0),
            "roc_auc": roc_auc_score(test.Class, probabilities),
            "average_precision_class_1": average_precision_score(test.Class, probabilities),
            "confusion_matrix_labels_0_1": confusion_matrix(test.Class, predictions, labels=[0, 1]).tolist(),
        }

    result = {
        "cutoff": str(cutoff.date()),
        "train_date_range": [str(train.Date.min().date()), str(train.Date.max().date())],
        "test_date_range": [str(test.Date.min().date()), str(test.Date.max().date())],
        "train_class_counts": train.Class.value_counts().sort_index().to_dict(),
        "test_class_counts": test.Class.value_counts().sort_index().to_dict(),
        "shared_booster_serials": len(set(train.Serial) & set(test.Serial)),
        "features": FEATURES,
        "metrics": metrics,
    }
    (output / "supervised.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def cluster(data, output):
    transformed = preprocessing().fit_transform(data[FEATURES])
    max_k = min(8, len(np.unique(transformed, axis=0)), len(data) - 1)
    if max_k < 2:
        raise ValueError("Clustering requires at least two distinct feature vectors and three launches.")
    models = {k: KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(transformed)
              for k in range(2, max_k + 1)}
    scores = {k: {"silhouette": silhouette_score(transformed, model.labels_),
                  "inertia": model.inertia_} for k, model in models.items()}
    best_k = max(scores, key=lambda k: scores[k]["silhouette"])
    model = models[best_k]
    pca = PCA(n_components=2, svd_solver="full").fit(transformed)
    points = pca.transform(transformed)
    centers = pca.transform(model.cluster_centers_)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(list(scores), [s["silhouette"] for s in scores.values()], "o-", color="#287b85")
    axes[0].set(xlabel="Number of clusters", ylabel="Silhouette score", title="Cluster separation")
    for label, center in enumerate(centers):
        members = points[model.labels_ == label]
        spread = members.std(axis=0)
        axes[1].errorbar(*center, xerr=spread[0], yerr=spread[1], fmt="o",
                         capsize=3, alpha=0.8, label=f"Cluster {label + 1}")
    axes[1].set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
                title="Cluster centroids ± one standard deviation")
    axes[1].legend(fontsize="small")
    fig.savefig(output / "clustering.png", dpi=150)
    plt.close(fig)
    profiles = data.assign(cluster=model.labels_ + 1).groupby("cluster").agg(
        launches=("FlightNumber", "size"), mean_flights=("Flights", "mean"),
        mean_block=("Block", "mean"), legs_rate=("Legs", "mean"),
        dominant_orbit=("Orbit", lambda values: values.mode().iloc[0]),
        dominant_launch_site=("LaunchSite", lambda values: values.mode().iloc[0]),
    )
    result = {
        "features": FEATURES,
        "k_selection": "Maximum silhouette in transformed feature space",
        "candidates": scores,
        "selected_k": best_k,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "profiles": profiles.round(6).to_dict(orient="index"),
    }
    (output / "clustering.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "SpaceX.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    raw, data = read_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        audit(args.data, raw, data, args.output)
        evaluate(data, args.output)
        cluster(data, args.output)
    print("Wrote the audit, model metrics, cluster profiles, and two charts.")


if __name__ == "__main__":
    main()
