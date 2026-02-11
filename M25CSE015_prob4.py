"""
Binary text classifier for:
    - Sport
    - Politics

Uses the 20 Newsgroups dataset (from scikit-learn) and
builds four different machine learning models on the same
feature representation (TF-IDF with uni- and bi-grams):

    1. Multinomial Naive Bayes
    2. Linear Support Vector Machine (LinearSVC)
    3. Logistic Regression
    4. Random Forest

"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


SEED = 42


@dataclass
class DataInfo:
    X_train: List[str]
    X_test: List[str]
    y_train: np.ndarray
    y_test: np.ndarray
    label_names: Dict[int, str]


def load_data() -> DataInfo:
    """
    Load and prepare a binary Sport vs Politics dataset
    from the 20 Newsgroups corpus.

    Sports categories:
        - rec.sport.baseball
        - rec.sport.hockey

    Politics categories:
        - talk.politics.guns
        - talk.politics.mideast
        - talk.politics.misc
    """
    sport_cats = ["rec.sport.baseball", "rec.sport.hockey"]
    politics_cats = [
        "talk.politics.guns",
        "talk.politics.mideast",
        "talk.politics.misc",
    ]
    categories = sport_cats + politics_cats

    data = fetch_20newsgroups(
        subset="all",
        categories=categories,
        remove=("headers", "footers", "quotes"),
    )

    docs = data.data
    targets = data.target
    names = data.target_names

    sport_idx = {names.index(c) for c in sport_cats if c in names}
    politics_idx = {names.index(c) for c in politics_cats if c in names}

    if not sport_idx or not politics_idx:
        raise RuntimeError(
            "Expected sport and politics categories not found in 20 Newsgroups."
        )

    y = np.array(
        [0 if t in sport_idx else 1 for t in targets],
        dtype=int,
    )

    X_tr, X_te, y_tr, y_te = train_test_split(
        docs,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    labels = {0: "Sport", 1: "Politics"}
    return DataInfo(X_train=X_tr, X_test=X_te, y_train=y_tr, y_test=y_te, label_names=labels)


def show_data_stats(ds: DataInfo) -> None:
    """Print a brief descriptive analysis of the dataset."""
    n_total = len(ds.X_train) + len(ds.X_test)
    n_train = len(ds.X_train)
    n_test = len(ds.X_test)

    unique, counts = np.unique(
        np.concatenate([ds.y_train, ds.y_test]), return_counts=True
    )
    dist = dict(zip(unique, counts))

    print("=" * 80)
    print("DATASET DESCRIPTION AND ANALYSIS")
    print("=" * 80)
    print(f"Total documents: {n_total}")
    print(f"Training documents: {n_train}")
    print(f"Test documents: {n_test}")
    print("\nClass distribution (overall):")
    for lbl, cnt in dist.items():
        print(f"  {ds.label_names[lbl]:<10}: {cnt:5d} documents")

    avg_len_tr = np.mean([len(d.split()) for d in ds.X_train])
    avg_len_te = np.mean([len(d.split()) for d in ds.X_test])

    print("\nAverage document length (in tokens):")
    print(f"  Train: {avg_len_tr:.2f}")
    print(f"  Test : {avg_len_te:.2f}")
    print("=" * 80)
    print()


def make_pipelines() -> Dict[str, Pipeline]:
    """
    Build four ML pipelines that share the same feature representation
    (TF-IDF with uni- and bi-grams, stop-word removal) but use different
    classifiers.
    """
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        stop_words="english",
    )

    pipelines: Dict[str, Pipeline] = {
        "Naive Bayes": Pipeline(
            [("tfidf", vec), ("clf", MultinomialNB())]
        ),
        "Linear SVM": Pipeline(
            [("tfidf", vec), ("clf", LinearSVC(random_state=SEED))]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", vec),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("tfidf", vec),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    return pipelines


def train_and_eval(
    pipelines: Dict[str, Pipeline],
    ds: DataInfo,
) -> Dict[str, Dict]:
    """
    Train and evaluate all models.
    """
    scores: Dict[str, Dict] = {}

    print("=" * 80)
    print("TRAINING AND EVALUATION")
    print("=" * 80)

    target_names = [ds.label_names[0], ds.label_names[1]]

    for name, pipe in pipelines.items():
        print(f"\n>>> Model: {name}")
        print("-" * 80)
        pipe.fit(ds.X_train, ds.y_train)
        preds = pipe.predict(ds.X_test)

        acc = accuracy_score(ds.y_test, preds)
        report = classification_report(
            ds.y_test,
            preds,
            target_names=target_names,
            output_dict=True,
        )
        cm = confusion_matrix(ds.y_test, preds)

        print(f"Accuracy: {acc:.4f}\n")
        print("Classification report:")
        print(classification_report(ds.y_test, preds, target_names=target_names))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(cm)
        print("-" * 80)

        scores[name] = {
            "accuracy": float(acc),
            "precision_macro": report["macro avg"]["precision"],
            "recall_macro": report["macro avg"]["recall"],
            "f1_macro": report["macro avg"]["f1-score"],
            "cm": cm,
        }

    print("=" * 80)
    print("SUMMARY OF ACCURACIES")
    print("=" * 80)
    for name, m in scores.items():
        print(f"{name:<25}: {m['accuracy']:.4f}")
    print("=" * 80)
    print()

    return scores


def plot_comparison(scores: Dict[str, Dict]) -> None:
    """Plot bar charts comparing models: accuracy and macro metrics."""
    names = list(scores.keys())

    # Figure 1: Accuracy comparison
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    accs = [scores[n]["accuracy"] for n in names]
    bars = ax1.bar(names, accs, color=["#2ecc71", "#3498db", "#9b59b6", "#e74c3c"], edgecolor="black", linewidth=1.2)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Model Comparison: Accuracy")
    ax1.set_ylim(0, 1.05)
    for bar, val in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{val:.3f}", ha="center", fontsize=10)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("model_accuracy_comparison.png", dpi=120, bbox_inches="tight")
    print("Saved: model_accuracy_comparison.png")
    plt.close()

    # Figure 2: Precision, Recall, F1 comparison
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    w = 0.25

    prec = [scores[n]["precision_macro"] for n in names]
    rec = [scores[n]["recall_macro"] for n in names]
    f1 = [scores[n]["f1_macro"] for n in names]

    ax2.bar(x - w, prec, w, label="Precision (macro)", color="#3498db")
    ax2.bar(x, rec, w, label="Recall (macro)", color="#2ecc71")
    ax2.bar(x + w, f1, w, label="F1 (macro)", color="#e67e22")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right")
    ax2.set_ylabel("Score")
    ax2.set_title("Model Comparison: Precision, Recall, F1 (macro avg)")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    plt.tight_layout()
    plt.savefig("model_metrics_comparison.png", dpi=120, bbox_inches="tight")
    print("Saved: model_metrics_comparison.png")
    plt.close()

    # Figure 3: Confusion matrix heatmaps (2x2 grid for 4 models)
    fig3, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    for i, (name, m) in enumerate(scores.items()):
        ax = axes[i]
        im = ax.imshow(m["cm"], cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Sport", "Politics"])
        ax.set_yticklabels(["Sport", "Politics"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(m["cm"][row, col]), ha="center", va="center", fontsize=14, color="black")
    plt.suptitle("Confusion Matrices", fontsize=14)
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=120, bbox_inches="tight")
    print("Saved: confusion_matrices.png")
    plt.close()


def retrain_best_on_full(pipes: Dict[str, Pipeline], scores: Dict[str, Dict], ds: DataInfo) -> Pipeline:
    """
    Pick the best model by accuracy and retrain it on the full dataset.
    """
    best_name = max(scores.items(), key=lambda kv: kv[1]["accuracy"])[0]
    best_pipe = pipes[best_name]

    print(f"Best model based on accuracy: {best_name}")
    print("Retraining best model on the full dataset (train + test) for deployment...")

    X_all = ds.X_train + ds.X_test
    y_all = np.concatenate([ds.y_train, ds.y_test])
    best_pipe.fit(X_all, y_all)

    print("Best model is ready for interactive prediction.\n")
    return best_pipe


def predict_interactive(pipe: Pipeline, labels: Dict[int, str]) -> None:
    """
    Simple loop to classify user-entered text into Sport or Politics.
    """
    print("=" * 80)
    print("INTERACTIVE PREDICTION MODE")
    print("=" * 80)
    print(
        textwrap.dedent(
            """
            Type a document or short text and press Enter to classify it
            as Sport or Politics.

            Commands:
                :q      -> quit
            """
        ).strip()
    )
    print("=" * 80)

    while True:
        try:
            text = input("\nEnter text (or :q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive mode.")
            break

        if not text:
            continue
        if text.lower() in {":q", "quit", "exit"}:
            print("Goodbye!")
            break

        pred = pipe.predict([text])[0]
        print(f"Predicted class: {labels[int(pred)]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sport vs Politics text classifier (M25CSE015_prob4)."
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Do not start the interactive prediction loop after training.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Do not generate comparison plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("Loading and preparing dataset (20 Newsgroups: sports vs politics)...")
    ds = load_data()

    show_data_stats(ds)

    print("Building and evaluating models (Naive Bayes, Linear SVM, Logistic Regression, Random Forest)...")
    pipes = make_pipelines()
    scores = train_and_eval(pipes, ds)

    # Plot comparison if requested
    if not args.no_plot:
        plot_comparison(scores)

    best_pipe = retrain_best_on_full(pipes, scores, ds)

    if not args.no_interactive:
        predict_interactive(best_pipe, ds.label_names)
    else:
        print("Interactive mode disabled by --no-interactive.")


if __name__ == "__main__":
    main()
