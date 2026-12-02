"""Train, compare, and evaluate PinoyBot classifiers.

Usage:
    python train_model.py "2627_CSINTSY_S40B_MC02Dataset.xlsx - all_sentences.csv"

The split is performed by sentence_id so tokens from one sentence cannot leak
across training, validation, and test sets.
"""

import argparse
import os
import pickle

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from feature_extraction import words_to_feature_dicts

LABELS = ["ENG", "FIL", "OTH"]
RANDOM_STATE = 69


def build_features():
    """Combine character n-grams with manually engineered word features."""
    return FeatureUnion([
        ("character_ngrams", TfidfVectorizer(
            analyzer="char",
            ngram_range=(2,4),
            min_df=2,
            sublinear_tf=True,
            lowercase=False,
        )),
        ("word_properties", Pipeline([
            ("extract", FunctionTransformer(words_to_feature_dicts, validate=False)),
            ("vectorize", DictVectorizer()),
        ])),
    ])


def split_by_sentence(data):
    """Create the closest possible 70/15/15 token split without sentence leakage."""
    target_test = round(len(data) * 0.15)
    first_split = GroupShuffleSplit(
        n_splits=1000, test_size=0.15, random_state=RANDOM_STATE
    )
    best_first = None
    best_first_error = float("inf")
    for train_val_idx, test_idx in first_split.split(
        data, data["label"], groups=data["sentence_id"]
    ):
        error = abs(len(test_idx) - target_test)
        if error < best_first_error:
            best_first_error = error
            best_first = (train_val_idx, test_idx)
            if error == 0:
                break
    train_val_idx, test_idx = best_first
    train_val = data.iloc[train_val_idx].reset_index(drop=True)
    test = data.iloc[test_idx].reset_index(drop=True)

    target_validation = round(len(data) * 0.15)
    second_split = GroupShuffleSplit(
        n_splits=1000, test_size=0.15 / 0.85, random_state=RANDOM_STATE + 1
    )
    best_second = None
    best_second_error = float("inf")
    for train_idx, validation_idx in second_split.split(
        train_val, train_val["label"], groups=train_val["sentence_id"]
    ):
        error = abs(len(validation_idx) - target_validation)
        if error < best_second_error:
            best_second_error = error
            best_second = (train_idx, validation_idx)
            if error == 0:
                break
    train_idx, validation_idx = best_second
    train = train_val.iloc[train_idx].reset_index(drop=True)
    validation = train_val.iloc[validation_idx].reset_index(drop=True)

    # Explicitly verify that no sentence appears in more than one partition.
    train_ids = set(train.sentence_id)
    validation_ids = set(validation.sentence_id)
    test_ids = set(test.sentence_id)
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    return train, validation, test


def make_pipeline(classifier):
    return Pipeline([
        ("features", build_features()),
        ("classifier", classifier),
    ])


def show_metrics(name, actual, predicted):
    print(f"\n{name}")
    print(f"Accuracy:          {accuracy_score(actual, predicted):.4f}")
    print(f"Macro precision:   {precision_score(actual, predicted, labels=LABELS, average='macro', zero_division=0):.4f}")
    print(f"Macro recall:      {recall_score(actual, predicted, labels=LABELS, average='macro', zero_division=0):.4f}")
    print(f"Macro F1-score:    {f1_score(actual, predicted, labels=LABELS, average='macro', zero_division=0):.4f}")
    print("\nPer-class results:")
    print(classification_report(actual, predicted, labels=LABELS, zero_division=0))
    print("Confusion matrix (rows=actual, columns=predicted; ENG, FIL, OTH):")
    print(confusion_matrix(actual, predicted, labels=LABELS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="2627_CSINTSY_S40B_MC02Dataset.xlsx - all_sentences.csv",
        help="Path to the annotated CSV dataset",
    )
    parser.add_argument(
        "--output",
        default="trained_model.pkl",
        help="Output model filename",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.csv_path):
        raise FileNotFoundError(
            f"Dataset not found: {args.csv_path}\n"
            "Put the CSV in this folder or provide its full path."
        )

    data = pd.read_csv(args.csv_path)
    required = {"word", "label", "sentence_id"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    # Only the finalized token, label, and sentence ID columns are used.
    data = data[["word", "label", "sentence_id"]].copy()
    data["word"] = data["word"].fillna("").astype(str)
    data["label"] = data["label"].astype(str).str.strip().str.upper()
    data = data[data["word"].str.strip().ne("")].reset_index(drop=True)

    unexpected = sorted(set(data.label) - set(LABELS))
    if unexpected:
        raise ValueError(f"Unexpected labels found: {unexpected}")
    if data.label.isna().any():
        raise ValueError("Some rows have missing labels.")

    train, validation, test = split_by_sentence(data)
    print("DATASET SUMMARY")
    print(f"Total tokens: {len(data)}")
    print(f"Total Distinct sentences: {data.sentence_id.nunique()}")
    print(f"Training:   {len(train)} tokens / {train.sentence_id.nunique()} sentences")
    print(f"Validation: {len(validation)} tokens / {validation.sentence_id.nunique()} sentences")
    print(f"Test:       {len(test)} tokens / {test.sentence_id.nunique()} sentences")
    print("\nTraining label distribution:")
    print(train.label.value_counts().to_string())

    candidates = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=40,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    trained = {}
    print("\nVALIDATION COMPARISON")
    for name, classifier in candidates.items():
        pipeline = make_pipeline(classifier)
        pipeline.fit(train.word.tolist(), train.label.tolist())
        predictions = pipeline.predict(validation.word.tolist())
        macro_f1 = f1_score(
            validation.label, predictions, labels=LABELS,
            average="macro", zero_division=0
        )
        accuracy = accuracy_score(validation.label, predictions)
        trained[name] = (pipeline, macro_f1)
        print(f"{name}: validation accuracy={accuracy:.4f}, macro F1={macro_f1:.4f}")

    best_name = max(trained, key=lambda name: trained[name][1])
    best_model = trained[best_name][0]
    print(f"\nSelected model using validation macro F1: {best_name}")

    # Refit the selected configuration on train + validation, then evaluate once
    # on the held-out test set. The test set is not used for model selection.
    train_validation = pd.concat([train, validation], ignore_index=True)
    best_model.fit(
        train_validation.word.tolist(),
        train_validation.label.tolist(),
    )
    test_predictions = best_model.predict(test.word.tolist())
    show_metrics("FINAL HELD-OUT TEST RESULTS", test.label, test_predictions)

    bundle = {
        "model": best_model,
        "selected_model": best_name,
        "labels": LABELS,
        "feature_description": (
            "Character TF-IDF n-grams (2-5) plus word length, letter/vowel/ "
            "consonant counts and ratios, capitalization, digits, punctuation, "
            "prefixes, suffixes, and character shape."
        ),
        "random_state": RANDOM_STATE,
    }
    output_path = os.path.abspath(args.output)
    with open(output_path, "wb") as model_file:
        pickle.dump(bundle, model_file)
    print(f"\nSaved trained model to: {output_path}")
    print("The test set was used only for the final evaluation.")


if __name__ == "__main__":
    main()
