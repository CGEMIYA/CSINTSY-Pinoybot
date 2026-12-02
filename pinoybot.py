"""PinoyBot: Filipino-English code-switched word-level language identifier.

The model is trained separately by train_model.py. This file loads that
trained pipeline and uses it to predict ENG, FIL, or OTH for each token.
"""

import os
import pickle
from typing import List

_MODEL = None
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.pkl")


def _load_model():
    """Load the trained model once and reuse it for later calls."""
    global _MODEL

    if _MODEL is None:
        if not os.path.isfile(_MODEL_PATH):
            raise FileNotFoundError(
                "trained_model.pkl was not found. Run train_model.py first."
            )

        with open(_MODEL_PATH, "rb") as model_file:
            model_bundle = pickle.load(model_file)
            _MODEL = model_bundle["model"]

    return _MODEL


def tag_language(tokens: List[str]) -> List[str]: 
    """Predicts ["Love", "kita", "."] -> into labels like [ENG, FIL,OTH]"""
    """Predict one language label for every token in the input list."""
    if not tokens:
        return [] #returns an empty list

    model = _load_model()
    predictions = model.predict([str(token) for token in tokens])

    return [str(tag) for tag in predictions]


def run_demo_tests():
    """Runs the four sample inputs and display each token with its prediction."""
    test_cases = [
        ["Love", "kita", "."],
        ["Nag", "lunch", "kami", "sa", "mall", "."],
        ["DLSU", "students", "ay", "masaya", "."],
        ["Pablo", "went", "home", "kahapon", "."],#If Pablo is an OTH then its a dataset problem
        #Since we already have a bunch of capitalization features on feature extraction, we can assume that
        #It could be a problem with the dataset
    ["Pablo", "pablo", "PABLO",],
    ["Manila", "manila", "MANILA"],
    ["Love", "love", "LOVE"]

    ]

    for case_number, tokens in enumerate(test_cases, start=1):
        predictions = tag_language(tokens)

        print(f"\nTEST CASE {case_number}")
        print("Tokens:     ", tokens)
        print("Predictions:", predictions)
        print("Token-by-token:")
        for token, label in zip(tokens, predictions):
            print(f"  {token:<12} -> {label}")


if __name__ == "__main__":
    run_demo_tests()