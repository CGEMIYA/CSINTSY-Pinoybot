# This file predicts word tokens into the given language labels (ENG, FIL, OTH)
# Model is trained by train_model.py (loaded by this file)

import os
import pickle
from typing import List

_MODEL = None
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.pkl")

def _load_model():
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

# Token prediction into labels (ENG, FIL, OTH)
def tag_language(tokens: List[str]) -> List[str]: 
    if not tokens:
        return []

    model = _load_model()
    predictions = model.predict([str(token) for token in tokens])

    return [str(tag) for tag in predictions]

def run_demo_tests():
    test_cases = [
        ["Love", "kita", "."],
        ["Nag", "lunch", "kami", "sa", "mall", "."],
        ["DLSU", "students", "ay", "masaya", "."],
        ["Pablo", "went", "home", "kahapon", "."],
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