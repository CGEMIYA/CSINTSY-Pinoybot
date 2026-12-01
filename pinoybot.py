"""PinoyBot: Filipino-English code-switched word-level language identifier."""

import os
import pickle
from typing import List

_MODEL = None
_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.pkl")


def _load_model():
    """Load the separately trained model once, when first needed."""
    global _MODEL
    if _MODEL is None:
        if not os.path.isfile(_MODEL_PATH):
            raise FileNotFoundError(
                "trained_model.pkl was not found. Run train_model.py first."
            )
        with open(_MODEL_PATH, "rb") as model_file:
            _MODEL = pickle.load(model_file)["model"]
    return _MODEL


def tag_language(tokens: List[str]) -> List[str]:
    """Return one ENG, FIL, or OTH prediction for every input token."""
    if not tokens:
        return []
    model = _load_model()
    predictions = model.predict([str(token) for token in tokens])
    return [str(tag) for tag in predictions]


if __name__ == "__main__":
    example_tokens = ["Love", "kita", "."]
    print("Tokens:", example_tokens)
    print("Tags:", tag_language(example_tokens))
