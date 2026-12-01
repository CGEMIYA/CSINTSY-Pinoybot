"""Feature extraction for PinoyBot's word-level language classifier."""

import re

VOWELS = set("aeiou")


def word_features(word):
    """Return orthographic features for one token (not dictionary lookups)."""
    token = str(word)
    lower = token.lower()
    letters = [char for char in lower if char.isalpha()]
    vowels = sum(char in VOWELS for char in letters)
    consonants = len(letters) - vowels

    features = {
        "length": len(token),
        "letter_count": len(letters),
        "vowel_count": vowels,
        "consonant_count": consonants,
        "vowel_ratio": vowels / len(letters) if letters else 0.0,
        "consonant_ratio": consonants / len(letters) if letters else 0.0,
        "digit_count": sum(char.isdigit() for char in token),
        "uppercase_count": sum(char.isupper() for char in token),
        "lowercase_count": sum(char.islower() for char in token),
        "punctuation_count": sum(not char.isalnum() for char in token),
        "has_uppercase": token.isupper(),
        "is_title_case": token.istitle(),
        "is_lowercase": token.islower(),
        "contains_digit": any(char.isdigit() for char in token),
        "contains_hyphen": "-" in token,
        "contains_apostrophe": "'" in token or "’" in token,
        "starts_with_vowel": bool(letters) and letters[0] in VOWELS,
        "ends_with_vowel": bool(letters) and letters[-1] in VOWELS,
        "first_char": lower[0] if lower else "<EMPTY>",
        "last_char": lower[-1] if lower else "<EMPTY>",
        "first_two": lower[:2] if len(lower) >= 2 else lower,
        "last_two": lower[-2:] if len(lower) >= 2 else lower,
        "first_three": lower[:3] if len(lower) >= 3 else lower,
        "last_three": lower[-3:] if len(lower) >= 3 else lower,
    }

    # Prefixes and suffixes are orthographic patterns, not dictionary entries.
    for size in (2, 3, 4):
        if len(lower) >= size:
            features[f"prefix_{size}"] = lower[:size]
            features[f"suffix_{size}"] = lower[-size:]

    # Character-class pattern, e.g. "Abc-12" -> "Xxx-99".
    features["shape"] = re.sub(r"[A-Z]", "X", token)
    features["shape"] = re.sub(r"[a-z]", "x", features["shape"])
    features["shape"] = re.sub(r"[0-9]", "9", features["shape"])
    return features


def words_to_feature_dicts(words):
    """Convert a collection of tokens into feature dictionaries."""
    return [word_features(word) for word in words]
