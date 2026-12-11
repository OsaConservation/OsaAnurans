"""Species-specific candidate scoring and similarity allocation."""

import math

_LN_2 = math.log(2)


def similarity_fraction(positive_recording_count: int, balance: float = 25) -> float:
    """Allocate more similarity matches when positive recording coverage is small."""
    if type(positive_recording_count) is not int or positive_recording_count < 0:
        raise ValueError("positive_recording_count must be a nonnegative integer")
    if isinstance(balance, bool) or not math.isfinite(balance) or balance <= 0:
        raise ValueError("similarity balance must be finite and positive")
    return balance / (balance + positive_recording_count)


def score_candidate(probability: float, context: dict | None = None) -> float:
    """Return Bernoulli entropy in bits, with 1 for maximum uncertainty."""
    probability = float(probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Candidate probability must be finite and between zero and one")
    if probability in (0, 1):
        return 0.0
    p = min(probability, 1 - probability)
    return min(1.0, -p * math.log2(p) - (1 - p) * math.log1p(-p) / _LN_2)
