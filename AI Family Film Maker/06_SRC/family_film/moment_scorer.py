import math


SEMANTIC_FIELDS = ("emotional_value", "family_interaction", "event_uniqueness")


def score(weights, visual, audio, annotations=None):
    annotations = annotations or {}
    factors = {field: annotations.get(field) for field in SEMANTIC_FIELDS}
    factors.update(visual_quality=visual, audio_quality=audio)
    if any(not isinstance(weights[key], (int, float)) or not math.isfinite(weights[key])
           or weights[key] < 0 for key in factors) or not math.isclose(
               sum(weights[key] for key in factors), 1.0, abs_tol=1e-6):
        raise ValueError("Score weights must be finite, nonnegative, and sum to 1")
    for value in factors.values():
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
            raise ValueError("Moment factors must be numbers from 0 to 1 or null (Unknown)")
    coverage = sum(weights[key] for key, value in factors.items() if value is not None)
    total = sum(weights[key] * value for key, value in factors.items() if value is not None)
    return {
        "factors": factors,
        "weighted_known": round(total / coverage, 4) if coverage else None,
        "weight_covered": round(coverage, 4),
        "unknown": [key for key, value in factors.items() if value is None],
    }
