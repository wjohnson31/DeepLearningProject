"""Token-weighted summaries of detached expert assignment counts."""
from __future__ import annotations

import math


def summarize_counts(counts: list[int], target_tokens: int, top_k: int) -> dict:
    """Summarize a whole evaluation interval; expert indices are zero-based."""
    if not counts or target_tokens <= 0 or not 1 <= top_k <= len(counts):
        raise ValueError("counts, target_tokens and top_k must describe a nonempty evaluation")
    if any(not isinstance(value, int) or value < 0 for value in counts):
        raise ValueError("assignment counts must be nonnegative integers")
    assignments = target_tokens * top_k
    if sum(counts) != assignments:
        raise ValueError("expert counts must sum to top_k * evaluated target tokens")
    fractions = [value / assignments for value in counts]
    entropy = -sum(value * math.log(value) for value in fractions if value)
    return {
        "fractions": fractions,
        "normalized_entropy": entropy / math.log(len(counts)) if len(counts) > 1 else 1.0,
        "max_share": max(fractions),
        "inactive_experts": [index for index, value in enumerate(counts) if value == 0],
        "assignments": assignments,
        "target_tokens": target_tokens,
    }
