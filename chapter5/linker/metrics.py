from __future__ import annotations


from collections import Counter
import math
from typing import Any, Mapping, Sequence

from .labels import LABELS


CONFUSION_LABELS = (*LABELS, "invalid")


def _divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def formal_metrics(
    gold: Sequence[str],
    predicted: Sequence[str],
    invalid: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Return the full-split metric schema, counting invalid rows as errors."""

    if len(gold) != len(predicted):
        raise ValueError("gold and prediction lengths differ")
    flags = [False] * len(gold) if invalid is None else list(invalid)
    if len(flags) != len(gold):
        raise ValueError("invalid flags and labels differ")
    confusion = [
        [0 for _predicted in CONFUSION_LABELS] for _gold in LABELS
    ]
    normalized: list[str] = []
    for truth, guess, is_invalid in zip(gold, predicted, flags):
        if truth not in LABELS:
            raise ValueError(f"unknown gold label: {truth}")
        effective = "invalid" if is_invalid or guess == "invalid" else str(guess)
        if effective not in CONFUSION_LABELS:
            raise ValueError(f"unknown prediction label: {guess}")
        confusion[LABELS.index(truth)][CONFUSION_LABELS.index(effective)] += 1
        normalized.append(effective)

    per_class: dict[str, Any] = {}
    f1_values: list[float] = []
    for index, label in enumerate(LABELS):
        true_positive = confusion[index][index]
        false_positive = (
            sum(confusion[row][index] for row in range(len(LABELS)))
            - true_positive
        )
        false_negative = sum(confusion[index]) - true_positive
        precision = _divide(
            true_positive, true_positive + false_positive
        )
        recall = _divide(true_positive, true_positive + false_negative)
        f1 = _divide(
            2.0 * precision * recall, precision + recall
        )
        f1_values.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[index]),
        }
    return {
        "accuracy": _divide(
            sum(truth == guess for truth, guess in zip(gold, normalized)),
            len(gold),
        ),
        "macro_f1": math.fsum(f1_values) / len(LABELS),
        "invalid_count": sum(guess == "invalid" for guess in normalized),
        "support": len(gold),
        "confusion_labels": list(CONFUSION_LABELS),
        "confusion_matrix": confusion,
        "per_class": per_class,
    }


def classification_metrics(gold, predicted):
    """Training metric schema with Invalid counted as a false negative."""
    full = formal_metrics(gold, [p if p in LABELS else 'invalid' for p in predicted])
    return dict(accuracy=full['accuracy'], macro_f1=full['macro_f1'],
                per_class=full['per_class'],
                confusion_ent_con_neu=[row[:len(LABELS)] for row in full['confusion_matrix']],
                invalid=full['invalid_count'], n=full['support'])


def compact_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "per_class": metrics["per_class"],
        "confusion_ent_con_neu": metrics["confusion_ent_con_neu"],
        "n": int(metrics["n"]),
    }


def strict_symbolic_metrics(gold, predicted):
    """Linker schema, retaining the breakdown of Invalid predictions."""
    result = classification_metrics(gold, predicted)
    invalid = Counter(truth for truth, guess in zip(gold, predicted) if guess not in LABELS)
    for label in LABELS:
        result['per_class'][label]['invalid_predictions'] = int(invalid[label])
    result['invalid_by_gold'] = dict(invalid)
    return result


from typing import AbstractSet


def assert_equivalent(
    actual: Any,
    expected: Any,
    *,
    path: str = "$",
    ignored_keys: AbstractSet[str] = frozenset(),
    tolerance: float = 1e-12,
) -> None:
    """Require equal structure and values, allowing floating-point roundoff."""

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise RuntimeError(f"Locked-result type differs at {path}")
        actual_keys = set(actual).difference(ignored_keys)
        expected_keys = set(expected).difference(ignored_keys)
        if actual_keys != expected_keys:
            raise RuntimeError(f"Locked-result keys differ at {path}")
        for key in expected_keys:
            assert_equivalent(
                actual[key],
                expected[key],
                path=f"{path}.{key}",
                ignored_keys=ignored_keys,
                tolerance=tolerance,
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise RuntimeError(f"Locked-result sequence differs at {path}")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            assert_equivalent(
                actual_item,
                expected_item,
                path=f"{path}[{index}]",
                ignored_keys=ignored_keys,
                tolerance=tolerance,
            )
        return
    if isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            float(actual), expected, rel_tol=tolerance, abs_tol=tolerance
        ):
            raise RuntimeError(
                f"Locked-result value differs at {path}: {actual!r} != {expected!r}"
            )
        return
    if actual != expected:
        raise RuntimeError(
            f"Locked-result value differs at {path}: {actual!r} != {expected!r}"
        )
