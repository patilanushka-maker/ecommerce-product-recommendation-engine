"""Reusable validation helpers for application configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def validate_choice(value: str, allowed: Sequence[str], name: str) -> str:
    """Validate that ``value`` belongs to ``allowed`` choices."""
    if value not in allowed:
        raise ValueError(
            f"Invalid {name}='{value}'. Allowed values: {', '.join(allowed)}."
        )
    return value


def validate_int_range(
    value: int,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that an integer falls within optional inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def validate_probability(value: float, name: str) -> float:
    """Validate that a float lies within the closed interval [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}.")
    numeric = float(value)
    if not (0.0 <= numeric <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {numeric}.")
    return numeric


def validate_non_negative_weights(
    weights: Mapping[str, float],
    name: str = "weights",
) -> dict[str, float]:
    """Validate that all weights are non-negative and their sum is strictly positive."""
    if not weights:
        raise ValueError(f"{name} must not be empty.")

    validated: dict[str, float] = {}
    total = 0.0
    for key, raw_val in weights.items():
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(
                f"{name}['{key}'] must be numeric, got {type(raw_val).__name__}."
            )
        val = float(raw_val)
        if val < 0.0:
            raise ValueError(f"{name}['{key}'] must be >= 0.0, got {val}.")
        validated[key] = val
        total += val

    if total <= 0.0:
        raise ValueError(f"Sum of {name} must be > 0.0, got {total}.")

    return validated
