"""Centralized path resolution and safe directory utilities."""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Return the absolute path to the repository root directory.

    Resolves from: <root>/backend/src/recommender/utils/paths.py
    """
    return Path(__file__).resolve().parents[4]


def resolve_project_path(
    path_value: str | Path,
    base_dir: Path | None = None,
    *,
    allow_outside_base: bool = False,
) -> Path:
    """Resolve a relative or absolute path safely against ``base_dir``.

    Args:
        path_value: Relative or absolute path string or Path object.
        base_dir: Anchor directory. Defaults to the project root.
        allow_outside_base: If False, raises ValueError when the resolved path
            escapes ``base_dir`` (guards against path traversal).

    Returns:
        Resolved absolute ``Path``.

    Raises:
        ValueError: If ``path_value`` is empty or escapes ``base_dir``.
    """
    if not str(path_value).strip():
        raise ValueError("Path value must not be empty.")

    anchor = (base_dir or get_project_root()).resolve()
    raw_path = Path(path_value)
    resolved = raw_path.resolve() if raw_path.is_absolute() else (anchor / raw_path).resolve()

    if not allow_outside_base:
        try:
            resolved.relative_to(anchor)
        except ValueError as exc:
            raise ValueError(
                f"Resolved path '{resolved}' escapes base directory '{anchor}'."
            ) from exc

    return resolved


def ensure_directory(path: Path) -> Path:
    """Create directory (and parents) if it does not exist and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
