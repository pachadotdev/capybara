"""Fixed-effects regression backed by capybara's C++ core."""

from ._model import ModelResult, feglm, felm, fepoisson

__all__ = ["ModelResult", "felm", "feglm", "fepoisson"]
