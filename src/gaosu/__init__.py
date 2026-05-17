"""Highway vehicle counting package."""

from __future__ import annotations

import os

if os.environ.get("NO_ALBUMENTATIONS_UPDATE") is None:
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

__all__ = ["__version__"]

__version__ = "0.1.0"
