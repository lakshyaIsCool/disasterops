"""Load each trained model once, on first use, and share it between runs."""

from __future__ import annotations

import json
import threading
from functools import cached_property
from pathlib import Path
from typing import Any


class ModelRegistry:
    def __init__(self, folder: Path):
        self.folder = folder
        self._lock = threading.RLock()

    @cached_property
    def flood(self):
        from disasterops.ml.flood import FloodSegmenter

        with self._lock:
            return FloodSegmenter.load(self.folder)

    @cached_property
    def damage(self):
        from disasterops.ml.damage import DamageClassifier

        with self._lock:
            return DamageClassifier.load(self.folder)

    @cached_property
    def social(self):
        from disasterops.ml.social import SocialClassifier

        with self._lock:
            return SocialClassifier.load(self.folder)

    def metrics(self) -> dict[str, Any]:
        """Held-out scores written by the training run."""
        out = {}
        for name in ("flood", "damage", "social"):
            path = self.folder / f"{name}-metrics.json"
            if path.exists():
                out[name] = json.loads(path.read_text("utf-8"))
        return out
