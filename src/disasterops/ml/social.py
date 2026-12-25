"""Humanitarian category classification of social posts (HumAID)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from disasterops.ml import conformal

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLASSES = (
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
)
TEST_EVENTS = ("srilanka_floods_2017", "hurricane_harvey_2017")
CALIBRATION_EVENT = "kerala_floods_2018"
MAX_TOKENS = 64
TWITTER_EPOCH_MS = 1_288_834_974_657


def posted_at(tweet_id: str | int) -> datetime:
    """Tweet IDs encode their creation time, so no extra metadata is needed."""
    return datetime.fromtimestamp(((int(tweet_id) >> 22) + TWITTER_EPOCH_MS) / 1000, tz=UTC)


def read_event(folder: Path, splits: tuple[str, ...] = ("train", "dev", "test")) -> list[dict]:
    rows: list[dict] = []
    for split in splits:
        text = (folder / f"{split}.json").read_text(encoding="utf-8")
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            loaded = [json.loads(line) for line in text.splitlines() if line.strip()]
        rows.extend(r for r in loaded if r["class_label"] in CLASSES)
    return rows


@dataclass
class SocialCalibration:
    level: float
    temperature: float
    set_cutoff: float


class SocialClassifier:
    def __init__(self, model, tokenizer, calibration: SocialCalibration):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.calibration = calibration

    @classmethod
    def load(cls, folder: Path) -> SocialClassifier:
        path = folder / "social"
        return cls(
            AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True),
            AutoTokenizer.from_pretrained(path, local_files_only=True),
            SocialCalibration(**json.loads((folder / "social-calibration.json").read_text("utf-8"))),
        )

    @torch.inference_mode()
    def logits(self, texts: list[str], batch: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(CLASSES)))
        # Sorting by length keeps padding, and therefore time, low.
        order = np.argsort([len(t) for t in texts])
        out = np.empty((len(texts), len(CLASSES)))
        for start in range(0, len(texts), batch):
            index = order[start : start + batch]
            encoded = self.tokenizer(
                [texts[i] for i in index], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
            )
            out[index] = self.model(**encoded).logits.numpy()
        return out

    def probabilities(self, texts: list[str]) -> np.ndarray:
        return conformal.softmax(self.logits(texts), self.calibration.temperature) if texts else self.logits(texts)

    def sets(self, probabilities: np.ndarray) -> np.ndarray:
        return conformal.label_sets(probabilities, self.calibration.set_cutoff)
