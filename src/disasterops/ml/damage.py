"""Building damage classification from paired very-high-resolution optical images (xBD)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
from scipy import ndimage
from torch import nn

from disasterops.ml import conformal

CLASSES = ("no_damage", "minor", "major", "destroyed")
CROP = 80
MIN_BUILDING_PIXELS = 60
TEST_EVENT = "hurricane-harvey"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Building:
    tile: str
    row: int
    col: int
    pixels: int
    label: int
    before: np.ndarray
    after: np.ndarray


def find_buildings(footprint: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Connected footprints as ``(row, col, pixels, label index)``, ignoring slivers."""
    labelled, _ = ndimage.label(footprint > 0)
    found = []
    for index, region in enumerate(ndimage.find_objects(labelled), start=1):
        pixels = int((labelled[region] == index).sum())
        if pixels >= MIN_BUILDING_PIXELS:
            rows, cols = region
            found.append(((rows.start + rows.stop) // 2, (cols.start + cols.stop) // 2, pixels, index))
    return found


def crop_pair(before: np.ndarray, after: np.ndarray, row: int, col: int, size: int = CROP):
    half = size // 2
    pad = ((half, half), (half, half), (0, 0))
    return tuple(np.pad(image, pad, mode="reflect")[row : row + size, col : col + size] for image in (before, after))


def extract(
    tile: str, before: np.ndarray, after: np.ndarray, footprint: np.ndarray, damage: np.ndarray
) -> list[Building]:
    """Cut one crop per building. Buildings xBD left unclassified are skipped."""
    labelled, _ = ndimage.label(footprint > 0)
    half = CROP // 2
    pad = ((half, half), (half, half), (0, 0))
    wide_before, wide_after = np.pad(before, pad, mode="reflect"), np.pad(after, pad, mode="reflect")
    out = []
    for row, col, pixels, index in find_buildings(footprint):
        window = (slice(max(0, row - 200), row + 200), slice(max(0, col - 200), col + 200))
        values = damage[window][labelled[window] == index]
        values = values[(values >= 1) & (values <= 4)]
        if values.size == 0:
            continue
        label = int(np.bincount(values, minlength=5).argmax()) - 1
        cut = (slice(row, row + CROP), slice(col, col + CROP))
        out.append(Building(tile, row, col, pixels, label, wide_before[cut].copy(), wide_after[cut].copy()))
    return out


def to_input(images: np.ndarray) -> torch.Tensor:
    scaled = (images.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(scaled).permute(0, 3, 1, 2)


class DamageNet(nn.Module):
    """Fixed ImageNet ConvNeXt features of both dates with one linear layer trained on xBD.

    A fully fine-tuned network scored far better on events it had seen and no better on a new
    one. This version trains in seconds, so its error can be measured by holding out each event
    in turn, and that measured error is what sets the ranges in a report.
    """

    SIZE = 160

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.encoder = timm.create_model(
            "convnext_atto.d2_in1k", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3)
        )
        self.head = nn.Linear(4 * sum(self.encoder.feature_info.channels()), len(CLASSES))
        distance = np.hypot(*(np.mgrid[:CROP, :CROP] - (CROP - 1) / 2))
        regions = np.stack([distance < 14, (distance >= 14) & (distance < CROP / 2)])
        self.register_buffer("regions", torch.tensor(regions[:, None], dtype=torch.float32), persistent=False)

    def pool(self, images: torch.Tensor) -> torch.Tensor:
        """Average each feature level over the building and, separately, over its surroundings."""
        images = nn.functional.interpolate(images, size=self.SIZE, mode="bilinear", align_corners=False)
        out = []
        for level in self.encoder(images):
            for weight in nn.functional.adaptive_avg_pool2d(self.regions, level.shape[-2:]):
                out.append((level * weight).sum((2, 3)) / weight.sum())
        return torch.cat(out, dim=1)

    def features(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        a, b = self.pool(before), self.pool(after)
        return torch.cat([b, b - a], dim=1)

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(before, after))


@dataclass
class DamageCalibration:
    """Fitted on predictions for events that were held out, never on events the model had seen."""

    level: float
    temperature: float
    # Conformal correction for each class count, in units of sqrt(buildings).
    count_scale: list[float]


class DamageClassifier:
    def __init__(self, model: DamageNet, calibration: DamageCalibration):
        self.model = model.eval()
        self.calibration = calibration

    @classmethod
    def load(cls, folder: Path) -> DamageClassifier:
        model = DamageNet()
        model.load_state_dict(torch.load(folder / "damage.pt", map_location="cpu", weights_only=True))
        return cls(model, DamageCalibration(**json.loads((folder / "damage-calibration.json").read_text("utf-8"))))

    @torch.inference_mode()
    def probabilities(self, before: np.ndarray, after: np.ndarray, batch: int = 64) -> np.ndarray:
        logits = [
            self.model(to_input(before[i : i + batch]), to_input(after[i : i + batch])).numpy()
            for i in range(0, len(before), batch)
        ]
        if not logits:
            return np.zeros((0, len(CLASSES)))
        return conformal.softmax(np.concatenate(logits).astype(np.float64), self.calibration.temperature)

    def count_interval(self, probabilities: np.ndarray, cls: int) -> tuple[float, float, float]:
        """Expected number of buildings in a class with its calibrated interval."""
        n = len(probabilities)
        expected = float(probabilities[:, cls].sum())
        half = self.calibration.count_scale[cls] * np.sqrt(max(n, 1))
        return expected, max(0.0, expected - half), min(float(n), expected + half)
