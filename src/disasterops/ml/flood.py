"""Water segmentation on Sentinel-1 SAR (Sen1Floods11), with event-held-out calibration."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import timm
import torch
from sklearn.linear_model import QuantileRegressor
from torch import nn
from torch.nn import functional as F

from disasterops.ml import conformal

log = logging.getLogger(__name__)

CHIP = 512
MIN_WATER_PIXELS = 100
CALIBRATION_EVENTS = ("Bolivia", "Mekong", "Nigeria", "Spain")
TEST_EVENT = "Sri-Lanka"
# Mean and standard deviation of VV, VH and VV-VH in dB over the training events.
MEAN = np.array([-10.5, -17.4, 6.9], dtype=np.float32)
STD = np.array([4.2, 4.9, 2.9], dtype=np.float32)
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def event_of(chip_id: str) -> str:
    return chip_id.rsplit("_", 1)[0]


def read_sar(path: Path) -> np.ndarray:
    """Read VV and VH in dB. Pixels without data come back as NaN in both bands."""
    with rasterio.open(path) as source:
        bands = source.read().astype(np.float32)
    bands[:, ~np.isfinite(bands).all(axis=0) | (bands == 0).all(axis=0)] = np.nan
    return bands


def to_input(sar: np.ndarray) -> np.ndarray:
    """Normalise SAR to the three channels the encoder expects."""
    vv, vh = np.clip(np.nan_to_num(sar, nan=-50.0), -50, 10)
    stacked = np.stack([vv, vh, vv - vh])
    return (stacked - MEAN[:, None, None]) / STD[:, None, None]


class FloodNet(nn.Module):
    """A U-Net with an ImageNet-pretrained ConvNeXt encoder.

    The head works at half resolution (20 m). Radar speckle makes single 10 m pixels unreliable
    anyway, and a full-resolution head took 85% of the training time.
    """

    def __init__(self, pretrained: bool = False, width: int = 48):
        super().__init__()
        self.encoder = timm.create_model("convnext_atto.d2_in1k", pretrained=pretrained, features_only=True)
        channels = self.encoder.feature_info.channels()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.GELU())
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.smooth = nn.ModuleList(self._block(width, width) for _ in channels)
        self.head = nn.Sequential(self._block(width + 16, 24), nn.Conv2d(24, 1, 1))

    @staticmethod
    def _block(inside: int, outside: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(inside, outside, 3, padding=1), nn.BatchNorm2d(outside), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [layer(f) for layer, f in zip(self.lateral, self.encoder(x), strict=True)]
        top = self.smooth[-1](features[-1])
        for smooth, feature in zip(reversed(self.smooth[:-1]), reversed(features[:-1]), strict=True):
            top = smooth(feature + F.interpolate(top, size=feature.shape[-2:], mode="nearest"))
        fine = self.stem(x)
        top = F.interpolate(top, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(torch.cat([top, fine], dim=1))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)


@dataclass
class ChipStats:
    """What calibration needs to know about one chip."""

    chip_id: str
    truth: float
    features: np.ndarray
    fnr: np.ndarray
    area_at: np.ndarray


FEATURE_NAMES = ("predicted", "mean_probability", "uncertain_share", "high_confidence")


def area_features(probability: np.ndarray, valid: np.ndarray) -> np.ndarray:
    p = probability[valid]
    if p.size == 0:
        return np.zeros(len(FEATURE_NAMES))
    return np.array([(p > 0.5).mean(), p.mean(), ((p > 0.2) & (p < 0.8)).mean(), (p > 0.8).mean()])


def chip_stats(chip_id: str, probability: np.ndarray, label: np.ndarray) -> ChipStats:
    valid = label >= 0
    p, y = probability[valid], label[valid] == 1
    positives = np.sort(p[y])
    everything = np.sort(p)
    fnr = np.searchsorted(positives, THRESHOLDS, side="right") / max(positives.size, 1)
    area = 1 - np.searchsorted(everything, THRESHOLDS, side="right") / max(everything.size, 1)
    return ChipStats(chip_id, float(y.mean()) if y.size else 0.0, area_features(probability, valid), fnr, area)


# Fractions live in [0, 1] and most are small, so the quantile regression works on square roots.
def _fit_band(level: float):
    tail = (1 - level) / 2

    def fit(x: np.ndarray, y: np.ndarray):
        root_x, root_y = np.sqrt(x), np.sqrt(y)
        models = [
            QuantileRegressor(quantile=q, alpha=1e-3, solver="highs").fit(root_x, root_y) for q in (tail, 1 - tail)
        ]

        def predict(new: np.ndarray):
            low, high = (m.predict(np.sqrt(new)) for m in models)
            return np.minimum(low, high), np.maximum(low, high)

        predict.models = models  # type: ignore[attr-defined]
        return predict

    return fit


@dataclass
class FloodCalibration:
    """Everything needed to turn probabilities into masks and intervals."""

    level: float
    coefficients: list[list[float]]
    intercepts: list[float]
    correction: float
    outer_threshold: float
    outer_alpha: float
    outer_reached: bool
    best_threshold: float

    def fraction_interval(self, features: np.ndarray) -> tuple[float, float]:
        root = np.sqrt(features)
        ends = sorted(float(np.dot(c, root) + b) for c, b in zip(self.coefficients, self.intercepts, strict=True))
        low, high = max(0.0, ends[0] - self.correction), max(0.0, ends[1] + self.correction)
        return min(1.0, low**2), min(1.0, high**2)


def calibrate(
    stats: list[ChipStats], best_threshold: float, level: float = 0.9, alpha: float = 0.1
) -> FloodCalibration:
    x = np.stack([s.features for s in stats])
    y = np.array([s.truth for s in stats])
    groups = np.array([event_of(s.chip_id) for s in stats])
    fit = _fit_band(level)
    # Scores are computed on the square-root scale the regression works in.
    correction = conformal.grouped_cqr(x, np.sqrt(y), groups, lambda a, b: fit(a, b**2), level)
    predict = fit(x, y)
    wet = [s for s in stats if s.truth * CHIP * CHIP >= MIN_WATER_PIXELS]
    outer, reached = conformal.risk_controlling_threshold(np.stack([s.fnr for s in wet]), THRESHOLDS, alpha)
    return FloodCalibration(
        level=level,
        coefficients=[m.coef_.tolist() for m in predict.models],
        intercepts=[float(m.intercept_) for m in predict.models],
        correction=float(correction),
        outer_threshold=outer,
        outer_alpha=alpha,
        outer_reached=reached,
        best_threshold=best_threshold,
    )


class FloodSegmenter:
    """Trained network plus calibration, ready for inference."""

    def __init__(self, model: FloodNet, calibration: FloodCalibration):
        self.model = model.eval()
        self.calibration = calibration

    @classmethod
    def load(cls, folder: Path) -> FloodSegmenter:
        model = FloodNet()
        model.load_state_dict(torch.load(folder / "flood.pt", map_location="cpu", weights_only=True))
        return cls(model, FloodCalibration(**json.loads((folder / "flood-calibration.json").read_text("utf-8"))))

    @torch.inference_mode()
    def probabilities(self, chips: list[np.ndarray], batch: int = 4) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for start in range(0, len(chips), batch):
            x = torch.from_numpy(np.stack([to_input(c) for c in chips[start : start + batch]]))
            out.extend(torch.sigmoid(self.model(x)).numpy())
        return out


def masked_loss(logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Cross-entropy plus soft Dice over labelled pixels only."""
    valid = (label >= 0).float()
    target = (label == 1).float()
    weight = torch.where(target > 0, 3.0, 1.0) * valid
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum() / weight.sum().clamp(1)
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + (target * valid).sum() + 1)
    return bce + dice


def iou_counts(probability: np.ndarray, label: np.ndarray, threshold: float) -> np.ndarray:
    valid = label >= 0
    p, y = probability[valid] > threshold, label[valid] == 1
    return np.array([(p & y).sum(), (p & ~y).sum(), (~p & y).sum()], dtype=np.int64)


def otsu_threshold(values: np.ndarray) -> float:
    """The classical SAR baseline: split VH backscatter where between-class variance peaks."""
    counts, edges = np.histogram(values, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(counts)
    total = weight[-1]
    mean = np.cumsum(counts * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean[-1] * weight / total - mean) ** 2 / (weight * (total - weight))
    return float(centres[np.nanargmax(between)])


def cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
