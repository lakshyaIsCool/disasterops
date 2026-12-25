"""Turn water probabilities into nested masks and calibrated area and exposure intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from disasterops.data.pack import Sector
from disasterops.ml.flood import CHIP, FloodCalibration, area_features

PIXEL_KM2 = 0.0001


@dataclass(frozen=True)
class SectorExtent:
    """Three nested floodwater masks for one sector: inner, best and outer."""

    sector: Sector
    probability: np.ndarray
    valid: np.ndarray
    permanent: np.ndarray
    inner: np.ndarray
    best: np.ndarray
    outer: np.ndarray
    water_interval: tuple[float, float, float]
    # Every place where water cannot be ruled out. The other masks have the right total area, but
    # this one is calibrated so that it misses few wet pixels. Shelter sites must lie outside it.
    caution: np.ndarray

    def flooded_share(self) -> tuple[float, float, float]:
        """Share of valid pixels under non-permanent water, as (lower, best, upper)."""
        total = max(int(self.valid.sum()), 1)
        return tuple(float(m.sum()) / total for m in (self.inner, self.best, self.outer))  # type: ignore[return-value]

    def flooded_km2(self) -> tuple[float, float, float]:
        return tuple(float(m.sum()) * PIXEL_KM2 for m in (self.inner, self.best, self.outer))  # type: ignore[return-value]


def _mask_with_area(probability: np.ndarray, valid: np.ndarray, share: float) -> np.ndarray:
    """The wettest pixels covering ``share`` of the valid area."""
    count = round(share * int(valid.sum()))
    if count <= 0:
        return np.zeros_like(valid)
    values = probability[valid]
    cut = np.partition(values, values.size - count)[values.size - count]
    return valid & (probability >= cut)


def sector_extent(
    sector: Sector, probability: np.ndarray, valid: np.ndarray, permanent: np.ndarray, calibration: FloodCalibration
) -> SectorExtent:
    """Build masks whose areas equal the calibrated lower, best and upper water area.

    The interval is calibrated for area. Applying it to people or buildings assumes the
    wettest pixels flood first, which the benchmark checks against hand-drawn labels.
    """
    low, high = calibration.fraction_interval(area_features(probability, valid))
    share = float((probability[valid] > calibration.best_threshold).mean()) if valid.any() else 0.0
    share = float(np.clip(share, low, high))
    inner, best, outer = (_mask_with_area(probability, valid, s) & ~permanent for s in (low, share, high))
    caution = outer | permanent | (valid & (probability > calibration.outer_threshold))
    return SectorExtent(sector, probability, valid, permanent, inner, best, outer, (low, share, high), caution)


def population_in(mask: np.ndarray, population: np.ndarray) -> float:
    """People inside a mask, splitting each population cell by the share of it that is covered."""
    cells = population.shape[0]
    index = np.minimum((np.arange(CHIP) * cells) // CHIP, cells - 1)
    flat = (index[:, None] * cells + index[None, :]).ravel()
    covered = np.bincount(flat, weights=mask.ravel().astype(float), minlength=cells * cells)
    size = np.bincount(flat, minlength=cells * cells)
    return float((population.ravel() * covered / size).sum())


def to_pixels(lonlat: np.ndarray, sector: Sector) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, columns and an inside flag for points given as ``[[lon, lat], ...]``."""
    assert sector.bounds is not None
    west, south, east, north = sector.bounds
    cols = np.floor((lonlat[:, 0] - west) / (east - west) * CHIP).astype(int)
    rows = np.floor((north - lonlat[:, 1]) / (north - south) * CHIP).astype(int)
    inside = (rows >= 0) & (rows < CHIP) & (cols >= 0) & (cols < CHIP)
    return rows, cols, inside


def points_in(mask: np.ndarray, lonlat: np.ndarray, sector: Sector) -> int:
    rows, cols, inside = to_pixels(lonlat, sector)
    return int(mask[rows[inside], cols[inside]].sum())


def residents_of_buildings(
    masks: tuple[np.ndarray, ...], population: np.ndarray, lonlat: np.ndarray, sector: Sector
) -> tuple[tuple[float, ...], float]:
    """Residents whose building stands in each mask, and residents who have a mapped building at all.

    The people of a population cell are shared equally between the buildings mapped in it. Cells
    without a mapped building are left out, so the second figure says how much of the sector this covers.
    """
    rows, cols, inside = to_pixels(lonlat, sector)
    rows, cols, cells = rows[inside], cols[inside], population.shape[0]
    cell = np.minimum(rows * cells // CHIP, cells - 1) * cells + np.minimum(cols * cells // CHIP, cells - 1)
    share = population.ravel()[cell] / np.bincount(cell, minlength=population.size)[cell]
    return tuple(float(share[mask[rows, cols]].sum()) for mask in masks), float(share.sum())
