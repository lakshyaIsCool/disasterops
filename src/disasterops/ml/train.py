"""Train, calibrate and evaluate the three models.

    python -m disasterops.ml.train flood|damage|social [--epochs N] [--threads N]

Splits are by disaster, never by random sample: a model is trained on some events,
calibrated on others and scored on one it has never seen. Each run writes weights, a
calibration file and a metrics file (with a simple baseline) to the artifact directory.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from disasterops.config import get_settings
from disasterops.ml import conformal, damage, flood, social

log = logging.getLogger("train")
SEED = 20170530


def _write(name: str, value: dict) -> None:
    folder = get_settings().artifact_dir / "models"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def _set_lr(optimizer: torch.optim.Optimizer, factor: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor


def _optimizer(encoder, rest, encoder_lr: float, rest_lr: float) -> torch.optim.Optimizer:
    groups = [{"params": list(encoder), "lr": encoder_lr}, {"params": list(rest), "lr": rest_lr}]
    for group in groups:
        group["base_lr"] = group["lr"]
    return torch.optim.AdamW(groups, weight_decay=0.02)


# --- Flood -----------------------------------------------------------------------------


def load_flood_chips(root: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read every chip once into a compact on-disk cache (centi-dB as int16)."""
    cache = root / "cache"
    ids_file, sar_file, label_file = (cache / f"flood-{n}" for n in ("ids.json", "sar.npy", "label.npy"))
    if not label_file.exists():
        import rasterio

        cache.mkdir(parents=True, exist_ok=True)
        ids = sorted(p.name.removesuffix("_S1Hand.tif") for p in (root / "sen1floods11/S1Hand").glob("*.tif"))
        sar = np.lib.format.open_memmap(sar_file, "w+", np.int16, (len(ids), 2, flood.CHIP, flood.CHIP))
        labels = np.empty((len(ids), flood.CHIP, flood.CHIP), np.int8)
        for i, chip in enumerate(ids):
            bands = flood.read_sar(root / f"sen1floods11/S1Hand/{chip}_S1Hand.tif")
            with rasterio.open(root / f"sen1floods11/LabelHand/{chip}_LabelHand.tif") as source:
                labels[i] = source.read(1)
            labels[i][np.isnan(bands[0])] = -1
            sar[i] = np.round(np.clip(np.nan_to_num(bands, nan=-50.0), -50, 50) * 100)
        sar.flush()
        ids_file.write_text(json.dumps(ids), encoding="utf-8")
        np.save(label_file, labels)
    return json.loads(ids_file.read_text("utf-8")), np.load(sar_file, mmap_mode="r"), np.load(label_file)


def _flood_batch(sar, labels, picks, rng, size: int = 256):
    xs, ys = [], []
    for i in picks:
        water = np.argwhere(labels[i][::8, ::8] == 1) * 8
        if len(water) and rng.random() < 0.6:
            row, col = np.clip(water[rng.integers(len(water))] - rng.integers(0, size, 2), 0, flood.CHIP - size)
        else:
            row, col = rng.integers(0, flood.CHIP - size + 1, 2)
        window = (slice(row, row + size), slice(col, col + size))
        x = sar[i][(slice(None), *window)].astype(np.float32) / 100 + rng.normal(0, 0.7, (2, 1, 1)).astype(np.float32)
        x, y = flood.to_input(x), labels[i][window]
        turns = int(rng.integers(4))
        x, y = np.rot90(x, turns, (1, 2)), np.rot90(y, turns)
        if rng.random() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        xs.append(x.copy())
        ys.append(y.copy())
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def _predict_chips(model, sar, picks) -> dict[int, np.ndarray]:
    model.eval()
    out = {}
    with torch.inference_mode():
        for start in range(0, len(picks), 4):
            batch = picks[start : start + 4]
            x = torch.from_numpy(np.stack([flood.to_input(sar[i].astype(np.float32) / 100) for i in batch]))
            for i, p in zip(batch, torch.sigmoid(model(x)).numpy(), strict=True):
                out[int(i)] = p.astype(np.float32)
    return out


def _iou(counts: np.ndarray) -> float:
    return float(counts[0] / max(1, counts.sum()))


def train_flood(epochs: int, seed: int = SEED) -> dict:
    """Train on six events, then calibrate and test on others. ``epochs=0`` reuses the saved weights."""
    settings = get_settings()
    ids, sar, labels = load_flood_chips(settings.data_dir)
    events = np.array([flood.event_of(i) for i in ids])
    test = np.flatnonzero(events == flood.TEST_EVENT)
    held = np.flatnonzero(np.isin(events, flood.CALIBRATION_EVENTS))
    rest = np.flatnonzero(~np.isin(events, (*flood.CALIBRATION_EVENTS, flood.TEST_EVENT)))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rng.shuffle(rest)
    validation, training = rest[: len(rest) // 10], rest[len(rest) // 10 :]
    log.info(
        "flood: %d train, %d validation, %d calibration, %d test chips", *map(len, (training, validation, held, test))
    )

    if epochs == 0:
        model = flood.FloodNet()
        model.load_state_dict(torch.load(settings.artifact_dir / "models" / "flood.pt", weights_only=True))
        return evaluate_flood(model, ids, sar, labels, validation, held, test)
    model = flood.FloodNet(pretrained=True)
    encoder = list(model.encoder.parameters())
    known = {id(p) for p in encoder}
    optimizer = _optimizer(encoder, (p for p in model.parameters() if id(p) not in known), 2e-4, 2e-3)
    batch, best, state = 8, -1.0, None
    total = epochs * (len(training) // batch)
    step, started = 0, time.time()
    for epoch in range(epochs):
        model.train()
        order, losses = rng.permutation(training), []
        for start in range(0, len(order) - batch + 1, batch):
            _set_lr(optimizer, flood.cosine(step, total, 40))
            x, y = _flood_batch(sar, labels, order[start : start + batch], rng)
            loss = flood.masked_loss(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            step += 1
        if epoch % 3 == 2 or epoch == epochs - 1:
            predicted = _predict_chips(model, sar, validation)
            score = _iou(np.sum([flood.iou_counts(predicted[i], labels[i], 0.5) for i in validation], axis=0))
            log.info(
                "epoch %d loss %.3f val IoU %.3f (%.0fs)", epoch + 1, np.mean(losses), score, time.time() - started
            )
            if score > best:
                best, state = score, {k: v.clone() for k, v in model.state_dict().items()}
    assert state is not None
    model.load_state_dict(state)
    folder = settings.artifact_dir / "models"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "flood.pt")
    return evaluate_flood(model, ids, sar, labels, validation, held, test)


def evaluate_flood(model, ids, sar, labels, validation, held, test) -> dict:
    predicted = _predict_chips(model, sar, np.concatenate([validation, held, test]))
    candidates = [0.3, 0.4, 0.5, 0.6, 0.7]
    ious = [_iou(np.sum([flood.iou_counts(predicted[i], labels[i], t) for i in held], axis=0)) for t in candidates]
    threshold = candidates[int(np.argmax(ious))]
    calibration = flood.calibrate([flood.chip_stats(ids[i], predicted[i], labels[i]) for i in held], threshold)
    _write("flood-calibration.json", asdict(calibration))

    def summary(picks) -> dict:
        counts = np.sum([flood.iou_counts(predicted[i], labels[i], threshold) for i in picks], axis=0)
        tp, fp, fn = counts
        stats = [flood.chip_stats(ids[i], predicted[i], labels[i]) for i in picks]
        bands = np.array([calibration.fraction_interval(s.features) for s in stats])
        truth = np.array([s.truth for s in stats])
        at = int(np.argmin(abs(flood.THRESHOLDS - calibration.outer_threshold)))
        wet = [s for s in stats if s.truth * flood.CHIP**2 >= flood.MIN_WATER_PIXELS]
        baseline = np.zeros(3, np.int64)
        for i in picks:
            vh = sar[i][1].astype(np.float32) / 100
            cut = flood.otsu_threshold(vh[labels[i] >= 0]) if (labels[i] >= 0).any() else -99
            baseline += flood.iou_counts((vh < cut).astype(np.float32), labels[i], 0.5)
        return {
            "chips": len(picks),
            "iou_water": _iou(counts),
            "precision": float(tp / max(1, tp + fp)),
            "recall": float(tp / max(1, tp + fn)),
            "baseline_otsu_iou": _iou(baseline),
            "area_interval": asdict(conformal.coverage(truth, bands[:, 0], bands[:, 1])),
            "outer_mask_mean_fnr": float(np.mean([s.fnr[at] for s in wet])) if wet else None,
            "outer_mask_mean_area": float(np.mean([s.area_at[at] for s in stats])),
            "true_mean_area": float(truth.mean()),
        }

    metrics = {
        "dataset": "Sen1Floods11 v1.1 hand-labelled",
        "threshold": threshold,
        "outer_threshold": calibration.outer_threshold,
        "outer_target_fnr": calibration.outer_alpha,
        "outer_target_reached": calibration.outer_reached,
        "nominal_level": calibration.level,
        "validation": summary(validation),
        "calibration_events": {"events": list(flood.CALIBRATION_EVENTS), **summary(held)},
        "test_event": {"event": flood.TEST_EVENT, **summary(test)},
    }
    _write("flood-metrics.json", metrics)
    return metrics


# --- Damage ----------------------------------------------------------------------------


def load_buildings(root: Path) -> dict[str, np.ndarray]:
    """Cut building crops out of the xBD shards once and cache them."""
    cache = root / "cache" / "xbd-buildings.npz"
    if not cache.exists():
        import pyarrow.parquet as pq
        from PIL import Image

        def image(cell: dict) -> np.ndarray:
            return np.asarray(Image.open(io.BytesIO(cell["bytes"])))

        found: list[damage.Building] = []
        for shard in sorted((root / "xbd/shards").glob("*.parquet")):
            for part in pq.ParquetFile(shard).iter_batches(batch_size=4):
                for row in part.to_pylist():
                    footprint = image(row["t1_mask"])
                    if not footprint.any():
                        continue
                    name = shard.name.split("-")[0] + "/" + Path(row["image_name"]).name
                    pair = image(row["t1_image"])[..., :3], image(row["t2_image"])[..., :3]
                    found.extend(damage.extract(name, *pair, footprint, image(row["t2_mask"])))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache,
            before=np.stack([b.before for b in found]),
            after=np.stack([b.after for b in found]),
            label=np.array([b.label for b in found]),
            tile=np.array([b.tile for b in found]),
        )
    with np.load(cache) as data:
        return {k: data[k] for k in data.files}


def _tile_event(tile: str) -> str:
    return tile.split("/")[1].split("_", maxsplit=1)[0]


def _damage_features(model: damage.DamageNet, data: dict[str, np.ndarray], root: Path) -> np.ndarray:
    cache = root / "cache" / "xbd-features.npy"
    if not cache.exists():
        rows = []
        with torch.inference_mode():
            for i in range(0, len(data["label"]), 64):
                pair = (damage.to_input(data[k][i : i + 64]) for k in ("before", "after"))
                rows.append(model.features(*pair).numpy())
        np.save(cache, np.concatenate(rows).astype(np.float32))
    return np.load(cache)


def _damage_head(features: np.ndarray, label: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Weights and offsets of a regularised linear classifier on standardised features."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression

    mean, spread = features.mean(0), features.std(0) + 1e-3
    pca = PCA(96, random_state=seed).fit((features - mean) / spread)
    rarity = 1 / np.sqrt(np.bincount(label, minlength=len(damage.CLASSES))[label])
    model = LogisticRegression(C=0.003, max_iter=300).fit(
        pca.transform((features - mean) / spread), label, sample_weight=rarity / rarity.mean()
    )
    weight = model.coef_ @ pca.components_
    return weight / spread, model.intercept_ - weight @ (mean / spread + pca.mean_)


def _tile_scores(probabilities: np.ndarray, label: np.ndarray, tile: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Count error per tile and class in units of sqrt(buildings), with the event of each tile."""
    scores, events = [], []
    for name in np.unique(tile):
        mine = tile == name
        true = np.bincount(label[mine], minlength=len(damage.CLASSES))
        scores.append(np.abs(true - probabilities[mine].sum(axis=0)) / np.sqrt(mine.sum()))
        events.append(_tile_event(name))
    return np.array(scores), events


def train_damage(epochs: int = 0, seed: int = SEED, level: float = 0.9) -> dict:
    """Fit the linear head, and calibrate it on events it had not seen.

    Every training event is held out once. Its predictions come from a head fitted on the other
    events, so the calibration sees the same kind of error as a real new event. ``epochs`` is
    unused: the head has a closed training problem.
    """
    del epochs
    root = get_settings().data_dir
    data = load_buildings(root)
    label, tile = data["label"], data["tile"]
    event = np.array([_tile_event(t) for t in tile])
    model = damage.DamageNet(pretrained=True).eval()
    features = _damage_features(model, data, root)
    known = np.flatnonzero(event != damage.TEST_EVENT)
    test = np.flatnonzero(event == damage.TEST_EVENT)

    logits = np.zeros((len(label), len(damage.CLASSES)))
    for name in np.unique(event[known]):
        rest, held = known[event[known] != name], np.flatnonzero(event == name)
        weight, offset = _damage_head(features[rest], label[rest], seed)
        logits[held] = features[held] @ weight.T + offset
        log.info("damage: held out %s, %d buildings", name, len(held))
    weight, offset = _damage_head(features[known], label[known], seed)
    logits[test] = features[test] @ weight.T + offset

    temperature = conformal.fit_temperature(logits[known], label[known])
    probability = conformal.softmax(logits, temperature)
    scores, groups = _tile_scores(probability[known], label[known], tile[known])
    calibration = damage.DamageCalibration(
        level=level,
        temperature=temperature,
        count_scale=[conformal.worst_group_quantile(column, groups, level) for column in scores.T],
    )
    with torch.no_grad():
        model.head.weight.copy_(torch.from_numpy(weight))
        model.head.bias.copy_(torch.from_numpy(offset))
    folder = get_settings().artifact_dir / "models"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "damage.pt")
    _write("damage-calibration.json", asdict(calibration))
    classifier = damage.DamageClassifier(model, calibration)

    def summary(picks: np.ndarray) -> dict:
        p, y = probability[picks], label[picks]
        guess = p.argmax(axis=1)
        truth, low, high, size = [], [], [], []
        for t in np.unique(tile[picks]):
            mine = tile[picks] == t
            for cls in range(len(damage.CLASSES)):
                _, a, b = classifier.count_interval(p[mine], cls)
                truth.append((y[mine] == cls).sum())
                low.append(a)
                high.append(b)
                size.append(mine.sum())
        each = f1_score(y, guess, average=None, labels=range(4), zero_division=0)
        severe = y >= 2
        return {
            "buildings": len(picks),
            "tiles": len(np.unique(tile[picks])),
            "macro_f1": float(each.mean()),
            "f1": dict(zip(damage.CLASSES, map(float, each), strict=True)),
            "majority_macro_f1": float(
                f1_score(y, np.zeros_like(y), average="macro", labels=range(4), zero_division=0)
            ),
            "accuracy": float((guess == y).mean()),
            "severe_damage_ap": float(average_precision_score(severe, p[:, 2:].sum(axis=1))),
            "severe_damage_share": float(severe.mean()),
            "ece": conformal.expected_calibration_error(p, y),
            "count_interval": asdict(conformal.coverage(truth, low, high)),
            "count_interval_width_share": float(np.mean((np.array(high) - low) / size)),
            "confusion": confusion_matrix(y, guess, labels=range(4)).tolist(),
        }

    metrics = {
        "dataset": "xBD / xView2, shards hold-00000, hold-00003, test-00000",
        "classes": list(damage.CLASSES),
        "nominal_level": level,
        "held_out_events": {name: summary(np.flatnonzero(event == name)) for name in np.unique(event[known]).tolist()},
        "test_event": {"event": damage.TEST_EVENT, **summary(test)},
    }
    _write("damage-metrics.json", metrics)
    return metrics


# --- Social ----------------------------------------------------------------------------


def train_social(epochs: int, seed: int = SEED, limit: int = 18000) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from disasterops.data.sanitize import clean_text

    root = get_settings().data_dir / "humaid"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    index = {c: i for i, c in enumerate(social.CLASSES)}

    def load(events) -> tuple[list[str], np.ndarray]:
        rows = [r for e in events for r in social.read_event(root / e)]
        return [clean_text(r["tweet_text"]) for r in rows], np.array([index[r["class_label"]] for r in rows])

    held_out = {*social.TEST_EVENTS, social.CALIBRATION_EVENT}
    train_events = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in held_out)
    texts, y = load(train_events)
    # Keep every example of the rare classes and thin out the common ones.
    counts = np.bincount(y, minlength=len(index))
    cap = limit // len(index)
    keep = np.concatenate(
        [rng.permutation(np.flatnonzero(y == c))[: max(cap, int(counts[c] * 0.18))] for c in range(len(index))]
    )
    rng.shuffle(keep)
    train_texts, train_y = [texts[i] for i in keep], y[keep]
    log.info("social: %d of %d training posts from %d events", len(keep), len(y), len(train_events))

    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), LogisticRegression(C=4, max_iter=400)
    ).fit(train_texts, train_y)

    tokenizer = AutoTokenizer.from_pretrained(social.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        social.BASE_MODEL,
        num_labels=len(index),
        id2label=dict(enumerate(social.CLASSES)),
        label2id=index,
    )
    optimizer = _optimizer(model.base_model.parameters(), model.classifier.parameters(), 8e-5, 1e-3)
    batch, step, started = 32, 0, time.time()
    total = epochs * (len(train_texts) // batch)
    for epoch in range(epochs):
        model.train()
        order, losses = rng.permutation(len(train_texts)), []
        # Group similar lengths inside large buckets to cut padding.
        buckets = [
            sorted(order[i : i + batch * 25], key=lambda j: len(train_texts[j]))
            for i in range(0, len(order), batch * 25)
        ]
        batches = [b[i : i + batch] for b in buckets for i in range(0, len(b), batch)]
        rng.shuffle(batches)
        for picks in batches:
            _set_lr(optimizer, flood.cosine(step, total, 100))
            encoded = tokenizer(
                [train_texts[i] for i in picks],
                padding=True,
                truncation=True,
                max_length=social.MAX_TOKENS,
                return_tensors="pt",
            )
            loss = torch.nn.functional.cross_entropy(
                model(**encoded).logits, torch.from_numpy(train_y[picks]), label_smoothing=0.05
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
            step += 1
        log.info("epoch %d loss %.3f (%.0fs)", epoch + 1, np.mean(losses), time.time() - started)
    folder = get_settings().artifact_dir / "models"
    model.save_pretrained(folder / "social")
    tokenizer.save_pretrained(folder / "social")

    level = 0.9
    classifier = social.SocialClassifier(model, tokenizer, social.SocialCalibration(level, 1.0, 1.0))
    held_texts, held_y = load([social.CALIBRATION_EVENT])
    held_logits = classifier.logits(held_texts)
    temperature = conformal.fit_temperature(held_logits, held_y)
    cutoff = conformal.label_set_threshold(conformal.softmax(held_logits, temperature), held_y, level)
    classifier.calibration = social.SocialCalibration(level, temperature, cutoff)
    _write("social-calibration.json", asdict(classifier.calibration))

    def summary(event: str) -> dict:
        event_texts, truth = load([event])
        p = classifier.probabilities(event_texts)
        guess, sets = p.argmax(axis=1), classifier.sets(p)
        present = sorted(set(truth.tolist()))
        base = baseline.predict(event_texts)
        return {
            "event": event,
            "posts": len(truth),
            "macro_f1": float(f1_score(truth, guess, average="macro", labels=present, zero_division=0)),
            "accuracy": float((guess == truth).mean()),
            "baseline_macro_f1": float(f1_score(truth, base, average="macro", labels=present, zero_division=0)),
            "baseline_accuracy": float((base == truth).mean()),
            "ece": conformal.expected_calibration_error(p, truth),
            "set_coverage": float(sets[np.arange(len(truth)), truth].mean()),
            "mean_set_size": float(sets.sum(axis=1).mean()),
            "f1": {social.CLASSES[c]: float(f1_score(truth == c, guess == c, zero_division=0)) for c in present},
        }

    metrics = {
        "dataset": "HumAID (events configuration)",
        "base_model": social.BASE_MODEL,
        "nominal_level": level,
        "training_posts": len(keep),
        "training_events": train_events,
        "calibration_event": summary(social.CALIBRATION_EVENT),
        "test_events": [summary(e) for e in social.TEST_EVENTS],
    }
    _write("social-metrics.json", metrics)
    return metrics


TRAINERS = {"flood": (train_flood, 20), "damage": (train_damage, 0), "social": (train_social, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=TRAINERS)
    parser.add_argument("--epochs", type=int, help="0 recalibrates and evaluates the saved weights (flood)")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", "'C' was deprecated", FutureWarning)
    torch.set_num_threads(args.threads)
    train, epochs = TRAINERS[args.model]
    print(json.dumps(train(epochs if args.epochs is None else args.epochs), indent=2))


if __name__ == "__main__":
    main()
