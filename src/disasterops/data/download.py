"""Download the public datasets the project trains and runs on.

Every file is fetched over HTTPS, written to a ``.part`` file, checked against the
size the server announced and only then renamed, so an interrupted download never
leaves a truncated file that looks complete. A manifest with SHA-256 digests is
written next to the data for provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from disasterops.config import get_settings

log = logging.getLogger(__name__)

S1F11 = "https://storage.googleapis.com/sen1floods11"
S1F11_API = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
S1F11_PREFIX = "v1.1/data/flood_events/HandLabeled"
HF = "https://huggingface.co/datasets"
XBD_REPO = "kshitijrajsharma/xview2-xbd"
XBD_SHARDS = (
    "hold-00000-of-00006.parquet",
    "hold-00003-of-00006.parquet",
    "test-00000-of-00006.parquet",
)
HUMAID_REPO = "QCRI/HumAID-events"
WORLDPOP_LKA = "https://data.worldpop.org/GIS/Population/Global_2000_2020/2017/LKA/lka_ppp_2017.tif"
CHUNK = 1 << 20
RANGE_SIZE = 32 << 20


@dataclass(frozen=True)
class Item:
    """One remote file and where it belongs under the data directory."""

    dataset: str
    url: str
    path: str


def _open(url: str, headers: dict[str, str] | None = None, timeout: float = 60):
    request = urllib.request.Request(url, headers={"User-Agent": "disasterops/0.1", **(headers or {})})
    return urllib.request.urlopen(request, timeout=timeout)


def with_retries(fn, attempts: int = 4):
    for attempt in range(attempts):
        try:
            return fn()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                raise
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _probe(url: str) -> tuple[int, bool]:
    """Return the file size and whether the server really honours range requests.

    Some servers send ``Accept-Ranges: bytes`` and then answer a range with the whole
    file, so only a 206 status counts.
    """
    with _open(url, {"Range": "bytes=0-0"}) as response:
        if response.status == 206:
            return int(response.headers["Content-Range"].rsplit("/", 1)[1]), True
        return int(response.headers["Content-Length"]), False


def fetch(item: Item, root: Path) -> Path:
    """Download one file unless a complete copy is already present."""
    target = root / item.path
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    size, ranged = with_retries(lambda: _probe(item.url))
    step = RANGE_SIZE if ranged else max(size, 1)

    def grab(start: int) -> None:
        headers = {"Range": f"bytes={start}-{min(start + step, size) - 1}"} if ranged else None

        def attempt() -> None:
            with _open(item.url, headers) as response, part.open("r+b") as out:
                out.seek(start)
                while block := response.read(CHUNK):
                    out.write(block)

        with_retries(attempt)

    with part.open("wb") as handle:
        handle.truncate(size)
    starts = range(0, size, step)
    if len(starts) > 1:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(grab, starts))
    else:
        grab(0)
    if part.stat().st_size != size:
        raise OSError(f"{item.url}: expected {size} bytes, got {part.stat().st_size}")
    part.replace(target)
    return target


def _list_sen1floods11(kind: str) -> list[str]:
    url = f"{S1F11_API}?prefix={S1F11_PREFIX}/{kind}/&fields=items(name)&maxResults=1000"
    with _open(url) as response:
        return [entry["name"] for entry in json.load(response)["items"]]


def sen1floods11_items() -> list[Item]:
    """All hand-labelled SAR chips and labels, plus optical and permanent-water chips for Sri Lanka."""
    items = []
    for kind in ("S1Hand", "LabelHand", "S2Hand", "JRCWaterHand"):
        for name in with_retries(lambda kind=kind: _list_sen1floods11(kind)):
            filename = name.rsplit("/", 1)[1]
            if not filename.endswith(".tif"):
                continue
            if kind in ("S2Hand", "JRCWaterHand") and not filename.startswith("Sri-Lanka"):
                continue
            items.append(Item("sen1floods11", f"{S1F11}/{name}", f"sen1floods11/{kind}/{filename}"))
    return items


def humaid_items() -> list[Item]:
    with _open(f"https://huggingface.co/api/datasets/{HUMAID_REPO}/tree/main?recursive=true") as response:
        files = [e["path"] for e in json.load(response) if e["type"] == "file"]
    return [
        Item("humaid", f"{HF}/{HUMAID_REPO}/resolve/main/{path}", f"humaid/{path}")
        for path in files
        if path.endswith(".json") and "/" in path
    ]


def xbd_items() -> list[Item]:
    return [Item("xbd", f"{HF}/{XBD_REPO}/resolve/main/data/{shard}", f"xbd/shards/{shard}") for shard in XBD_SHARDS]


def worldpop_items() -> list[Item]:
    return [Item("worldpop", WORLDPOP_LKA, "worldpop/lka_ppp_2017.tif")]


SOURCES = {
    "sen1floods11": sen1floods11_items,
    "humaid": humaid_items,
    "xbd": xbd_items,
    "worldpop": worldpop_items,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(names: Iterable[str], root: Path | None = None, workers: int = 12) -> dict[str, int]:
    """Download the named datasets and return the number of files in each."""
    root = root or get_settings().data_dir
    root.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in names:
        items = with_retries(SOURCES[name])
        with ThreadPoolExecutor(workers) as pool:
            paths = list(pool.map(lambda item: fetch(item, root), items))
            digests = list(pool.map(_sha256, paths))
        manifest = [
            {**asdict(item), "bytes": path.stat().st_size, "sha256": digest}
            for item, path, digest in zip(items, paths, digests, strict=True)
        ]
        (root / f"manifest-{name}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        counts[name] = len(items)
        log.info("%s: %d files, %.1f MB", name, len(items), sum(m["bytes"] for m in manifest) / 1e6)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", default=list(SOURCES), help=f"any of {', '.join(SOURCES)}")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    download(args.datasets)


if __name__ == "__main__":
    main()
