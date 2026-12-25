"""Build self-contained scenario packs from the raw datasets.

A pack holds everything one incident needs, so the application runs without the raw
downloads. Ground truth (hand labels, human tweet labels) is written to a separate
folder that only the benchmark reads; nothing in the live pipeline can see it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage

from disasterops.config import get_settings
from disasterops.data.download import with_retries
from disasterops.data.sanitize import clean_text
from disasterops.ml import damage, flood, social

log = logging.getLogger(__name__)

OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")
SRI_LANKA = "sri-lanka-2017"
HARVEY = "hurricane-harvey-2017"
SOUTH_LIMIT = 7.0
# Sen1Floods11 publishes acquisition dates only, so times are midnight UTC.
S1_ACQUIRED = datetime(2017, 5, 30, tzinfo=UTC)
S2_ACQUIRED = datetime(2017, 5, 28, tzinfo=UTC)
GAUGES = (
    {"id": "GLF-KALU", "river": "Kalu Ganga", "place": "Ratnapura", "lat": 6.68, "lon": 80.40},
    {"id": "GLF-GIN", "river": "Gin Ganga", "place": "Baddegama", "lat": 6.18, "lon": 80.20},
    {"id": "GLF-NILWALA", "river": "Nilwala Ganga", "place": "Akuressa", "lat": 6.10, "lon": 80.48},
    {"id": "GLF-WALAWE", "river": "Walawe Ganga", "place": "Embilipitiya", "lat": 6.32, "lon": 80.87},
)
HOUSTON_GAUGES = (
    {"id": "GLF-BUFFALO", "river": "Buffalo Bayou", "place": "Houston", "lat": 29.76, "lon": -95.41},
    {"id": "GLF-SANJAC", "river": "San Jacinto River", "place": "Sheldon", "lat": 29.88, "lon": -95.10},
)


def _get(url: str, data: bytes | None = None, timeout: int = 180) -> bytes:
    request = urllib.request.Request(url, data=data, headers={"User-Agent": "disasterops/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _cached(path: Path, fetch) -> dict:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        content = fetch()
        json.loads(content)
        path.write_bytes(content)
    return json.loads(path.read_text("utf-8"))


def overpass(name: str, query: str, root: Path) -> list[dict]:
    """Run an Overpass query once and keep the raw answer."""

    def fetch() -> bytes:
        failure: Exception | None = None
        for attempt in range(12):
            try:
                body = urllib.parse.urlencode({"data": query}).encode()
                # The main server answers most often; the mirror is tried every third time.
                content = _get(OVERPASS[attempt % 3 == 2], body, timeout=100)
                # A query that runs out of time still answers 200, with part of the data and a remark.
                if remark := json.loads(content).get("remark"):
                    raise OSError(remark)
                return content
            except (OSError, ValueError) as exc:
                failure = exc
                log.warning("Overpass %s, attempt %d: %s", name, attempt + 1, exc)
                time.sleep(min(45, 8 * (attempt + 1)))
        raise RuntimeError(f"Overpass query {name} failed") from failure

    return _cached(root / "osm" / f"{name}.json", fetch)["elements"]


def open_meteo(gauges, start: str, end: str, root: Path) -> list[dict]:
    """Daily rainfall (ERA5) and river discharge (GloFAS), with about 20 years of discharge for return periods."""

    def series(gauge: dict, kind: str, url: str) -> dict:
        return _cached(root / "hydro" / f"{gauge['id']}-{kind}.json", lambda: with_retries(lambda: _get(url)))

    def one(gauge: dict) -> dict:
        at = f"latitude={gauge['lat']}&longitude={gauge['lon']}"
        flow = series(
            gauge,
            "flow",
            f"https://flood-api.open-meteo.com/v1/flood?{at}&daily=river_discharge&start_date=1984-01-01&end_date=2017-12-31",
        )["daily"]
        rain = series(
            gauge,
            "rain",
            f"https://archive-api.open-meteo.com/v1/archive?{at}&daily=precipitation_sum&start_date=2017-05-01&end_date=2017-09-30",
        )["daily"]
        annual: dict[str, float] = {}
        for day, value in zip(flow["time"], flow["river_discharge"], strict=True):
            # The event year is left out so the flood cannot raise its own threshold.
            if value is not None and day < "2017":
                annual[day[:4]] = max(annual.get(day[:4], 0.0), value)

        def window(days: list[str], values: list[float]) -> list[tuple[str, float]]:
            return [(d, v) for d, v in zip(days, values, strict=True) if start <= d <= end]

        return {
            **gauge,
            "annual_maxima": annual,
            "discharge": window(flow["time"], flow["river_discharge"]),
            "rainfall": window(rain["time"], rain["precipitation_sum"]),
        }

    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(one, gauges))


def _posts(event: str, root: Path) -> tuple[list[dict], dict[str, str]]:
    """Cleaned posts with time and a one-way ID; human labels go to the truth file."""
    posts, truth = [], {}
    for row in social.read_event(root / "humaid" / event):
        key = "P" + hashlib.sha256(str(row["tweet_id"]).encode()).hexdigest()[:10]
        posts.append(
            {"id": key, "at": social.posted_at(row["tweet_id"]).isoformat(), "text": clean_text(row["tweet_text"])}
        )
        truth[key] = row["class_label"]
    posts.sort(key=lambda p: p["at"])
    return posts, truth


def _optical_water(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Water and cloud masks from Sentinel-2 using the modified NDWI and a brightness test."""
    with rasterio.open(path) as source:
        s2 = source.read().astype(np.float32) / 10000
    blue, green, red, nir, cirrus, swir = s2[1], s2[2], s2[3], s2[7], s2[10], s2[11]
    cloud = ((blue > 0.18) & (red > 0.15)) | (cirrus > 0.012)
    cloud = ndimage.binary_dilation(cloud, iterations=6)
    shadow = (nir < 0.09) & (swir < 0.06) & (green < 0.05)
    mndwi = (green - swir) / np.maximum(green + swir, 1e-4)
    return (mndwi > 0.1) & ~cloud & ~shadow, cloud | shadow | (s2.max(axis=0) <= 0)


def _name_sectors(sectors: list[dict], places: list[dict]) -> None:
    """Name each sector after the most important settlement inside or nearest to it."""
    rank = {"city": 0, "town": 1, "suburb": 2, "village": 3, "hamlet": 4}
    used: Counter[str] = Counter()
    for sector in sectors:
        west, south, east, north = sector["bounds"]
        cx, cy = (west + east) / 2, (south + north) / 2

        def key(p: dict, box=(west, south, east, north), c=(cx, cy)):
            inside = box[0] <= p["lon"] <= box[2] and box[1] <= p["lat"] <= box[3]
            return (not inside, rank[p["place"]] if inside else 0, (p["lon"] - c[0]) ** 2 + (p["lat"] - c[1]) ** 2)

        name = min(places, key=key)["name"]
        used[name] += 1
        # Letters, not digits, so a place name never looks like a figure in a report.
        sector["name"] = name if used[name] == 1 else f"{name} {chr(64 + used[name])}"


def _basemap(places: list[dict], bounds: tuple[float, float, float, float], root: Path) -> dict:
    """Land outline, rivers and town names, so the map needs no outside tile server."""
    from shapely.geometry import LineString, Point, box
    from shapely.ops import polygonize, unary_union

    west, south, east, north = bounds
    frame = box(west - 0.25, south - 0.2, east + 0.25, north + 0.2)
    area = ",".join(f"{v:.3f}" for v in (frame.bounds[1], frame.bounds[0], frame.bounds[3], frame.bounds[2]))

    def lines(name: str, selector: str) -> list[LineString]:
        ways = overpass(name, f"[out:json][timeout:120];way{selector}({area});out geom;", root)
        return [LineString([(p["lon"], p["lat"]) for p in w["geometry"]]) for w in ways if len(w["geometry"]) > 1]

    pieces = polygonize(unary_union([*lines("coast", '["natural"="coastline"]'), frame.exterior]))
    points = [Point(p["lon"], p["lat"]) for p in places]
    # The coastline cuts the frame into pieces; the pieces with several settlements are land.
    land = [p for p in pieces if sum(p.contains(at) for at in points) >= 3]

    def rounded(coordinates) -> list[list[float]]:
        return [[round(x, 4), round(y, 4)] for x, y in coordinates]

    return {
        "bounds": [round(v, 4) for v in frame.bounds],
        "land": [rounded(p.simplify(0.0008).exterior.coords) for p in land],
        "rivers": [
            rounded(line.simplify(0.0008).coords)
            for line in lines("rivers", '["waterway"="river"]')
            if frame.intersects(line)
        ],
        "towns": [
            {"name": p["name"], "lon": p["lon"], "lat": p["lat"], "city": p["place"] == "city"}
            for p in places
            if p["place"] in ("city", "town")
        ],
    }


def _name(tags: dict) -> str | None:
    return tags.get("name:en") or tags.get("int_name") or tags.get("name")


def build_sri_lanka(root: Path, out: Path, truth_dir: Path) -> None:
    folder = out / SRI_LANKA
    folder.mkdir(parents=True, exist_ok=True)
    chips = sorted(p.name.removesuffix("_S1Hand.tif") for p in (root / "sen1floods11/S1Hand").glob("Sri-Lanka*.tif"))
    sectors = []
    for chip in chips:
        with rasterio.open(root / f"sen1floods11/S1Hand/{chip}_S1Hand.tif") as source:
            if source.bounds.bottom < SOUTH_LIMIT:
                sectors.append({"chip": chip, "bounds": [round(v, 6) for v in source.bounds]})
    sectors.sort(key=lambda s: (s["bounds"][0], s["bounds"][1]))
    for i, sector in enumerate(sectors, start=1):
        sector["id"] = f"S{i:02d}"
    west, south = (min(s["bounds"][i] for s in sectors) for i in (0, 1))
    east, north = (max(s["bounds"][i] for s in sectors) for i in (2, 3))
    region = f"{south - 0.03:.3f},{west - 0.03:.3f},{north + 0.03:.3f},{east + 0.03:.3f}"

    def boxes(kind: str, margin: float, some: list[dict] = sectors) -> str:
        return "".join(
            f"{kind}({south - margin:.4f},{west - margin:.4f},{north + margin:.4f},{east + margin:.4f});"
            for west, south, east, north in (s["bounds"] for s in some)
        )

    places = [
        {"name": _name(e["tags"]), "place": e["tags"]["place"], "lat": e["lat"], "lon": e["lon"]}
        for e in overpass(
            "places",
            f'[out:json][timeout:120];node["place"~"^(city|town|suburb|village|hamlet)$"]({region});out;',
            root,
        )
        if _name(e["tags"])
    ]
    _name_sectors(sectors, places)
    main_roads = overpass(
        "main-roads",
        '[out:json][timeout:170];way["highway"~"^(motorway|trunk|primary|secondary|tertiary)(_link)?$"]'
        f"({region});out geom qt;",
        root,
    )
    local_roads = overpass(
        "local-roads",
        "[out:json][timeout:170];("
        + boxes('way["highway"~"^(unclassified|residential|living_street)$"]', 0.012)
        + ");out geom qt;",
        root,
    )
    facilities = overpass(
        "facilities",
        '[out:json][timeout:120];nwr["amenity"~"^(school|hospital|clinic|community_centre|place_of_worship|college)$"]'
        f'["name"]({region});out center;',
        root,
    )

    # One sector at a time, two at once: a query over every sector exceeds the public server's limits.
    def sector_buildings(sector: dict) -> list[dict]:
        query = f"[out:json][timeout:90];{boxes('way["building"]', 0, [sector])}out ids center qt;"
        return overpass(f"buildings-{sector['id']}", query, root)

    with ThreadPoolExecutor(2) as pool:
        # Submitted together, so a sector that fails does not stop the others from being cached.
        batches = [pool.submit(sector_buildings, sector) for sector in sectors]
    # Keyed by OSM ID, since a building on a shared edge is returned for both sectors.
    buildings = {e["id"]: e for batch in batches for e in batch.result()}

    count = len(sectors)
    sar = np.empty((count, 2, flood.CHIP, flood.CHIP), np.int16)
    optical, cloudy, permanent, labels = (
        np.zeros((count, flood.CHIP, flood.CHIP), t) for t in (bool, bool, bool, np.int8)
    )
    population = np.zeros((count, 56, 56), np.float32)
    with rasterio.open(root / "worldpop/lka_ppp_2017.tif") as pop:
        for i, sector in enumerate(sectors):
            chip = str(sector["chip"])
            bands = flood.read_sar(root / f"sen1floods11/S1Hand/{chip}_S1Hand.tif")
            # A tenth of a decibel is finer than speckle and compresses far better.
            sar[i] = np.round(np.nan_to_num(np.clip(bands, -50, 50), nan=-99.0) * 10)
            optical[i], cloudy[i] = _optical_water(root / f"sen1floods11/S2Hand/{chip}_S2Hand.tif")
            with rasterio.open(root / f"sen1floods11/JRCWaterHand/{chip}_JRCWaterHand.tif") as source:
                permanent[i] = source.read(1) == 1
            with rasterio.open(root / f"sen1floods11/LabelHand/{chip}_LabelHand.tif") as source:
                labels[i] = source.read(1)
            window = from_bounds(*sector["bounds"], pop.transform)
            grid = pop.read(
                1,
                window=window,
                out_shape=(56, 56),
                boundless=True,
                fill_value=0,
                resampling=rasterio.enums.Resampling.nearest,
            )
            native = pop.read(1, window=window, boundless=True, fill_value=0)
            grid, native = np.where(grid < 0, 0, grid), np.where(native < 0, 0, native)
            population[i] = grid * (native.sum() / grid.sum() if grid.sum() else 0)
    np.savez_compressed(
        folder / "rasters.npz", sar=sar, optical=optical, cloudy=cloudy, permanent=permanent, population=population
    )

    posts, post_truth = _posts("srilanka_floods_2017", root)
    truth_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        truth_dir / f"{SRI_LANKA}-flood.npz", labels=labels, sectors=np.array([s["id"] for s in sectors])
    )
    _dump(truth_dir / f"{SRI_LANKA}-posts.json", post_truth)

    _dump(folder / "roads.json", _roads(main_roads + local_roads))
    _dump(folder / "facilities.json", _facilities(facilities))
    _dump(
        folder / "buildings.json",
        [[round(e["center"]["lon"], 5), round(e["center"]["lat"], 5)] for e in buildings.values() if "center" in e],
    )
    _dump(folder / "places.json", places)
    _dump(folder / "basemap.json", _basemap(places, (west, south, east, north), root))
    _dump(folder / "gauges.json", open_meteo(GAUGES, "2017-05-10", "2017-06-10", root))
    _dump(folder / "posts.json", posts)
    _dump(
        folder / "incident.json",
        {
            "id": SRI_LANKA,
            "title": "Southern Sri Lanka floods",
            "country": "Sri Lanka",
            "hazard": "Riverine flooding and landslides after the south-west monsoon onset",
            "as_of": "2017-06-03T06:00:00+00:00",
            "bounds": [west, south, east, north],
            "sectors": [{k: s[k] for k in ("id", "name", "bounds")} for s in sectors],
            "imagery": {
                "sar": {
                    "source": "Sentinel-1 GRD, IW, VV+VH, 10 m",
                    "acquired": S1_ACQUIRED.isoformat(),
                    "resolution_m": 10,
                },
                "optical": {
                    "source": "Sentinel-2 L1C, 10 to 60 m",
                    "acquired": S2_ACQUIRED.isoformat(),
                    "resolution_m": 10,
                },
                "vhr": None,
            },
            "population": {"source": "WorldPop 2017, unconstrained, 100 m", "date": "2017-07-01"},
            "attribution": [
                "Sen1Floods11 (Cloud to Street), Copernicus Sentinel data 2017",
                "HumAID (QCRI), CC BY-NC-SA 4.0",
                "WorldPop, CC BY 4.0",
                "OpenStreetMap contributors, ODbL",
                "GloFAS and ERA5 via Open-Meteo, CC BY 4.0",
            ],
        },
    )


SPEED = {
    "motorway": 80,
    "trunk": 55,
    "primary": 45,
    "secondary": 40,
    "tertiary": 32,
    "unclassified": 24,
    "residential": 20,
    "living_street": 12,
}


def _roads(ways: list[dict]) -> dict:
    """Split ways at shared points and return graph nodes and edges."""
    seen, lines = set(), []
    for way in ways:
        if way["id"] in seen or "geometry" not in way:
            continue
        seen.add(way["id"])
        points = [(round(p["lon"], 5), round(p["lat"], 5)) for p in way["geometry"] if p]
        if len(points) > 1:
            lines.append((way["tags"]["highway"].removesuffix("_link"), points, bool(way["tags"].get("bridge"))))
    uses = Counter(p for _, points, _ in lines for p in set(points))
    index: dict[tuple[float, float], int] = {}
    edges = []
    for kind, points, bridge in lines:
        start = 0
        for i in range(1, len(points)):
            if i == len(points) - 1 or uses[points[i]] > 1:
                a, b = (index.setdefault(points[j], len(index)) for j in (start, i))
                if a != b:
                    edges.append({"a": a, "b": b, "k": kind, "br": int(bridge), "p": points[start : i + 1]})
                start = i
    return {"nodes": [list(p) for p in index], "edges": edges}


def _facilities(elements: list[dict]) -> list[dict]:
    out = []
    for e in elements:
        centre = e.get("center", e)
        tags = e["tags"]
        if "lat" not in centre or not _name(tags):
            continue
        out.append(
            {
                "id": f"{e['type'][0]}{e['id']}",
                "name": _name(tags),
                "kind": tags["amenity"],
                "lat": round(centre["lat"], 5),
                "lon": round(centre["lon"], 5),
            }
        )
    return sorted(out, key=lambda f: f["id"])


def build_harvey(root: Path, out: Path, truth_dir: Path, tiles: int = 8) -> None:
    """A drill on held-out xBD tiles: very-high-resolution imagery, but no coordinates."""
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    folder = out / HARVEY
    (folder / "tiles").mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)

    def image(cell: dict) -> np.ndarray:
        return np.asarray(Image.open(io.BytesIO(cell["bytes"])))

    names = []
    for shard in sorted((root / "xbd/shards").glob("*.parquet")):
        table = pq.ParquetFile(shard).read(columns=["image_name"]).column("image_name").to_pylist()
        names += [(shard, n) for n in table if damage.TEST_EVENT in n]
    # Fixed seed and no look at the labels, so the tiles are not picked to flatter the model.
    order = np.random.default_rng(7).permutation(len(names))
    records: list[dict] = []
    truth: dict[str, list[int]] = {}
    for shard, name in (names[i] for i in order):
        if len(records) == tiles:
            break
        row = next(
            r
            for part in pq.ParquetFile(shard).iter_batches(batch_size=4)
            if name in part.column("image_name").to_pylist()
            for r in part.to_pylist()
            if r["image_name"] == name
        )
        before, after = image(row["t1_image"])[..., :3], image(row["t2_image"])[..., :3]
        footprint, damaged = image(row["t1_mask"]), image(row["t2_mask"])
        found = damage.extract(name, before, after, footprint, damaged)
        if len(found) < 10:
            continue
        key = f"T{len(records) + 1:02d}"
        for label, picture in (("pre", before), ("post", after)):
            Image.fromarray(picture).save(folder / "tiles" / f"{key}-{label}.jpg", quality=88)
        records.append(
            {"id": key, "source": Path(name).name, "size": 1024, "buildings": [[b.row, b.col, b.pixels] for b in found]}
        )
        truth[key] = [b.label for b in found]
    _dump(truth_dir / f"{HARVEY}-damage.json", truth)
    posts, post_truth = _posts("hurricane_harvey_2017", root)
    # A fixed sample keeps the drill quick to run; the full event is scored in the model metrics.
    keep = np.sort(np.random.default_rng(11).choice(len(posts), 800, replace=False))
    posts = [posts[i] for i in keep]
    _dump(folder / "posts.json", posts)
    _dump(truth_dir / f"{HARVEY}-posts.json", {p["id"]: post_truth[p["id"]] for p in posts})
    _dump(folder / "tiles.json", records)
    _dump(folder / "gauges.json", open_meteo(HOUSTON_GAUGES, "2017-08-15", "2017-09-10", root))
    _dump(
        folder / "incident.json",
        {
            "id": HARVEY,
            "title": "Hurricane Harvey damage drill",
            "country": "United States",
            "hazard": "Urban and riverine flooding after Hurricane Harvey",
            "as_of": "2017-09-01T00:00:00+00:00",
            "bounds": None,
            "sectors": [{"id": r["id"], "name": f"Tile {r['id'][1:]}", "bounds": None} for r in records],
            "imagery": {
                "sar": None,
                "optical": None,
                "vhr": {
                    "source": "Maxar Open Data via xBD, very high resolution",
                    "acquired": "2017-08-31T17:38:50+00:00",
                    "resolution_m": 0.8,
                },
            },
            "population": None,
            "attribution": [
                "xBD (Gupta et al. 2019), Maxar Open Data, CC BY-NC-SA 4.0",
                "HumAID (QCRI), CC BY-NC-SA 4.0",
                "GloFAS and ERA5 via Open-Meteo, CC BY 4.0",
            ],
        },
    )


def _dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


BUILDERS = {SRI_LANKA: build_sri_lanka, HARVEY: build_harvey}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="*", default=list(BUILDERS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    for name in args.scenario:
        BUILDERS[name](settings.data_dir, settings.artifact_dir / "scenarios", settings.benchmark_dir / "truth")
        log.info("%s built on %s", name, date.today())


if __name__ == "__main__":
    main()
