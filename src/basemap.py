#!/usr/bin/env python3
"""Street basemaps for the Scan-mode cell map, for any location.

fetch_basemap() returns a stitched image of key-free Esri tiles (via
contextily) for a Web Mercator bounding box. Tiles are cached on disk, so
each is downloaded once and maps of an area already seen work offline.

Run directly to warm the cache before a demo (needs network), either for the
area around a point, e.g. the sensor (default radius 2 km):
    python3 basemap.py LAT,LNG [RADIUS_KM]
or for the cells in a JSONL of records with lat/lng:
    python3 basemap.py cells.jsonl
"""

import json
import math
import os
import sys
from typing import List, Tuple

import numpy as np

R_EARTH = 6378137.0

# Esri tile provider names in xyzservices / contextily.
PROVIDERS = {
    "topo": "Esri.WorldTopoMap",     # street names + campus/building labels
    "gray": "Esri.WorldGrayCanvas",  # very pale, few labels
}

MAX_ZOOM = 17          # street level; Esri topo tiles exist to ~19
MAX_IMAGE_PX = 3000    # cap on the stitched image's larger side
N_CONNECTIONS = 4      # parallel tile downloads

# The repo's cache/ directory (gitignored; this file is in src/), so map
# tiles and cell locations move with the checkout; VIZ_CACHE_DIR overrides.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.environ.get("VIZ_CACHE_DIR", os.path.join(REPO_DIR, "cache"))

Extent = Tuple[float, float, float, float]   # (x0, x1, y0, y1), Web Mercator metres


def to_merc(lng: float, lat: float) -> Tuple[float, float]:
    """WGS84 lon/lat -> Web Mercator (EPSG:3857) metres."""
    x = R_EARTH * math.radians(lng)
    y = R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    return x, y


def merc_scale(lat: float) -> float:
    """Metres on the ground -> Web Mercator units at this latitude."""
    return 1.0 / math.cos(math.radians(lat))


def mute_tiles(img: np.ndarray, amount: float) -> np.ndarray:
    """Blend the RGB tile image toward grayscale and toward white by `amount` (0..1)."""
    if amount <= 0:
        return img
    rgb = img[..., :3].astype(float)
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    rgb = (1 - amount) * rgb + amount * gray[..., None]        # desaturate
    rgb = rgb + 0.6 * amount * (255 - rgb)                     # lighten
    out = img.copy()
    out[..., :3] = rgb.clip(0, 255).astype(img.dtype)
    return out


def obscure_tiles(img: np.ndarray, extent: Extent, block: int = 5, noise: float = 8.0,
                  seed: int = 0) -> Tuple[np.ndarray, Extent]:
    """Anonymize a basemap: average it over block x block pixel squares and
    add Gaussian noise. Drawn smoothly upscaled (e.g. imshow's "bicubic"),
    that reads as a blur: with the default block, streets and water are still
    made out, street names and labels aren't. Returns the small image and its extent
    (the image is cropped to whole blocks, from the right and the bottom)."""
    h, w = img.shape[:2]
    h2, w2 = h // block * block, w // block * block
    small = img[:h2, :w2].astype(float).reshape(h2 // block, block, w2 // block, block, -1)
    small = small.mean(axis=(1, 3))
    # Same noise on R, G and B: gray grain rather than colored speckle.
    small[..., :3] += np.random.default_rng(seed).normal(0.0, noise, small.shape[:2])[..., None]
    x0, x1, y0, y1 = extent
    cropped = (x0, x0 + (x1 - x0) * w2 / w, y1 - (y1 - y0) * h2 / h, y1)
    return small.clip(0, 255).astype(np.uint8), cropped


def zoom_for(extent: Extent) -> int:
    """Highest tile zoom (<= MAX_ZOOM) whose image of extent fits MAX_IMAGE_PX."""
    x0, x1, y0, y1 = extent
    span = max(x1 - x0, y1 - y0)                    # Web Mercator metres
    # A zoom-z tile is 256 px wide and covers 2*pi*R / 2**z Mercator metres.
    z = math.floor(math.log2(MAX_IMAGE_PX * 2 * math.pi * R_EARTH / (256 * span)))
    return max(1, min(MAX_ZOOM, z))


def fetch_basemap(extent: Extent, style: str = "topo",
                  n_connections: int = N_CONNECTIONS) -> Tuple[np.ndarray, Extent, str]:
    """Return (image, image extent, attribution) covering extent. The image
    extent is the tile grid's, slightly larger than requested. Blocks while
    tiles download; raises on failure (no network, contextily missing)."""
    import contextily as cx
    import xyzservices.providers as xyz

    os.makedirs(CACHE_DIR, exist_ok=True)
    cx.set_cache_dir(os.path.join(CACHE_DIR, "tiles"))   # persists across runs
    provider = xyz.query_name(PROVIDERS[style])
    x0, x1, y0, y1 = extent
    img, img_extent = cx.bounds2img(x0, y0, x1, y1, zoom=zoom_for(extent),
                                    source=provider, n_connections=n_connections)
    return img, tuple(img_extent), provider.get("attribution", "")


def _feed_extent(path: str, pad: float = 0.25, min_span_m: float = 500.0) -> Extent:
    """Padded extent around every located cell in a located-cell JSONL."""
    pts: List[Tuple[float, float]] = []
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
                pts.append(to_merc(float(r["lng"]), float(r["lat"])))
            except (ValueError, KeyError, TypeError):
                continue
    if not pts:
        raise SystemExit(f"{path}: no rows with lat/lng")
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    lat_mid = math.degrees(2 * math.atan(math.exp((min(ys) + max(ys)) / 2 / R_EARTH)) - math.pi / 2)
    span = max(max(xs) - min(xs), max(ys) - min(ys), min_span_m * merc_scale(lat_mid)) * (1 + 2 * pad)
    cx_, cy_ = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return cx_ - span / 2, cx_ + span / 2, cy_ - span / 2, cy_ + span / 2


def _point_extent(text: str, radius_km: float) -> Extent:
    """Square extent of radius_km around "LAT,LNG"."""
    lat, lng = (float(v) for v in text.split(","))
    x, y = to_merc(lng, lat)
    r = radius_km * 1000 * merc_scale(lat)
    return x - r, x + r, y - r, y + r


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 3 or (len(sys.argv) == 3 and os.path.exists(sys.argv[1])):
        raise SystemExit(__doc__)
    if os.path.exists(sys.argv[1]):
        extent = _feed_extent(sys.argv[1])
    else:
        try:
            extent = _point_extent(sys.argv[1], float(sys.argv[2]) if len(sys.argv) == 3 else 2.0)
        except ValueError:
            raise SystemExit(__doc__)
    img, _, _ = fetch_basemap(extent)
    print(f"basemap cached for {sys.argv[1]}: {img.shape[1]}x{img.shape[0]} px",
          file=sys.stderr)
