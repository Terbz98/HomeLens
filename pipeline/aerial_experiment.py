"""Aerial photos of Seattle houses: do they lower the error? Not used by the app.

Usage:
    python -m pipeline.aerial_experiment fetch [N]   # one aerial tile per Seattle house that sold (N = first N only)
    python -m pipeline.aerial_experiment run         # score them, write the report

The tiles come from USDA NAIP aerial imagery served by the USGS National Map (public domain, 30 cm
per pixel). Each tile is a square of TILE_METERS on the ground centred on the parcel, so it shows the
roof, the yard, trees, a pool or a driveway. Unlike street photos, every house has one.

The tiles are turned into numbers with the same ResNet18 as the street photos, and the same PCA + ridge
model learns what the sale model missed (pipeline.photo_experiments). Scored on the same test sales as
the served models. Writes reports/aerial_experiment.json and docs/aerial_experiment.md.
"""
import io
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict

import httpx
import numpy as np
import pandas as pd

from core.paths import IMAGES_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT
from pipeline import photo_experiments as pe
from pipeline import train
from pipeline.embed_images import embed_files

EXPORT_URL = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
TILE_METERS = 60.0
TILE_PIXELS = 224
PIXEL_METERS = 0.3          # ground size of one pixel in the big images
BLOCK_PIXELS = 4000         # the most the service draws in one image
TILE_DIR = IMAGES_DIR / "naip"
EMBEDDINGS = PROCESSED_DIR / "aerial_embeddings_resnet18.npz"
EARTH_RADIUS_M = 6378137.0


def mercator_xy(lat: float, lon: float):
    """Web Mercator (EPSG:3857) coordinates in metres."""
    return (math.radians(lon) * EARTH_RADIUS_M,
            math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * EARTH_RADIUS_M)


def fetch(limit: int = 0) -> int:
    """Download big aerial images (BLOCK_PIXELS square) and cut one tile per house out of them.

    The service draws each image on request, which takes about half a minute, so one request covers a
    block of about 1.2 km and hundreds of houses. Blocks overlap by a tile, so a house near an edge is
    still whole in one block.
    """
    from PIL import Image
    houses = pd.read_csv(PROCESSED_DIR / "seattle_sales.csv", dtype={"property_id": str}).drop_duplicates("property_id")
    if limit:
        houses = houses.head(limit)
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    houses = houses[[not (TILE_DIR / ("%s.jpg" % p)).exists() for p in houses["property_id"]]]
    lat0 = math.radians(float(houses["lat"].mean())) if len(houses) else 0.0
    res = PIXEL_METERS / math.cos(lat0)              # Mercator metres per pixel (Mercator stretches by 1 / cos(latitude))
    half_tile = TILE_METERS / 2 / math.cos(lat0)
    step = (BLOCK_PIXELS * res) - 2 * half_tile      # block centres this far apart, so blocks overlap by a tile
    xy = np.array([mercator_xy(a, b) for a, b in zip(houses["lat"], houses["lon"])]).reshape(-1, 2)
    cells = {}
    for pid, (x, y) in zip(houses["property_id"], xy):
        cells.setdefault((int(x // step), int(y // step)), []).append((pid, x, y))
    print("%d houses to cut, in %d blocks" % (len(houses), len(cells)))
    client = httpx.Client(timeout=180.0)

    def one(item) -> int:
        (cx, cy), members = item
        x0 = cx * step - half_tile
        y1 = (cy + 1) * step + half_tile
        bbox = (x0, y1 - BLOCK_PIXELS * res, x0 + BLOCK_PIXELS * res, y1)
        params = {"bbox": ",".join("%.2f" % v for v in bbox), "bboxSR": "3857", "imageSR": "3857",
                  "size": "%d,%d" % (BLOCK_PIXELS, BLOCK_PIXELS), "format": "jpg", "f": "image"}
        for attempt in range(3):
            try:
                resp = client.get(EXPORT_URL, params=params)
                if resp.status_code == 200 and resp.content[:2] == b"\xff\xd8":
                    break
            except httpx.HTTPError:
                pass
            time.sleep(5 * (attempt + 1))
        else:
            return 0
        block = Image.open(io.BytesIO(resp.content)).convert("RGB")
        for pid, x, y in members:
            px, py = (x - x0) / res, (y1 - y) / res
            r = half_tile / res
            tile = block.crop((round(px - r), round(py - r), round(px + r), round(py + r)))
            tile.resize((TILE_PIXELS, TILE_PIXELS)).save(TILE_DIR / ("%s.jpg" % pid), quality=92)
        return len(members)

    started = time.monotonic()
    done = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, n in enumerate(pool.map(one, cells.items()), start=1):
            done += n
            if i % 20 == 0:
                print("  %d / %d blocks, %d tiles (%.0f s)" % (i, len(cells), done, time.monotonic() - started))
    print("cut %d of %d tiles; failed blocks are retried on the next run" % (done, len(houses)))
    return 0


def aerial_table() -> Dict[str, np.ndarray]:
    files = {p.stem: p for p in TILE_DIR.glob("*.jpg")}
    embed_files(files, EMBEDDINGS, "resnet18")
    npz = np.load(EMBEDDINGS)
    return {str(r): e.astype(np.float64) for r, e in zip(npz["image_ref"], npz["embedding"])}


def score(base: pd.DataFrame, table: Dict[str, np.ndarray]) -> Dict:
    rows = base[base["property_id"].isin(table)]
    fit, test = rows[rows["split"].isin(["train", "val"])], rows[rows["split"] == "test"]
    y = test["y"].to_numpy()
    with_aerial = pe.photo_on_top(table, fit, test)
    return {"fit_sales": int(len(fit)), "test_sales": int(len(test)),
            "test_sales_without_a_tile": int((base["split"] == "test").sum() - len(test)),
            "no_aerial": pe.errors_summary(y, test["base"]), "with_aerial": pe.errors_summary(y, with_aerial),
            "comparison": train.compare_errors(y, test["base"], with_aerial)}


def render(report: Dict) -> str:
    def money(v):
        return "${:,.0f}".format(v)

    def change(v):
        return "%s lower" % money(v) if v >= 0 else "%s higher" % money(-v)

    lines = ["# Aerial photo experiment", "",
             "Built by `python -m pipeline.aerial_experiment run`. Not used by the app. Seattle only, on the same",
             "test sales as the served models.", "",
             "One NAIP aerial tile per house (USDA imagery from the USGS National Map, public domain), %.0f m by"
             % TILE_METERS,
             "%.0f m centred on the parcel. ResNet18 turns each tile into numbers, and the same PCA and ridge model as"
             % TILE_METERS,
             "the street photo model learns what the sale model missed. Each cell is the average error, with the",
             "typical miss (median percent error) in brackets.", "",
             "| Aerial photo added to | Test sales | Without | With aerial photo | Change (95% range) | Result |",
             "|---|---:|---:|---:|---|---|"]
    for name, r in report.items():
        c = r["comparison"]
        lines.append("| %s | %d | %s (%.1f%%) | %s (%.1f%%) | %s (%s to %s) | %s |" % (
            name, r["test_sales"], money(r["no_aerial"]["mae"]), r["no_aerial"]["median_percent_error"],
            money(r["with_aerial"]["mae"]), r["with_aerial"]["median_percent_error"],
            change(c["mae_lowered_by_usd"]), change(c["range_95_usd"][0]), change(c["range_95_usd"][1]), c["verdict"]))
    lines += ["", "The year each tile was taken is not recorded here; NAIP flies each state every two to three",
              "years, so a tile can be from before or after the sale.", ""]
    return "\n".join(lines)


def run() -> int:
    inputs = train.load_inputs(False)
    print("Training the location-only sale model")
    location_bundle, _ = train.train_sale_model(inputs["sales"], inputs["history"])
    print("Training the house-record sale model")
    house_sales, columns, older, _ = train.house_training_inputs(inputs, False)
    house_bundle, _ = train.train_sale_model(house_sales, inputs["history"], columns, extra_train=older)
    table = aerial_table()
    report = {}
    for name, bundle in (("House-record model (what the app uses)", house_bundle), ("Location-only model", location_bundle)):
        print("Aerial photo on top of: %s" % name)
        report[name] = score(pe.sale_model_predictions(bundle), table)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "aerial_experiment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ROOT / "docs" / "aerial_experiment.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "fetch":
        return fetch(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    if len(sys.argv) == 2 and sys.argv[1] == "run":
        return run()
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
