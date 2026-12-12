# HomeLens

HomeLens is a Chrome extension for Google Maps. You select a house on the map, confirm it, and a side
panel shows four estimates:

1. Purchase price without furniture (US dollars)
2. Purchase price with furniture (US dollars)
3. Monthly rent without furniture (US dollars per month)
4. Monthly rent with furniture (US dollars per month)

It is a student prototype for an Introduction to Machine Learning course. The numbers are estimates
of current market prices. They are not appraisals, forecasts or guarantees.

**Supported:** detached single-family homes in Seattle, San Francisco and Portland, plus seven more
King County cities (Auburn, Bellevue, Kent, Kirkland, Redmond, Renton, Shoreline) once their model is
built (see "King County model" below). Anything else is reported as unsupported.

**You never enter** bedrooms, bathrooms, floor area or interior details. In Seattle, San Francisco
and Portland the app looks these up in the public county record for the house you confirmed, so two
neighbouring houses get different prices. In Seattle a licensed street photo is analyzed too, where one
exists. The side panel also draws a small map of the block with the house you picked highlighted.

## What each number really is

| Estimate | Seattle | San Francisco, Portland | Other King County cities |
|---|---|---|---|
| Buy, without furniture | Per-house model trained on real King County sale records, using the house's location, its county record and a street photo | Per-house model trained on that city's sale records and county house records, once their models are built (see below). Area-level (Zillow ZIP values) when the address matches no county house | King County model trained on the sales of Seattle and these cities, from the house's location, county record and previous sale (falls back to the Seattle-trained ZIP-relative model when only that is built). Area-level when the address matches no county house |
| Rent, without furniture | House-price-based scenario when house information or a photo is available; otherwise Zillow ZIP rent index | House-price-based scenario when the buy price is per-house; otherwise area-level | House-price-based scenario when the buy price is per-house; otherwise area-level |
| Buy, with furniture | The number above plus the assumed resale value of one fixed furniture package | same | same |
| Rent, with furniture | The number above plus a scenario amount per month | same | same |

The side panel labels every number as a per-house model, an area-level figure, or a scenario. The
furnished numbers are assumptions, not predictions: a photo of the outside cannot show furniture.
Measured accuracy is in [docs/evaluation.md](docs/evaluation.md) and explained in
[docs/model_card.md](docs/model_card.md).

## Parts

```
extension/   Chrome extension (Manifest V3, plain JavaScript, no build step)
backend/     FastAPI server that makes the estimates
pipeline/    data download, validation, training and evaluation scripts
core/        code shared by the backend and the pipeline (features, furniture, photo providers)
config/      supported cities, data sources, furniture package
data/        fixtures/ holds small SYNTHETIC test data. Real data is downloaded, never committed
docs/        architecture, licensing, data schema, model card, walkthrough, proposal script
```

## 1. Install

You need Python 3.9 or newer, Google Chrome 116 or newer, and Node.js 20 or newer (only to run the
extension tests).

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

## 2. Get data and train (real predictions)

One command downloads the public data (about 290 MB), checks it, trains the models and writes the
evaluation report. It takes a few minutes.

```bash
python -m pipeline.run_all
```

The separate steps, if you want to run them one at a time:

```bash
python -m pipeline.download
```

```bash
python -m pipeline.build_dataset
```

```bash
python -m pipeline.train
```

```bash
python -m pipeline.evaluate
```

Trained models are saved in `models/real/`. The report is written to `docs/evaluation.md`.

### Optional: street photos

Photos come from Mapillary, not from Google (see [docs/licensing.md](docs/licensing.md)). Put a free
Mapillary client token in `.env` as `MAPILLARY_TOKEN=...`, then:

```bash
python -m pipeline.fetch_images --houses 10000 --area-points 12
```

```bash
python -m pipeline.embed_images
```

```bash
python -m pipeline.train
```

```bash
python -m pipeline.evaluate
```

`embed_images` turns each photo into numbers with three encoders (ResNet18, ConvNeXt-Tiny, and Harris
corner features from DSP Lab 7). Training keeps the one with the lowest cross-validated error.

By default the app uses the photo model whenever a photo is found and shows its measured effect next
to the estimate. Set `HOMELENS_PHOTO_MODEL=auto` in `.env` to use it only when it lowered the error by
at least 2% in training, or `off` to never use it. The full result is in
[docs/evaluation.md](docs/evaluation.md) and [docs/model_card.md](docs/model_card.md).

## Task 5: house-facing photo experiment

See [docs/task5.md](docs/task5.md) for the paired raw/cropped evaluation and Harris figure.

## Photo experiments: several photos per house, retrained image network

Two tries at making the Seattle photo help more; neither is used by the app.

```bash
python -m pipeline.photo_experiments fetch   # up to 5 Mapillary photos per house (about 2 hours)
python -m pipeline.photo_experiments run     # scores both ideas on the same test sales
```

The results are in [docs/photo_experiments.md](docs/photo_experiments.md).

The same test with public-domain aerial photos (USDA NAIP, one tile per Seattle house):

```bash
python -m pipeline.aerial_experiment fetch   # about 2 hours, 154 MB
python -m pipeline.aerial_experiment run
```

The results are in [docs/aerial_experiment.md](docs/aerial_experiment.md).

## Neighbourhood facts experiment: amenities and school quality

Download the OpenStreetMap extract for Washington once by hand
(`washington-latest-free.gpkg.zip` from download.geofabrik.de, 747 MB) into `data/raw/osm/`, then:

```bash
python -m pipeline.neighbourhood_experiment download   # school zones and test results
python -m pipeline.neighbourhood_experiment run
```

The results are in [docs/neighbourhood_experiment.md](docs/neighbourhood_experiment.md). Not used by the app.

## 3. Start the backend

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Check it: open http://127.0.0.1:8000/health. The typed API description is at
http://127.0.0.1:8000/docs.

### San Francisco purchase model preview

After building the standard real-data models, run the San Francisco pipeline in the same
virtual environment.

```bash
python -m pip install "shapely>=2,<3"
python -m pipeline.san_francisco --download
python -m pipeline.train_san_francisco
```

DataSF supplies the address, parcel, footprint, and house details. The purchase labels come
from the October 2026 RealEstateDataset county file. The results are in
`reports/san_francisco_data.json` and `reports/san_francisco_evaluation.json`. The preview
uses the evaluated model with its test sales kept out of training.

Training uses only sales whose date the Assessor's own roll confirms (within 14 days), because the
sales file also holds non-market transfers and errors (for example a $62,000 "sale" of a 2,309 sq ft house).

**Previous-sale clue from the tax roll.** Under Proposition 13 a house's assessed value is reset to its
market value when it sells and then grows at most 2% a year. So the roll of the year before a sale says
roughly what the house last sold for. `pipeline/san_francisco_values.py` downloads the assessed values for
2007 to 2025 and gives the model that earlier value, moved forward by the Zillow ZIP index, with how long ago
it was (only rolls from before the sale being priced are used):

```bash
python -m pipeline.san_francisco_values --download
```

```bash
python -m pipeline.train_san_francisco
```

On the same 168 newest confirmed sales the typical miss went from 14.7% to 13.9% and the average error
from $604,054 to $514,568. 5,203 of the 7,487 houses in the app have the clue.

Tried and not used: the reset values themselves as extra sale prices. They match the real price within
5% for 94.7% of the confirmed sales they could be compared with, but adding 4,876 of them to training made
the typical miss on the confirmed test sales worse by 4.0 points (resampling range 0.3 to 7.6 points),
probably because resets also cover family and other non-market transfers.

The San Francisco model is used by default once `models/real/san_francisco.joblib` exists. To switch it
off, set `HOMELENS_SAN_FRANCISCO_PREVIEW=0` for the backend process.
An eligible confirmed address with a complete assessor record uses the house model. An
unmatched address or incomplete record uses the area estimate.

If you have a Mapillary token, use `python -m pipeline.fetch_images --city san_francisco --houses 1123`
and `python -m pipeline.embed_images --city san_francisco`, then rerun San Francisco training.

### King County model (the seven cities)

One model trained on the sales of Seattle and the seven other King County cities together, with the same
inputs as the Seattle model: location, sale month, the county house record and the house's previous sale.
Its typical miss on each city's newest sales is 4.4% (Auburn) to 8.8% (Bellevue); see
[docs/king_county_local_evaluation.md](docs/king_county_local_evaluation.md). Build it after the standard
real-data pipeline:

```bash
python -m pipeline.king_county_cities --download
```

```bash
python -m pipeline.train_king_county_local
```

This writes `models/real/king_county_local.joblib`. The backend prefers it over the ZIP-relative model
below when both exist.

**Older sales.** The Seattle model and this one also learn from older open-market sales since 2015
(24,038 in Seattle, 50,948 for the King County model). They are used for learning only, so the test sales
stay the same; they lowered the average error (Seattle $165,209 to $156,087 and the seven cities $137,050
to $129,705 on the King County model's test sales, both beyond what resampling can explain) and left the
typical miss about the same.

**Previous sale.** The Seattle model and this one also use the house's previous open-market sale since
2000, moved forward by the ZIP's Zillow index (`pipeline/sale_history.py`). Only sales before the one
being priced are used, and a sale is ignored when the house was rebuilt or renovated after it.

### ZIP-relative model (works in any city)

Instead of the price, this model predicts how much more or less a house is worth than the typical
house in its ZIP code (Zillow ZIP value in the sale month), from the house record only. It uses no
latitude or longitude, so it can be used wherever Zillow publishes a ZIP value. It is trained on
Seattle only. Three other King County cities (Bellevue, Kent, Renton) are used to choose the input
set and size the prediction range, and four more (Auburn, Kirkland, Redmond, Shoreline) are scored
once at the end. Run it after the standard real-data pipeline:

```bash
python -m pipeline.king_county_cities --download
```

```bash
python -m pipeline.train_zip_relative
```

The results are written to [docs/zip_relative_evaluation.md](docs/zip_relative_evaluation.md). The
model is saved to `models/real/zip_relative.joblib`.

To let the app price houses in the seven King County cities with it, package it once:

```bash
python -m pipeline.king_county_serving
```

This writes `models/real/king_county_cities.joblib`. The backend loads it at start, if present. Each
estimate shows the error and range coverage measured for that city. Bellevue, Kent and Renton were used
to size the range, so their coverage is not an independent check, and the side panel says so. Rerun it
after refreshing the data so the Zillow ZIP values stay current.

A portable version uses only the house fields San Francisco's assessor also publishes (living area,
lot, year built, bedrooms, bathrooms, stories) and is tested on San Francisco's sales. Run it after
the San Francisco pipeline (`python -m pipeline.san_francisco --download`):

```bash
python -m pipeline.portable_zip_relative
```

The results, including why San Francisco is harder, are in
[docs/portable_zip_relative_evaluation.md](docs/portable_zip_relative_evaluation.md).

The Portland transfer test checks the portable model in a city never used for any choice, with and
without a few local sales. Its rules were committed before the first run. It needs the Portland data
from the Portland per-house pipeline first (`python -m pipeline.portland --download`):

```bash
python -m pipeline.portland_transfer_test
```

The result is in [docs/portland_transfer_test.md](docs/portland_transfer_test.md). A one-page summary
of all three tests (King County, Portland, San Francisco) is written by:

```bash
python -m pipeline.task3_summary
```

It is in [docs/task3_summary.md](docs/task3_summary.md).

### Portland per-house prices

After the standard steps, build Portland's house records and train its model:

```bash
python -m pipeline.portland --download
```

```bash
python -m pipeline.train_portland
```

This writes `models/real/portland.joblib`. The standard backend command above loads it at start, if
present. A Portland address that matches a county house gets its own price; any other Portland address
keeps the area-level estimate. Details and results: [docs/portland.md](docs/portland.md).

### Building permits (tried, not used)

`pipeline/permits.py` downloads Seattle's and San Francisco's building permits (`--download`) and gives the
model the total estimated cost and number of a house's permits in the 5 years before the date priced (only
earlier permits). Measured on the same test sales:

- Seattle: typical miss 8.62% to 8.66%; resampling range 0.30 points worse to 0.28 better. 945 of 9,475
  sales had a permit in those 5 years.
- San Francisco: typical miss 13.91% to 13.49%; resampling range 1.29 points worse to 2.22 better.

Neither is a measurable gain, so the app does not use them.

### Comparable sales (tried, not used)

`pipeline/comps.py` adds what the 10 nearest houses sold for recently (price per square foot, moved to the
month being priced, only earlier sales) as inputs. Measured on the same test sales:

- Seattle: worse, typical miss 8.62% to 8.87% (and 9.14% with every sale since 2000 as comparables).
- San Francisco: typical miss 13.91% to 12.35%, but resampling the 168 test sales gives a range from 0.76
  points worse to 3.80 points better, so the gain could be chance.

The price models already learn neighbourhood prices from location, which is the likely reason. The app
does not use them.

### Map of the block

When an estimate is shown, the side panel draws the buildings around the house and highlights the one
that was priced. The outlines are looked up live, through the backend, from each city's public building
layer: City of Seattle Building Outlines 2023, DataSF building footprints, and Metro RLIS building
footprints. If the service does not answer, the map is simply left out.

In Street View, the priced house is also outlined in yellow on the Google Maps page itself. The outline is
placed with geometry, from the camera position and direction in the page address and the house's building
outline (`extension/lib/street_view.js`); the extension never reads the Street View picture. It assumes a
2.5 m camera height and a 7 m house height, so it is approximate, and it moves into place when you stop
turning. When the house is out of view, an arrow shows which way to turn.

### Demo mode (no downloads)

Demo mode serves models trained on the small synthetic fixtures in `data/fixtures`. Every response
and the side panel are stamped "Demo mode". Demo numbers are made up and say nothing about real houses.

```bash
python -m pipeline.train --fixtures
```

```bash
HOMELENS_DEMO=1 uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## 4. Load the extension in Chrome

1. Open `chrome://extensions`.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and choose the `extension` folder of this project.
4. Click the puzzle icon in the toolbar and pin **HomeLens**.
5. Reload any Google Maps tab that was already open.

## 5. Use it on Google Maps

1. Open https://www.google.com/maps and click a house, or search for its address, so that the
   address panel is showing.
2. Click the HomeLens toolbar icon. The side panel opens.
3. Check the address under **Property**. If you were in Street View with no address selected,
   HomeLens lists the nearest houses (Seattle) or asks for the address. It never picks one for you.
4. Choose **Detached single-family house**.
5. Click **Estimate**.

If the address is not detected, type it (with city and state) or paste a map pin as
`latitude, longitude`.

## How to tell demo from real predictions

| You see | Meaning |
|---|---|
| Purple **Demo mode** pill and banner, tags "Demo, not real" | Synthetic data. Not a valuation. |
| Tag **Trained model** + **Per-house model** | Predicted by a model trained on real individual sales |
| Tag **Trained model** + **Area-level figure** | A typical value for the area, not for this house |
| Tag **Scenario** + **Assumption added** | Unfurnished number plus a fixed assumed furniture amount |
| "Range ... to ..." under a price | A range checked on held-out sales, with its measured coverage |
| "A reliable range is unavailable" | No valid way to check a range for that number |

`GET /health` also reports `"mode": "real"` or `"mode": "demo"`, and every estimate carries
`is_demo`, `result_kind` and `model_version`.

## Import your own data

Individual sale or rental records can be added in the schema described in
[docs/data_schema.md](docs/data_schema.md). Check a file with:

```bash
python -m pipeline.validate path/to/records.csv --clean-out cleaned.csv
```

The command lists every check and exits with an error if a blocking problem is found.

## Tests

```bash
python -m pytest
```

```bash
cd extension && npm test && npm run check
```

## Credentials and permissions

| What | Needed for | Where it goes |
|---|---|---|
| Mapillary client token (free) | Street photos. Optional. | `MAPILLARY_TOKEN` in `.env`, on the server only |
| Nothing else | Zillow, Census and King County data are public downloads | |

The extension holds no secrets. Chrome permissions it asks for:

| Permission | Why |
|---|---|
| `sidePanel` | To show the HomeLens panel next to the page |
| Content script on `https://www.google.com/maps/*` only | To read the Google Maps page address (URL), which contains the selected address, and, in Street View, to draw an outline over the spot where the priced house is. It reads nothing else on the page (not the picture) and runs on no other site. |
| Host access to `http://127.0.0.1:8000/*` | To ask the local backend for estimates |

It does not ask for `tabs`, `history`, `activeTab`, `storage` or access to all sites.

## Known limitations

- San Francisco and Portland purchase prices are per-house only for addresses that match a county house
  record, and only after their pipelines have been run; otherwise they are area-level figures. San
  Francisco has too few confirmed sales to measure a price range, so none is shown there. House-specific rent uses a local rent-to-price ratio when a house-specific purchase estimate uses building information; it is not validated on individual rent contracts.
- Location alone is a weak predictor of one house's price. In Seattle the county house record fixes
  most of that (median error 8.6% instead of 20.6%). Outside Seattle there is no house record. See
  [docs/evaluation.md](docs/evaluation.md).
- Property type is confirmed by you. HomeLens does not detect it.
- Street photos add a small measurable gain over location alone, but no measurable gain once the
  county house record is used. Coverage is uneven: 57.6% of Seattle houses had a usable photo.
  Photos are often years away from the sale date (median 5.4 years), and recent photos did not help
  more (see the photo date experiment in [docs/evaluation.md](docs/evaluation.md)).
- Google Street View images are never read, stored or sent to a model. That part of the original
  idea is blocked by Google's terms. See [docs/licensing.md](docs/licensing.md).
- The backend is meant to run on your own computer. It has no accounts and no HTTPS.

## Troubleshooting

| Problem | Fix |
|---|---|
| Panel says **Backend unavailable** | Start the backend (step 3) and click **Try again** |
| Panel says **This tab is not Google Maps** on a Maps tab | Reload the Maps tab once after loading the extension |
| Panel says **Insufficient data** | Train the models (step 2) or start in demo mode |
| Typed address is not found | Include house number, street, city and state. The US Census lookup does not answer from some networks outside the United States, so OpenStreetMap is tried first. |
| "encountered in matmul" warnings while training on a Mac | A known false warning from NumPy on macOS. The results are unaffected. |
| Download of a Zillow file fails | Open the link printed by the script in a browser and save the file to the path it prints |

## Data and credits

Home value and rent indexes: Zillow Research (ZHVI and ZORI). Sale records and parcel positions: King
County, Washington. ZIP center points: US Census Bureau. Address lookup: OpenStreetMap Nominatim, data
(c) OpenStreetMap contributors, and the US Census Bureau geocoder. Street photos: Mapillary
contributors, CC BY-SA 4.0. Details in [docs/licensing.md](docs/licensing.md).
