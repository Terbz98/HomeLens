# Portland per-house prices (part 2)

## Does Portland publish sale prices?

Yes. Multnomah County's public tax parcel layer has the most recent sale price, sale date and deed type of
every parcel, and Metro's RLIS tax lots carry a second copy of the price and sale month. So Portland has its
own trained model, and the backup model (`pipeline/portable_zip_relative.py`) is not needed here.

Measured results are in [portland_evaluation.md](portland_evaluation.md). Do not copy numbers from memory.

## Run it

After the standard download, build and train steps in the README:

```bash
python -m pipeline.portland --download
```

```bash
python -m pipeline.train_portland
```

The standard server is built with this Portland module, so the usual command serves Portland prices once
`models/real/portland.joblib` exists. The extension needs no change.

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

A Portland house whose address matches a county record gets its own price. Any other Portland address, or a
house with an incomplete record, keeps the area-level estimate. Seattle and San Francisco answers are the same
as from the standard server (`backend/tests/test_portland.py` checks this).

## Files

Nothing existing was edited. All of part 2 is in new files:

| File | What it does |
|---|---|
| `core/portland.py` | house record fields, address matching |
| `pipeline/portland.py` | download, house records, sale filter |
| `pipeline/train_portland.py` | training, test, report |
| `backend/app/portland.py` | the server with Portland prices |
| `pipeline/tests/test_portland.py`, `backend/tests/test_portland.py` | tests |

## Data

| Source | Used for | Terms |
|---|---|---|
| Multnomah County tax parcels (public ArcGIS layer) | sale price and date, deed type, living area, lot, year built | Public layer, "for reference use only", no explicit license stated |
| Metro RLIS tax lots | city limits, positions, price check | RLIS Open Database License |
| Metro RLIS building footprints | building type, stories, height, footprint | RLIS Open Database License |
| RealEstateDataset Multnomah County | bedrooms and bathrooms only | Publisher's CC0 dedication (same publisher as part 1) |

- Owner, buyer and seller names are never requested. No data file or model is committed.
- PortlandMaps itself refuses connections from some networks outside the United States. The county and Metro
  layers hold the same assessor data and are hosted on ArcGIS Online, so they are used instead.
- The county's assessed values are not used as inputs: they are themselves price estimates.

## Which sales count

Detached single-family houses inside Portland city limits: the county lists one single-family house with one
unit, and the city's building record also says House. A sale is kept when it is a warranty deed from 2019 or
later, the deed on file belongs to that sale, the deed covers one parcel, the house is older than the sale, and
Metro's price for the same month does not contradict it. The row count after each rule is in the report.

## Limitations

- Each parcel shows only its latest sale, so a house that sold twice since 2019 counts once, and older years
  hold fewer sales than really happened.
- The record describes the house today. A remodel after the sale cannot be seen.
- Interior condition is not recorded, and King County's building grade and view have no Portland equivalent.
- Expensive houses are underestimated and the cheapest quarter is overestimated (table in the report).
- The prediction range covers fewer test sales than its 80% target. The app shows the measured number.
- The county layer is a snapshot (sales to August 2026 in the download used here).
- A few houses inside the city have a ZIP that `config/cities.json` files under another city (for example
  97035). The app still calls those unsupported, because that file was left alone.
- The small parts of Portland in Washington and Clackamas counties keep the area-level estimate.
- There is no Portland photo model.
