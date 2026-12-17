# Model card: HomeLens

Every dollar figure below is copied from [evaluation.md](evaluation.md), which is generated from the
training run. If the two ever disagree, `evaluation.md` is right. A test
(`pipeline/tests/test_docs.py`) fails when a figure here is not found there.

## What the models are for

Estimating the current market purchase price and monthly rent of a detached single-family home in
Seattle, San Francisco or Portland. In Seattle the buy price uses the house's location, the county's
public record of the building (living area, grade, age, condition, rooms, lot, view) and, where one
exists, a licensed street photo. Elsewhere it uses location only.

Seven more King County cities (Auburn, Bellevue, Kent, Kirkland, Redmond, Renton, Shoreline) are served
by a King County model trained on the sales of Seattle and these cities together, once
`pipeline.train_king_county_local` has been run; its typical miss per city is 4.4% to 8.8%, in
[king_county_local_evaluation.md](king_county_local_evaluation.md). Without it they fall back to the
ZIP-relative model trained on Seattle only ([zip_relative_evaluation.md](zip_relative_evaluation.md)).

Not for: appraisals, lending or insurance decisions, price forecasts, other property types, other
cities, or anything where a wrong number has real consequences.

## Inputs

| Input | Used |
|---|---|
| Latitude and longitude of the confirmed house | Yes |
| Month (for the Seattle sale models) | Yes |
| King County record of the house: living area, building grade, year built and renovated, condition, bedrooms, bathrooms, stories, finished basement, number of buildings, lot size, view, waterfront | Seattle, when the confirmed house matches a county parcel. The user never types these |
| The house's previous open-market sale since 2000, moved forward by the ZIP's Zillow index, and how long ago it was | Seattle and the other King County cities, when the house sold before. Only sales before the one being priced are used |
| Licensed street photo of the exterior (Mapillary) | Seattle, when a photo exists. Its measured effect is shown next to the estimate |
| Listing text, price tags or watermarks in images | No |
| Anything about the people who live there | No |

## The models

| Model | Label | Rows | Method |
|---|---|---|---|
| Area sale model | Zillow ZIP home value, single-family, 2026-09 | 430 ZIPs in the three metro areas | Distance-weighted nearest neighbors on location |
| Area rent model | Zillow ZIP rent index, all home types, 2026-09 | 328 ZIPs | Distance-weighted nearest neighbors on location |
| Seattle location-only sale model (used when no county record matches) | Completed sale price, King County record | 9,652 sales, 2023-11-05 to 2026-11-04 | Distance-weighted nearest neighbors on location |
| Seattle house-record sale model (used by the app) | Same sales, plus 24,038 older sales since 2015 used for learning only | 9,475 sales scored | Gradient boosted trees on location, month, the house record and the previous sale |
| Seattle photo model (used by the app on top of the house-record model) | Same sales, houses with a matched photo | 6,227 sales | Fixed ResNet18 photo embedding (chosen by cross-validation), PCA, ridge regression on what the house-record model missed |

Each model is compared against simple baselines. The choice between candidates is made on validation
data or by cross-validation on training rows, never on the test data.

## Results

### Seattle buy price with the house record (test split: the newest 1,896 sales, median price $1,116,500)

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline: city median | $511,161 | $906,039 |
| Baseline: ZIP median of past sales | $439,296 | $808,971 |
| Location only, same rows | $360,493 | $676,385 |
| Location plus house record and previous sale (chosen model) | $152,320 | $257,460 |

The median error is 8.6% of the sale price, against 20.6% for location only. On the 1,629 test sales
where Zillow has a ZIP value for the sale month, that ZIP value is off by $486,713 on average and the
house-record model by $151,624. The 80% price range is plus or minus 18.4%, and it held the real
price for 81.9% of the test sales.

The model also learns from 24,038 older Seattle sales (since 2015). They join the training sales only,
so the test sales are exactly the same as without them. A paired check on those test sales (README,
"Older sales") found a lower average error beyond what resampling can explain and the same typical
miss: they mostly reduce the large misses, as the lower RMSE shows.

2,141 of the 9,475 sales had a usable earlier sale of the same house. Adding it lowered the typical
miss from 9.2% to 8.6% on the same test sales (measured before it was added to the app).

177 sales were left out because the house was built or renovated in or after the year it sold: the
county record shows today's building, which is not the one that was sold.

Plain reading: two neighbouring houses now get different prices, because a larger, newer or higher
grade house is priced higher. The record is what the location-only model was missing.

### Seattle buy price, location only (test split: the newest 1,931 sales, median price $1,125,000)

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline: city median | $517,088 | $937,696 |
| Baseline: ZIP median of past sales | $444,860 | $843,839 |
| Location only (chosen model) | $363,904 | $692,018 |

This model is used only when the confirmed house cannot be matched to a county parcel.

### Area models (each ZIP predicted by a model that never saw it)

| City ZIPs | Home value: baseline MAE | Home value: model MAE | Rent: baseline MAE | Rent: model MAE |
|---|---:|---:|---:|---:|
| Seattle (23) | $269,274 | $114,710 | $251 | $294 |
| San Francisco (20) | $794,034 | $478,867 | $1,354 | $514 |
| Portland (27 for value, 26 for rent) | $146,279 | $99,802 | $213 | $193 |

The baseline is the median of the metro area. For Seattle rent the model is worse than that baseline.
These are errors against a ZIP's typical value, not against individual houses. There are few ZIPs per
city, so the figures are rough.

### Does the exterior photo help?

Short answer: a photo carries a small real signal beyond location, but almost nothing beyond the
county record.

**Coverage.** Mapillary had a usable photo (taken 3 to 40 m away and, when the direction is known,
pointing toward the house) for 5,465 of 9,487 sold Seattle houses, which is 57.6%. For random spots
near ZIP centers the share was 73.3% in San Francisco, 50.9% in Portland and 44.2% in Seattle.

**Three ways to turn a photo into numbers were compared:** ResNet18 and ConvNeXt-Tiny (pretrained
image networks, used unchanged), and Harris corner features, the corner and edge measurements of DSP
Lab 7 counted in a 3 x 3 grid (`core/harris.py`). The encoder is chosen by cross-validation on the
training rows only.

**Photo on top of location only** (the professor's question), 1,095 test sales with a photo:

| Encoder | Without photo | With photo | Result |
|---|---:|---:|---|
| ResNet18 | $403,273 | $401,286 | No measurable difference |
| ConvNeXt-Tiny (chosen) | $403,273 | $400,472 | The photo model is better |
| Harris corners (DSP Lab 7) | $403,273 | $401,817 | The photo model is better |

ConvNeXt lowered the MAE by $2,801. Resampling the test rows 2,000 times gives a range from $384 to
$5,286 lower, so the gain is real, but it is under 1% of the error. The Harris features also gave a
small real gain.

**Photo on top of the house record** (what the app uses), 1,080 test sales with a photo:

| Encoder | Without photo | With photo | Result |
|---|---:|---:|---|
| ResNet18 (chosen) | $164,672 | $165,245 | No measurable difference |
| ConvNeXt-Tiny | $164,672 | $163,909 | No measurable difference |
| Harris corners (DSP Lab 7) | $164,672 | $165,639 | The photo model is worse |

Once the model knows the living area, grade and age, the photo adds nothing measurable. A plausible
reading (the author's, not tested): what the photo can show, such as size and how new and well kept
a house looks, is already in the record.

**Two tries to make the photo help more (not used by the app).** (1) Averaging up to 5 photos per
house instead of one, and (2) retraining ResNet18's last block on the house photos. On top of the
house record neither gave a measurable gain. Averaging did better than one photo, and on top of
location only it was the one version that beat chance. Details in
[photo_experiments.md](photo_experiments.md).

**Aerial photos (not used by the app).** One public-domain NAIP aerial tile per Seattle house (60 m
square, roof, yard and trees seen from above), with the same encoder and model as the street photo.
Every house has one, unlike street photos. It made no measurable difference on top of the house
record or on top of location only. Details in [aerial_experiment.md](aerial_experiment.md).

**Neighbourhood facts (not used by the app).** OpenStreetMap amenities near each house (places to eat,
grocery stores, parks, transit, schools, distance to downtown) and the test results of the house's
assigned schools. Neither made a measurable difference on top of the house-record model. A plausible
reading (not tested): with tens of thousands of sales, latitude and longitude already let the model
learn what each neighbourhood is worth. Details in [neighbourhood_experiment.md](neighbourhood_experiment.md).

**How the app uses it.** The photo model is used whenever a photo is found (setting
`HOMELENS_PHOTO_MODEL=on`, the default), and the panel shows the photo and this test result next to
the estimate. With `HOMELENS_PHOTO_MODEL=auto` it is used only if it lowered the calibration error by
at least 2%. It raised it by 0.62%, so in that mode it would not be used.

**Area experiment (not used by the app).** 463 photos near random spots in the three cities, each
labeled with its ZIP's Zillow value, with whole ZIPs held out. Typical home value: location only
$285,597, location plus photo $277,606. Resampling whole ZIPs gives a range from $1,285 higher to
$18,427 lower, so no measurable difference.

**Photo date.** A photo and a sale can be years apart. Across 6,227 Seattle sales with a dated photo,
the median gap is 5.2 years, only 21.1% of photos were taken within 3 years of the sale, and 758 were
taken after the sale. Checked with 5-fold cross-validation grouped by house (on top of the
house-record model):

| Photos taken | Sales | Without photo | With photo | Result |
|---|---:|---:|---:|---|
| Within 3 years of the sale | 1,317 | $132,412 | $131,161 | No measurable difference |
| 3 to 5 years | 1,648 | $142,352 | $141,553 | No measurable difference |
| More than 5 years | 3,262 | $137,628 | $137,169 | No measurable difference |
| Within 3 years, photo model trained on those photos only | 1,317 | $132,412 | $131,742 | No measurable difference |

Recent photos did not help more than old ones.

**Likely reasons the photo adds little (not tested, the author's reading).** Most Mapillary photos
are dashcam frames that look along the road, not at the house. The image networks were never tuned
on houses. Much of a house's price comes from its interior, which no street photo shows.

## Prediction ranges

- **Seattle buy price:** split conformal range. The relative errors on a calibration split set the
  width, and coverage is measured on the test split. Each Seattle model has its own range (house
  record: plus or minus 18.4%; with a photo: plus or minus 17.3%; location only: plus or minus
  38.0%). The details are in evaluation.md under "Prediction range".
- **Other King County cities:** each city's range is re-sized each month on that city's latest
  misses, with the same self-correcting level as Portland (a city with fewer than 50 calibration sales
  uses the shared range). In a month-by-month replay of each city's newest sales it held between
  75.2% (Kent) and 82.1% (Auburn), against 73.0% to 89.8% for a range sized once on each city's
  calibration sales; details in king_county_local_evaluation.md.
- **San Francisco buy price:** the same self-correcting range, sized on the served model's misses on
  the latest 84 sales (now plus or minus 24.1%). In the month-by-month replay it held 79.8% of the 168
  test sales, against 84.5% for plus or minus 30.9% sized once. With 168 test sales this figure moves
  by about 3 points by chance, so the gain is likely but not proven.
- **Portland buy price:** one width per predicted-price group, re-sized each month on the latest 3,370
  misses, with a self-correcting level that widens the range after a month with too many sales outside
  it and narrows it after a month with too few (now plus or minus 21.7% to 25.4%). In a month-by-month
  replay of the test sales, with the model retrained each month and each range sized only on earlier
  sales, it held 79.9%, against 74.7% for one width sized once. The step size was chosen on the
  calibration months only; details in portland_evaluation.md.
- **Rents and area-level figures:** no range. There are no per-house rent labels to check one against.
- **Furnished numbers:** no range. They add an assumption, not a prediction.

No confidence percentages are invented. Every coverage number shown in the app was measured.

## Leakage controls

- Seattle sales are split by date: oldest for training, then validation, calibration, and the newest
  for testing.
- A house that sold more than once is kept only in the newest split it reaches, so no house is on
  both sides. The evaluation reports the overlap count, which is 0.
- Area models are evaluated with every ZIP held out in turn.
- Scaling, PCA and every other fitted step are fitted on training rows only.
- One photo is used for one house only, so the same photo cannot be in training and testing.
- The county house record shows today's building. Sales of houses built or renovated in or after
  the sale year are dropped, so the record never describes a building that did not exist at the sale.
  Small changes the county did not record as a renovation can still differ from the sold house.

## Furnished estimates

A photo of the outside cannot show furniture, and the county record does not list it. HomeLens therefore
uses one fixed package for every house, defined in `config/furniture_package.json`.

| Item | Value | Basis |
|---|---:|---|
| Package cost when new | $6,250 | Sum of assumed item prices |
| Added to the purchase price | $2,188 | 35% assumed resale fraction |
| Added to monthly rent | $174 | Cost when new spread over 36 months |

All three are assumptions set by the project author and can be edited. None is a measured premium.
The data sources contain no verified furnished and unfurnished rental records, so no furnishing
effect was learned from data, and the furnished rent is labeled a scenario estimate.

## Single-family rent adjustment

Zillow publishes a ZIP-level rent index only for all home types together. The app multiplies it by
the metro-wide ratio of the single-family rent index to the all-homes rent index (the ratios are in
evaluation.md). This assumes the ratio is the same in every ZIP of a metro, which is a simplification.

## Known limitations

- Per-house labels exist for Seattle only. Elsewhere the buy price is an area-level figure.
- Rent is area-level everywhere.
- Location alone has a large error for individual houses. Outside Seattle no house record is used.
- The county record can be out of date, and the app does not inspect the house.
- The property type is confirmed by the user, not detected.
- Street photos are often dashcam frames looking along the road, may be years old, and may show the
  wrong house. The app shows the photo it used and lets the user reject it.
- The photo result is for three encoders, one photo source and one city. It does not show that the
  exterior of a house carries no price information.
- The served Seattle model is refit on all rows, including the test rows, so its own error is not
  measured directly. The reported error is for the version trained without the test rows.
- Sale filters drop unusual sales (related parties, estates, quit claims), so the model reflects
  ordinary open-market sales only.
