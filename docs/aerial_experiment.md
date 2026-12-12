# Aerial photo experiment

Built by `python -m pipeline.aerial_experiment run`. Not used by the app. Seattle only, on the same
test sales as the served models.

One NAIP aerial tile per house (USDA imagery from the USGS National Map, public domain), 60 m by
60 m centred on the parcel. ResNet18 turns each tile into numbers, and the same PCA and ridge model as
the street photo model learns what the sale model missed. Each cell is the average error, with the
typical miss (median percent error) in brackets.

| Aerial photo added to | Test sales | Without | With aerial photo | Change (95% range) | Result |
|---|---:|---:|---:|---|---|
| House-record model (what the app uses) | 1896 | $152,320 (8.6%) | $152,202 (8.7%) | $118 lower ($644 higher to $885 lower) | no measurable difference |
| Location-only model | 1931 | $363,904 (20.6%) | $361,972 (20.7%) | $1,933 lower ($1,136 higher to $5,066 lower) | no measurable difference |

The year each tile was taken is not recorded here; NAIP flies each state every two to three
years, so a tile can be from before or after the sale.
