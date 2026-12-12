# Photo experiments: several photos per house, and a retrained image network

Built by `python -m pipeline.photo_experiments run`. Not used by the app. Seattle only, on the same test
sales as the served models. Each cell is the average error, with the typical miss (median percent error)
in brackets.

## 1. Several photos per house

Up to 5 Mapillary photos per house (best first by distance and pointing, panoramas left out). Their
ResNet18 numbers are averaged, then the same PCA and ridge model as the served photo model learns what
the sale model missed. Only houses with both a single photo and the extra photos are used.

| Photo added to | Test sales | No photo | One photo | Average of up to 5 photos |
|---|---:|---:|---:|---:|
| House-record model (what the app uses) | 944 | $164,785 (8.6%) | $165,689 (8.7%) | $164,204 (8.5%) |
| Location-only model | 959 | $403,256 (21.1%) | $401,079 (20.9%) | $400,602 (21.1%) |

- House-record model (what the app uses), 5 photos against no photo: $581 lower (95% range: $1,257 higher to $2,354 lower): no measurable difference.
- House-record model (what the app uses), 5 photos against one photo: $1,485 lower (95% range: $139 lower to $2,796 lower): the photo model is better.
- Location-only model, 5 photos against no photo: $2,654 lower (95% range: $27 lower to $5,293 lower): the photo model is better.
- Location-only model, 5 photos against one photo: $477 lower (95% range: $1,963 higher to $2,830 lower): no measurable difference.

66% of the test houses had all 5 photos.

## 2. Retrained image network

ResNet18's last block and a new output were retrained on the training photos to predict what the
house-record model missed (the earlier layers stay as trained on ImageNet). The epoch was chosen on the
validation sales; epoch 0 means the photo is not used.

| Setting | Validation error, epoch 0 to 6 | Chosen epoch | Test: no photo | Test: with photo | Result |
|---|---|---:|---:|---:|---|
| larger steps | $129,661, $136,990, $158,520, $145,187, $147,240, $153,759, $146,848 | 0 | $164,672 (8.7%) | $164,672 (8.7%) | photo not used |
| smaller steps | $129,661, $129,512, $130,665, $131,928, $133,149, $133,815, $136,465 | 1 | $164,672 (8.7%) | $166,132 (8.8%) | $1,460 higher (95% range: $3,118 higher to $164 lower): no measurable difference |

## What it means

On top of the house record, neither idea gives a measurable gain, so the app is unchanged. Averaging
several photos does better than one photo, and it is the only version that helps the location-only
model by more than chance. A plausible reading (not tested): most Mapillary photos are taken from a car
looking along the street, so the house is small and often hidden by trees or parked cars, and the photos
say more about the street than the house. This matches Law, Paige and Russell ("Take a Look Around"), who found that street images help
house prices through the look of the neighbourhood (arXiv 1807.07155).
