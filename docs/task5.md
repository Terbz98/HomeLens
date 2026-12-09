# Task 5: house-facing photos and house-price-based rent

## Verification

Run `python -m pytest` and `cd extension && npm test && npm run check`. The standalone crop and rent numerical tests passed in the review bundle. The photo experiment has been run on real data; the result is below.

## Photo experiment

Use existing downloaded Mapillary photos and processed Seattle data. Keep the Mapillary token in the local .env file.

```sh
python -m pipeline.task5_photo_test --encoders harris
python -m pipeline.task5_photo_test
```

The experiment leaves production models, raw photos and existing embeddings untouched. One original image is assigned to one property, following the existing de-duplication rule, avoiding leakage across splits. Recompute both variants; each encoder compares exactly the same usable paired properties and existing time-based split. Results: reports/task5/comparison.json and crop_audit.csv. Report paired coverage and MAE/RMSE, not only percentage improvement. Do not compare a restricted subset with the old report's all-photo MAE. Encoder-specific subsets can differ when decoding fails; don't rank encoders across different subsets.

Mapillary headings are estimates; unknown lens field of view (assumed 90°), camera pitch/roll, occlusion and panorama center alignment can produce errors. A 2:1 panorama is projected to an 80° perspective; normal photos use a signed bearing crop. Manually inspect the crops before interpreting results. For reliable comparison, pass --manual-only --boxes boxes.csv (normalized coordinates: property_id,left,top,right,bottom) and/or --headings headings.csv (image_ref,heading_deg, verified center heading). Choose boxes using image geometry only, without seeing sale prices or model performance. Missing/unusable photos are skipped and audited. A manual box for a panorama is a rectangular crop, not a perspective projection; prefer verified headings for full panoramas. Use only licensed photographs. Keep source provenance, CC BY-SA 4.0, and mark modifications; don't commit raw data or images without checking license and privacy.

## Photo experiment result (run 2026-12-09)

Camera directions were looked up once per photo on Mapillary and stored as `compass_angle_deg` in
`data/processed/image_matches.csv`, so the run needs no live lookups (an earlier run lost most photos to
dropped connections). Of 5,566 matched photos, 2,566 could be cropped toward the house. The other 3,000
were skipped because the house lies outside the camera's view (1,773) or too close to its edge (1,227).
All crops use estimated headings; none were checked by hand.

Same 489 newest test sales for every row, photo models on top of the location plus house record model,
which alone has MAE $176,391. Each change was checked by resampling the test sales 2,000 times.

| Encoder | Original photo | Cropped photo | Original photo vs none | Cropped photo vs none |
|---|---:|---:|---|---|
| ConvNeXt-Tiny | $176,099 | $179,210 | No measurable difference | No measurable difference |
| Harris corners | $180,276 | $179,768 | Photo model is worse | Photo model is worse |
| ResNet18 | $179,501 | $181,060 | Photo model is worse | Photo model is worse |

Cropping toward the house did not make the photo useful: it was slightly worse for ConvNeXt and ResNet18
and slightly better for Harris, and in no case better than using no photo. A look at a few crops showed
that about half face a house front; the rest still show mostly street or trees, because the camera
direction from Mapillary is an estimate. Full numbers: `reports/task5/comparison.json`.

## Harris figure

```sh
python -m pipeline.task5_harris_figure path/to/cropped_house.jpg --attribution 'Mapillary contributor NAME, image ID, CC BY-SA 4.0'
```

Use a real house crop selected from the audit. The generated 1920 × 1080 PNG uses the same threshold, response, local maxima, and 3×3 grid as core/harris.py. It shows Harris features, not CNN attention. Keep a source link and attribution on the slide. The derived photo is subject to the source license.

## Rent

Monthly rent = predicted unfurnished purchase price × (local adjusted monthly rent / local home value). The existing metro single-family ratio adjusts the area's all-home rent index; it is not itself the rent-to-price ratio. For a house with building-specific features (county record or photo), use the ratio-derived rent, with a scenario label and no validated rent interval. If house information or inputs are missing or invalid, retain the area-level estimate. Furnished rent remains the existing furniture scenario. No individual rent labels are available to validate the derived estimates; this is a transparent heuristic.

No production crop model is served until the experiment has been evaluated and inference preprocessing is matched to training.
