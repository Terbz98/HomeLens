# Neighbourhood facts experiment

Built by `python -m pipeline.neighbourhood_experiment run`. Not used by the app. Seattle only, on the
same 1896 test sales as the served house-record model.

- Amenities: OpenStreetMap places within 500 m and 1 km (places to eat, grocery stores, parks, transit
  stops, schools), distance to the nearest park, transit stop, rail station and grocery store, and to
  downtown. 10,612 places in the Seattle area.
- School quality: share of students meeting the state standard (English and maths, 2024-25) at the
  house's assigned elementary, middle and high school (Seattle Public Schools 2025-26 attendance
  areas). Zones matched to a school: ES 58 of 58 zones, MS 12 of 12 zones, HS 10 of 10 zones.

| Model | Test error | Typical miss | Change against the served model (95% range) | Result |
|---|---:|---:|---|---|
| Served house-record model | $152,320 | 8.6% | | |
| + amenities | $150,453 | 8.6% | $1,867 lower ($564 higher to $4,254 lower) | no measurable difference |
| + school quality | $151,368 | 8.7% | $951 lower ($1,474 higher to $3,227 lower) | no measurable difference |
| + amenities and school quality | $150,994 | 8.5% | $1,325 lower ($1,206 higher to $3,953 lower) | no measurable difference |

Each model was chosen on the validation sales as usual. The amenities are today's map and the
school data is one recent year, used for sales back to 2015; a place or a school's results may
have been different at the time of an older sale.
