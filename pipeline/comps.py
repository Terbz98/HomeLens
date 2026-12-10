"""Comparable sales: what nearby houses sold for recently, as an input to the price models.

For each house being priced (a training sale, a test sale, or a house priced today) this finds the K nearest
other houses that sold before that date, turns each of their prices into a price per square foot, moves it to
the month being priced with the Zillow ZIP index, and keeps the median. Two inputs come out:

    comp_log_ppsf     log of the median time-adjusted price per square foot of the K nearest earlier sales
    comp_distance_m   median distance to those sales, so the model can trust close comparables more

Only sales strictly before the date being priced are used, never the house itself, so nothing from the
future and nothing about the answer leaks in. Studies of automated valuation find recent nearby sales among
the strongest predictors (Case et al. 2004; Bourassa, Cantoni and Hoesli 2007).
"""
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from core.features import to_xyz_km
from pipeline import sale_history as sh

COMP_COLUMNS = ["comp_log_ppsf", "comp_distance_m"]
K = 10
CANDIDATES = 80          # nearest sales looked at before the date filter
MAX_DISTANCE_M = 2000.0


def add_comps(targets: pd.DataFrame, sales: pd.DataFrame, index: pd.Series, k: int = K) -> pd.DataFrame:
    """targets: property_id, lat, lon, record_date. sales: property_id, lat, lon, zip, record_date, price_usd,
    living_sqft. Adds COMP_COLUMNS (NaN when fewer than 3 earlier sales are close enough)."""
    s = sales.dropna(subset=["lat", "lon", "price_usd", "living_sqft"])
    s = s[(s["living_sqft"] > 0) & (s["price_usd"] > 0)].reset_index(drop=True)
    s_date = pd.to_datetime(s["record_date"]).to_numpy()
    s_month = pd.to_datetime(s["record_date"]).dt.strftime("%Y-%m").to_numpy()
    s_ppsf = np.log(s["price_usd"].to_numpy(float) / s["living_sqft"].to_numpy(float))
    s_zip = s["zip"].astype(str).to_numpy()
    s_pid = s["property_id"].astype(str).to_numpy()
    s_then = sh._index_value(index, s_zip, s_month)
    tree = cKDTree(to_xyz_km(s[["lat", "lon"]].to_numpy(float)))

    t = targets.reset_index(drop=True)
    t_date = pd.to_datetime(t["record_date"]).to_numpy()
    t_month = pd.to_datetime(t["record_date"]).dt.strftime("%Y-%m").to_numpy()
    t_pid = t["property_id"].astype(str).to_numpy()
    n_cand = min(CANDIDATES, len(s))
    dist_km, idx = tree.query(to_xyz_km(t[["lat", "lon"]].to_numpy(float)), k=n_cand)
    if n_cand == 1:
        dist_km, idx = dist_km[:, None], idx[:, None]
    # Index values for each comparable at the target's month, looked up once per (zip, month) pair.
    cache = {}
    out_ppsf = np.full(len(t), np.nan)
    out_dist = np.full(len(t), np.nan)
    for i in range(len(t)):
        keep = (s_date[idx[i]] < t_date[i]) & (s_pid[idx[i]] != t_pid[i]) & (dist_km[i] * 1000 <= MAX_DISTANCE_M)
        chosen = idx[i][keep][:k]
        if len(chosen) < 3:
            continue
        now = np.empty(len(chosen))
        for j, c in enumerate(chosen):
            key = (s_zip[c], t_month[i])
            if key not in cache:
                cache[key] = index.get(key, np.nan)
            now[j] = cache[key]
        adjusted = s_ppsf[chosen] + np.log(now) - np.log(s_then[chosen])
        adjusted = adjusted[np.isfinite(adjusted)]
        if len(adjusted) < 3:
            continue
        out_ppsf[i] = float(np.median(adjusted))
        out_dist[i] = float(np.median(dist_km[i][keep][:k]) * 1000)
    out = targets.copy()
    out["comp_log_ppsf"] = out_ppsf if len(t) == len(out) else np.nan
    out["comp_distance_m"] = out_dist if len(t) == len(out) else np.nan
    return out


def comps_now(houses: pd.DataFrame, sales: pd.DataFrame, index: pd.Series, as_of: str) -> pd.DataFrame:
    """For pricing today: each house's comparables, adjusted to the month `as_of` (YYYY-MM-DD)."""
    frame = houses[["property_id", "lat", "lon"]].copy()
    frame["record_date"] = as_of
    return add_comps(frame, sales, index).set_index("property_id")[COMP_COLUMNS]
