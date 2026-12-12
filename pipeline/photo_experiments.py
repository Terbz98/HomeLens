"""Two tries at making the Seattle photo help more. Not used by the app.

Usage:
    python -m pipeline.photo_experiments fetch     # up to 5 Mapillary photos per house that has a photo (long)
    python -m pipeline.photo_experiments run       # score both ideas, write the report

1. Several photos per house: the photo numbers (ResNet18) of up to 5 photos of the house are averaged,
   then the same PCA + ridge model as pipeline.train learns what the sale model missed.
2. Retrained image network: ResNet18's last block and a new output are retrained on the photos to
   predict what the house-record model missed. The epoch is chosen on the validation sales.

Both are scored on the same test sales as the served models, with the same sale models underneath,
and compared row by row with resampling (pipeline.train.compare_errors).

Writes reports/photo_experiments.json and docs/photo_experiments.md.
"""
import copy
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from core.imagery.base import MAX_MATCH_DISTANCE_M, pick_best_image
from core.paths import DATA_DIR, IMAGES_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT
from pipeline import train
from pipeline.embed_images import embed_files

PHOTOS_PER_HOUSE = 5
MULTI_LOG = PROCESSED_DIR / "image_multi_log.csv"
MULTI_EMBEDDINGS = PROCESSED_DIR / "image_embeddings_multi_resnet18.npz"
LOG_COLUMNS = ["property_id", "rank", "image_ref", "image_creator", "image_captured_at", "image_distance_m",
               "view_angle_diff_deg", "file", "status"]
# Two learning-rate settings for the retrained network: (last block, new output).
RETRAIN_SETTINGS = {"larger steps": (1e-4, 1e-3), "smaller steps": (1e-5, 1e-4)}
RETRAIN_EPOCHS = 6


# ------------------------------------------------------------------ fetch

def top_images(images: List, lat: float, lon: float, k: int = PHOTOS_PER_HOUSE) -> List:
    """The k best photos of the house by the same rule as pick_best_image, panoramas left out."""
    left = [img for img in images if not img.is_pano]
    chosen = []
    while len(chosen) < k:
        best = pick_best_image(left, lat, lon)
        if best is None:
            break
        chosen.append(best)
        left = [img for img in left if img.image_id != best.image_id]
    return chosen


def fetch() -> int:
    from dotenv import load_dotenv
    from core.imagery import ImageryError, get_provider
    load_dotenv(ROOT / ".env")
    provider = get_provider(os.environ.get("MAPILLARY_TOKEN", ""))
    if not provider.configured:
        print("MAPILLARY_TOKEN is empty. Put your Mapillary client token in the .env file first.")
        return 1
    houses = pd.read_csv(PROCESSED_DIR / "image_matches.csv", dtype=str).drop_duplicates("property_id")
    done = set(pd.read_csv(MULTI_LOG, dtype=str)["property_id"]) if MULTI_LOG.exists() else set()
    todo = [r for r in houses.itertuples() if r.property_id not in done]
    image_dir = IMAGES_DIR / "mapillary"
    print("%d houses to search" % len(todo))

    def one(r) -> List[Dict]:
        try:
            found = top_images(provider.search(float(r.lat), float(r.lon), MAX_MATCH_DISTANCE_M), float(r.lat), float(r.lon))
            rows = []
            for rank, img in enumerate(found):
                path = image_dir / ("%s.jpg" % img.image_id)
                if not path.exists():
                    path.write_bytes(provider.download(img))
                rows.append({"property_id": r.property_id, "rank": rank, "image_ref": img.image_id,
                             "image_creator": img.creator or "", "image_captured_at": img.captured_at or "",
                             "image_distance_m": img.distance_m, "view_angle_diff_deg": img.view_angle_diff_deg,
                             "file": "mapillary/%s.jpg" % img.image_id, "status": "found"})
            return rows or [{"property_id": r.property_id, "status": "no_photo"}]
        except ImageryError:
            return []          # not logged, so the next run retries it

    new_file = not MULTI_LOG.exists()
    with open(MULTI_LOG, "a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=4) as pool:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        for i, rows in enumerate(pool.map(one, todo), start=1):
            writer.writerows(rows)
            if i % 200 == 0:
                f.flush()
                print("  %d / %d searched" % (i, len(todo)))
    log = pd.read_csv(MULTI_LOG, dtype=str)
    print("photos per house:", log[log["status"] == "found"].groupby("property_id").size().value_counts().sort_index().to_dict())
    return 0


# ------------------------------------------------------------------ shared

def sale_model_predictions(bundle: Dict) -> pd.DataFrame:
    """The sale model's estimate for every sale: out-of-fold on train + val, fit on train + val for the rest."""
    ev = bundle["_eval"]
    df, X, y, masks, make = ev["df"], ev["X"], ev["y"], ev["masks"], ev["make"]
    fit = masks["train"] | masks["val"]
    groups = df["property_id"].astype(str).to_numpy()
    base = np.zeros(len(y))
    idx = np.where(fit)[0]
    base[idx] = train.out_of_fold_location(make, X[idx], y[idx], groups[idx])
    base[~fit] = make().fit(X[fit], y[fit]).predict(X[~fit])
    split = np.select([masks[n] for n in train.SPLIT_NAMES], list(train.SPLIT_NAMES), "")
    return pd.DataFrame({"property_id": groups, "split": split, "y": y, "base": base})


def one_photo_per_house():
    """Today's single photo per house (same rule as train.match_images): {property_id: photo id}, {property_id: file}."""
    m = pd.read_csv(PROCESSED_DIR / "image_matches.csv", dtype=str)
    m["image_distance_m"] = m["image_distance_m"].astype(float)
    m = m.sort_values("image_distance_m").drop_duplicates("image_ref").drop_duplicates("property_id")
    return dict(zip(m["property_id"], m["image_ref"])), dict(zip(m["property_id"], m["file"]))


def errors_summary(y, pred) -> Dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {"mae": round(float(np.mean(np.abs(pred - y))), 2),
            "median_percent_error": round(float(100 * np.median(np.abs(pred - y) / y)), 2)}


# ------------------------------------------------------------------ idea 1: several photos

def photo_tables() -> Dict[str, Dict[str, np.ndarray]]:
    """property_id -> photo numbers, for one photo (today) and for the average of up to 5."""
    log = pd.read_csv(MULTI_LOG, dtype=str)
    log = log[log["status"] == "found"]
    embed_files({r.image_ref: DATA_DIR / "images" / r.file for r in log.itertuples()}, MULTI_EMBEDDINGS, "resnet18")
    npz = np.load(MULTI_EMBEDDINGS)
    pos = {r: i for i, r in enumerate(npz["image_ref"].astype(str))}
    emb = npz["embedding"].astype(np.float64)
    log = log[log["image_ref"].isin(pos)]
    average = {p: emb[[pos[r] for r in g["image_ref"]]].mean(axis=0) for p, g in log.groupby("property_id")}
    single = np.load(PROCESSED_DIR / "image_embeddings.npz")
    spos = {r: i for i, r in enumerate(single["image_ref"].astype(str))}
    refs, _ = one_photo_per_house()
    one = {p: single["embedding"][spos[r]].astype(np.float64) for p, r in refs.items() if r in spos}
    return {"one photo": one, "average of up to 5 photos": average}


def photo_on_top(table: Dict[str, np.ndarray], fit: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """PCA + ridge on what the sale model missed, settings chosen by grouped cross-validation (as pipeline.train)."""
    E_fit = np.stack([table[p] for p in fit["property_id"]])
    E_test = np.stack([table[p] for p in test["property_id"]])
    y_fit, b_fit = fit["y"].to_numpy(), fit["base"].to_numpy()
    resid = np.log(y_fit) - np.log(b_fit)
    groups = fit["property_id"].to_numpy()
    scores = {}
    for name, make in train.image_candidates().items():
        errs = []
        for a, c in GroupKFold(n_splits=5).split(E_fit, resid, groups):
            errs.append(np.mean(np.abs(b_fit[c] * np.exp(make().fit(E_fit[a], resid[a]).predict(E_fit[c])) - y_fit[c])))
        scores[name] = float(np.mean(errs))
    chosen = min(scores, key=scores.get)
    return test["base"].to_numpy() * np.exp(train.image_candidates()[chosen]().fit(E_fit, resid).predict(E_test))


def several_photos(base: pd.DataFrame, tables: Dict) -> Dict:
    rows = base[base["property_id"].isin(tables["one photo"]) & base["property_id"].isin(tables["average of up to 5 photos"])]
    fit, test = rows[rows["split"].isin(["train", "val"])], rows[rows["split"] == "test"]
    y = test["y"].to_numpy()
    preds = {name: photo_on_top(table, fit, test) for name, table in tables.items()}
    log = pd.read_csv(MULTI_LOG, dtype=str)
    counts = log[log["status"] == "found"].groupby("property_id").size()
    return {
        "fit_sales": int(len(fit)), "test_sales": int(len(test)),
        "test_houses_with_5_photos_share": round(float((test["property_id"].map(counts) == 5).mean()), 4),
        "no_photo": errors_summary(y, test["base"]),
        "one_photo": errors_summary(y, preds["one photo"]),
        "average_of_up_to_5_photos": errors_summary(y, preds["average of up to 5 photos"]),
        "five_photos_vs_no_photo": train.compare_errors(y, test["base"], preds["average of up to 5 photos"]),
        "five_photos_vs_one_photo": train.compare_errors(y, preds["one photo"], preds["average of up to 5 photos"]),
    }


# ------------------------------------------------------------------ idea 2: retrained network

def retrained_network(base: pd.DataFrame, lr_block: float, lr_head: float) -> Dict:
    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision import transforms as T
    from torchvision.models import ResNet18_Weights, resnet18

    torch.manual_seed(train.SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    _, files = one_photo_per_house()
    b = base.assign(file=base["property_id"].map(files)).dropna(subset=["file"])
    b = b.assign(resid=np.clip(np.log(b["y"]) - np.log(b["base"]), -1, 1))
    weights = ResNet18_Weights.IMAGENET1K_V1
    norm = T.Normalize(weights.transforms().mean, weights.transforms().std)
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])

    class Photos(torch.utils.data.Dataset):
        def __init__(self, d, tf):
            self.files, self.targets, self.tf = list(d["file"]), list(d["resid"]), tf

        def __len__(self):
            return len(self.files)

        def __getitem__(self, i):
            image = Image.open(DATA_DIR / "images" / self.files[i]).convert("RGB")
            return self.tf(image), torch.tensor(self.targets[i], dtype=torch.float32)

    def loader(d, tf, shuffle):
        return torch.utils.data.DataLoader(Photos(d, tf), batch_size=32, shuffle=shuffle)

    net = resnet18(weights=weights)
    net.fc = nn.Linear(512, 1)
    nn.init.zeros_(net.fc.weight)          # starts out predicting "no change" to the sale model
    nn.init.zeros_(net.fc.bias)
    for name, p in net.named_parameters():
        p.requires_grad = name.startswith(("layer4", "fc"))
    net.to(device)
    opt = torch.optim.AdamW([{"params": net.layer4.parameters(), "lr": lr_block},
                             {"params": net.fc.parameters(), "lr": lr_head}], weight_decay=5e-2)

    def predict(d):
        net.eval()
        with torch.no_grad():
            return np.concatenate([net(x.to(device)).squeeze(1).cpu().numpy() for x, _ in loader(d, eval_tf, False)])

    def mae(d, r):
        return float(np.mean(np.abs(d["base"].to_numpy() * np.exp(r) - d["y"].to_numpy())))

    tr, va, te = b[b["split"] == "train"], b[b["split"] == "val"], b[b["split"] == "test"]
    val = [round(mae(va, 0), 2)]
    best_state, best_epoch = copy.deepcopy(net.state_dict()), 0
    for epoch in range(1, RETRAIN_EPOCHS + 1):
        net.train()
        for m in net.modules():           # frozen layers keep their batch statistics
            if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                m.eval()
        for x, t in loader(tr, train_tf, True):
            opt.zero_grad()
            nn.functional.smooth_l1_loss(net(x.to(device)).squeeze(1), t.to(device), beta=0.1).backward()
            opt.step()
        val.append(round(mae(va, predict(va)), 2))
        print("    epoch %d: validation MAE $%s" % (epoch, format(round(val[-1]), ",")))
        if val[-1] < min(val[:-1]):
            best_state, best_epoch = copy.deepcopy(net.state_dict()), epoch
    net.load_state_dict(best_state)
    y = te["y"].to_numpy()
    with_photo = te["base"].to_numpy() * np.exp(predict(te))
    return {"learning_rates": [lr_block, lr_head], "train_sales": int(len(tr)), "test_sales": int(len(te)),
            "validation_mae_by_epoch": val, "chosen_epoch": best_epoch,
            "no_photo": errors_summary(y, te["base"]), "with_photo": errors_summary(y, with_photo),
            "comparison": train.compare_errors(y, te["base"], with_photo)}


# ------------------------------------------------------------------ report

def render(report: Dict) -> str:
    def money(v):
        return "${:,.0f}".format(v)

    def errs(e):
        return "%s (%.1f%%)" % (money(e["mae"]), e["median_percent_error"])

    def change(v):
        return "%s lower" % money(v) if v >= 0 else "%s higher" % money(-v)

    def cmp(c):
        lo, hi = c["range_95_usd"]
        if lo == hi == 0:
            return "photo not used"
        return "%s (95%% range: %s to %s): %s" % (change(c["mae_lowered_by_usd"]), change(lo), change(hi), c["verdict"])

    lines = ["# Photo experiments: several photos per house, and a retrained image network", "",
             "Built by `python -m pipeline.photo_experiments run`. Not used by the app. Seattle only, on the same test",
             "sales as the served models. Each cell is the average error, with the typical miss (median percent error)",
             "in brackets.", "",
             "## 1. Several photos per house", "",
             "Up to %d Mapillary photos per house (best first by distance and pointing, panoramas left out). Their"
             % PHOTOS_PER_HOUSE,
             "ResNet18 numbers are averaged, then the same PCA and ridge model as the served photo model learns what",
             "the sale model missed. Only houses with both a single photo and the extra photos are used.", "",
             "| Photo added to | Test sales | No photo | One photo | Average of up to 5 photos |",
             "|---|---:|---:|---:|---:|"]
    for name, r in report["several_photos"].items():
        lines.append("| %s | %d | %s | %s | %s |" % (name, r["test_sales"], errs(r["no_photo"]), errs(r["one_photo"]),
                                                    errs(r["average_of_up_to_5_photos"])))
    lines.append("")
    for name, r in report["several_photos"].items():
        lines.append("- %s, 5 photos against no photo: %s." % (name, cmp(r["five_photos_vs_no_photo"])))
        lines.append("- %s, 5 photos against one photo: %s." % (name, cmp(r["five_photos_vs_one_photo"])))
    share = next(iter(report["several_photos"].values()))["test_houses_with_5_photos_share"]
    lines += ["", "%.0f%% of the test houses had all 5 photos." % (100 * share), "",
              "## 2. Retrained image network", "",
              "ResNet18's last block and a new output were retrained on the training photos to predict what the",
              "house-record model missed (the earlier layers stay as trained on ImageNet). The epoch was chosen on the",
              "validation sales; epoch 0 means the photo is not used.", "",
              "| Setting | Validation error, epoch 0 to %d | Chosen epoch | Test: no photo | Test: with photo | Result |"
              % RETRAIN_EPOCHS, "|---|---|---:|---:|---:|---|"]
    for name, r in report["retrained_network"].items():
        lines.append("| %s | %s | %d | %s | %s | %s |" % (
            name, ", ".join(money(v) for v in r["validation_mae_by_epoch"]), r["chosen_epoch"], errs(r["no_photo"]),
            errs(r["with_photo"]), cmp(r["comparison"])))
    lines += ["", "## What it means", "",
              "On top of the house record, neither idea gives a measurable gain, so the app is unchanged. Averaging",
              "several photos does better than one photo, and it is the only version that helps the location-only",
              "model by more than chance. A plausible reading (not tested): most Mapillary photos are taken from a car",
              "looking along the street, so the house is small and often hidden by trees or parked cars, and the photos",
              "say more about the street than the house. This matches Law, Paige and Russell (\"Take a Look Around\"), who found that street images help",
              "house prices through the look of the neighbourhood (arXiv 1807.07155).", ""]
    return "\n".join(lines)


def run() -> int:
    inputs = train.load_inputs(False)
    print("Training the location-only sale model")
    location_bundle, _ = train.train_sale_model(inputs["sales"], inputs["history"])
    print("Training the house-record sale model")
    house_sales, columns, older, _ = train.house_training_inputs(inputs, False)
    house_bundle, _ = train.train_sale_model(house_sales, inputs["history"], columns, extra_train=older)
    bases = {"House-record model (what the app uses)": sale_model_predictions(house_bundle),
             "Location-only model": sale_model_predictions(location_bundle)}
    tables = photo_tables()
    report = {"several_photos": {}, "retrained_network": {}}
    for name, base in bases.items():
        print("Several photos on top of: %s" % name)
        report["several_photos"][name] = several_photos(base, tables)
    house_base = bases["House-record model (what the app uses)"]
    for name, (lr_block, lr_head) in RETRAIN_SETTINGS.items():
        print("Retrained network, %s" % name)
        report["retrained_network"][name] = retrained_network(house_base, lr_block, lr_head)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "photo_experiments.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ROOT / "docs" / "photo_experiments.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("fetch", "run"):
        print(__doc__)
        return 1
    return fetch() if sys.argv[1] == "fetch" else run()


if __name__ == "__main__":
    sys.exit(main())
