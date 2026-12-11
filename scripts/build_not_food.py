"""Build the `not_food` class (750 train / 250 test photos) for the folder dataset in data/.

    python scripts/build_not_food.py other   # 375 train + 125 test photos of the OTHER 96 Food-101 classes
    python scripts/build_not_food.py photos  # 375 train + 125 test non-food photos (people, cars, pets, scenes)

`other` needs the Food-101 parquet shards in data/hf/ (Hugging Face `ethz/food101`; "validation" = the
official test split). Test photos only come from test/validation shards, so the official test split of the
five demo foods is never touched. `photos` downloads individual images through the Hugging Face rows API
from four public datasets (see docs/data.md); no large downloads are needed. Both steps are seeded.
Requires pyarrow for `other` (pip install pyarrow); it is not needed to run the app.
"""
import io
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data"
FIVE = {"hamburger", "ice_cream", "pizza", "spaghetti_bolognese", "sushi"}
SEED = 42
N_TRAIN, N_TEST = 375, 125  # per half of the not_food class

# ---------------------------------------------------------------- other foods
def other_foods():
    import pyarrow.parquet as pq

    hf = ROOT / "hf"
    for split, shards, n in (("train", sorted(hf.glob("train-*.parquet")), N_TRAIN),
                             ("test", sorted(hf.glob("validation-*.parquet")), N_TEST)):
        candidates = []  # (shard index, row)
        for si, f in enumerate(shards):
            meta = json.loads(pq.ParquetFile(f).schema_arrow.metadata[b"huggingface"])
            names = meta["info"]["features"]["label"]["names"]
            labels = pq.read_table(f, columns=["label"]).column("label").to_pylist()
            candidates += [(si, r) for r, lab in enumerate(labels) if names[lab] not in FIVE]
        chosen = random.Random(SEED).sample(candidates, n)
        out = ROOT / split / "not_food"
        out.mkdir(parents=True, exist_ok=True)
        for si, f in enumerate(shards):
            rows = sorted(r for s, r in chosen if s == si)
            if rows:
                table = pq.read_table(f, columns=["image"]).take(rows)
                for r, img in zip(rows, table.column("image").to_pylist()):
                    (out / f"other_food_{si}_{r}.jpg").write_bytes(img["bytes"])
        print(split, "other foods:", n)


# ---------------------------------------------------------------- non-food photos
PLAN = [  # Hugging Face dataset, number of photos
    ("nielsr/CelebA-faces", 100),
    ("tanganke/stanford_cars", 100),
    ("visual-layer/oxford-iiit-pet-vl-enriched", 100),
    ("tanganke/sun397", 200),
]
# SUN397 scene names that could show food or eating places are skipped
FOODISH = ("pizzeria", "restaurant", "kitchen", "bakery", "cafeteria", "food", "diner", "pub", "ice_cream", "coffee",
           "dining", "market", "buffet", "delicatessen", "candy", "banquet", "bistro", "bar", "supermarket", "sushi")
API = "https://datasets-server.huggingface.co"


def _retry(fn, tries):
    for t in range(tries):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001
            last = error
            time.sleep(2 * (t + 1))
    raise last


def _json(url):
    return _retry(lambda: json.load(urllib.request.urlopen(url, timeout=90)), 10)


def _rows(dataset, config, split, offset):
    return _json(f"{API}/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length=100")


def _collect(dataset, count, rng):
    split = _json(f"{API}/splits?dataset={dataset}")["splits"][0]
    first = _rows(dataset, split["config"], split["split"], 0)
    total, label_names, label_key = first["num_rows_total"], None, None
    for feature in first["features"]:
        if feature["type"].get("_type") == "ClassLabel":
            label_names, label_key = feature["type"]["names"], feature["name"]
    pages = 4 if dataset.endswith("sun397") else 2
    urls = []
    for offset in rng.sample(range(0, total - 100, 100), pages):
        for item in _rows(dataset, split["config"], split["split"], offset)["rows"]:
            row = item["row"]
            if dataset.endswith("sun397") and any(w in label_names[row[label_key]].lower() for w in FOODISH):
                continue
            urls.append(row["image"]["src"])
    rng.shuffle(urls)
    return urls[:count]


def non_food_photos():
    from PIL import Image

    rng = random.Random(SEED)
    jobs = []
    for dataset, count in PLAN:
        tag = dataset.split("/")[-1].replace("-", "_")
        jobs += [(f"{tag}_{i}", url) for i, url in enumerate(_collect(dataset, count, rng))]
        print(dataset, "listed", flush=True)
    rng.shuffle(jobs)
    splits = ["test"] * N_TEST + ["train"] * (len(jobs) - N_TEST)

    def save(item):
        (name, url), split = item
        out = ROOT / split / "not_food"
        out.mkdir(parents=True, exist_ok=True)
        if not (out / f"{name}.jpg").exists():
            data = _retry(lambda: urllib.request.urlopen(url, timeout=90).read(), 6)
            Image.open(io.BytesIO(data)).convert("RGB").save(out / f"{name}.jpg", quality=92)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(save, zip(jobs, splits)))
    print("non-food photos saved:", len(jobs))


if __name__ == "__main__":
    {"other": other_foods, "photos": non_food_photos}[sys.argv[1]]()
