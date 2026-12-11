# Food-101 Dataset Documentation

## 1. Source and Provenance

- **Dataset**: Food-101 (ETH Zurich Computer Vision Laboratory)
- **Homepage**: <https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/>
- **Archive URL** (used by `torchvision.datasets.Food101`): `http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz`
- **Verified MD5**: `85eeb15f3717b99a5da872d97d918f87`
- **Citation**: Bossard, Lukas, Matthieu Guillaumin, and Luc Van Gool. *"Food-101 – Mining Discriminative Components with Random Forests."* European Conference on Computer Vision (ECCV), 2014.
- **Local path**: `data/food-101/` (excluded from Git via `.gitignore`).

## 2. License and Usage Notes

- **Usage scope**: Food-101 was collected from `foodspotting.com` and released by ETH Zurich CVL for **non-commercial academic and research use**.
- **Image noise and split characteristics**:
  - Training images were intentionally left uncleaned and contain occasional label noise and intense colors.
  - Test images were manually reviewed; therefore, **the official test split remains untouched during model selection and hyperparameter tuning** (any validation split is carved solely from the training partition using `--val-fraction` and `--seed`).
  - Images have a maximum side length of 512 pixels.
- **Repository policy**: Never commit raw dataset images or tarballs to Git (`data/` is listed in `.gitignore`).
- **System scope note**: Predictions represent food category suggestions only and do not identify ingredients, allergens, nutritional values, or multiple foods in a single image.

## 3. Demo Scope & Exact Class Mapping

Per [PROJECT_PLAN.md](../PROJECT_PLAN.md), the pipeline supports all 101 Food-101 classes, while the initial 5-class restaurant automation demo uses the five categories below.

| Demo Display Label | Official Food-101 Class ID | Official `class_to_idx` | Train Images | Test Images | Notes |
| --- | --- | --- | --- | --- | --- |
| `pizza` | `pizza` | `76` | 750 | 250 | Exact match |
| `burger` | `hamburger` | `53` | 750 | 250 | Mapped from `burger` to Food-101 `hamburger` |
| `sushi` | `sushi` | `95` | 750 | 250 | Exact match |
| `pasta` | `spaghetti_bolognese` | `90` | 750 | 250 | Specific Food-101 pasta class selected |
| `ice cream` | `ice_cream` | `58` | 750 | 250 | Underscore class ID |
| **5-Class Demo Total** | **5 classes** | — | **3,750** | **1,250** | Alphabetical checkpoint class order: `hamburger`, `ice_cream`, `pizza`, `spaghetti_bolognese`, `sushi` |

## 4. Data Quality Audit Results

- **Audit script**: [evaluation/audit_data.py](../evaluation/audit_data.py)
- **Full JSON output**: [evaluation/data_audit.json](../evaluation/data_audit.json)
- **Reproducible command**:
  ```bash
  python -m evaluation.audit_data --dataset food101 --data-root data --output evaluation/data_audit.json
  ```

| Metric | Official Train Split | Official Test Split |
| --- | --- | --- |
| Total classes | 101 | 101 |
| Total images | 75,750 | 25,250 |
| Images per class (min / max) | 750 / 750 | 250 / 250 |
| Corrupt / unreadable images | 0 | 0 |
| Image modes | `RGB`: 75,747, `L` (grayscale): 3 | `RGB`: 25,250 |
| Width range (px) | 193 – 512 | 287 – 512 |
| Height range (px) | 122 – 512 | 213 – 512 |
| Train / test file overlap | 0 | 0 |

**Audit takeaways**:
- All 101 Food-101 classes (see full alphabetical list in [evaluation/data_audit.json](../evaluation/data_audit.json)) are perfectly balanced at 750 train and 250 test images per class with zero missing or corrupt JPEGs.
- 3 training images are single-channel grayscale (`L` mode); both `torchvision.datasets.Food101` (`pil_loader`) and `food_recognition.model.predict` (`image.convert("RGB")`) convert inputs to 3-channel RGB before normalization.

## 5. The `not_food` class (6-class demo model)

A model trained only on the five foods must pick one of them for *any* photo (a portrait can come back as "ice cream, 99.5%"). To let the demo say "this is not one of our 5 foods", a sixth class `not_food` was added, with 750 train and 250 test photos like every other class.

| Half | Train | Test | Source |
| --- | ---: | ---: | --- |
| Other foods | 375 | 125 | Random photos of the other 96 Food-101 classes, taken from the Food-101 train shards (train) and the official test/validation shards (test). Seeded (`42`). |
| Non-food photos | 375 | 125 | 100 faces ([`nielsr/CelebA-faces`](https://huggingface.co/datasets/nielsr/CelebA-faces)), 100 cars ([`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars)), 100 pets ([`visual-layer/oxford-iiit-pet-vl-enriched`](https://huggingface.co/datasets/visual-layer/oxford-iiit-pet-vl-enriched)), 200 scenes ([`tanganke/sun397`](https://huggingface.co/datasets/tanganke/sun397), with restaurant/kitchen/bakery-type scenes removed). |

- Build with `python scripts/build_not_food.py other` (needs `data/hf/` and `pyarrow`) and `python scripts/build_not_food.py photos` (downloads ~500 images). The images are not committed (`data/` is ignored). The first three datasets are used for research/education only; check each dataset page before any other use.
- The five foods keep their official Food-101 train/test split; `not_food` photos never appear in their folders.
- Train with `python -m food_recognition.train --dataset folders --data-root data --output artifacts/food_model.pt --epochs 5 --val-fraction 0.1 --seed 42` (no `--classes`, so all six folders are used). Class order is alphabetical: `hamburger, ice_cream, not_food, pizza, spaghetti_bolognese, sushi`.
- Evaluate with `--dataset folders`. `python -m evaluation.evaluate --dataset food101` will refuse a 6-class checkpoint because Food-101 has no `not_food` class.
- Results on the 1,500 test photos: **88.67% overall** (the five foods alone: 92.64% correct, 3.36% wrongly called `not_food`, 4.00% confused with another food). Of the non-food test photos, faces, cars and scenes were rejected 100% of the time and pets 90%; of the *other foods*, only 39% were rejected, because they genuinely look like food (hot dogs, lasagne, etc. are easily mistaken for hamburger or pasta).
- The earlier 5-class checkpoint (95.52% on its 1,250 test photos) is kept locally as `artifacts/food_model_5class.pt`.
