# Food Recognition Intelligence System

An image classifier for food photos, based on the **Food-101** dataset in the AIML-III project list. The current backend trains a MobileNetV3 classifier and exposes predictions through an HTTP API. A restaurant or menu app can use the predicted category to tag a photo; predictions are suggestions, not nutritional or ingredient analysis.

## Team and handoff

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full three-person task list, milestones, and acceptance criteria.

| Owner | Area | Status |
| --- | --- | --- |
| You | Model training, saved checkpoints, prediction API | Implemented here |
| Sparsh | Food-101 data preparation, quality checks, evaluation report | Implemented ([docs/data.md](docs/data.md), [evaluation/README.md](evaluation/README.md)) |
| Saket | Upload interface, API integration, end-to-end demo | Implemented ([web/README.md](web/README.md)) |

## Quick start

Requires Python 3.10+. Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The demo model has six classes: the five foods plus `not_food`, so it can say "this is not one of our foods" (see [docs/data.md](docs/data.md) section 5 for how that class is built).

Train on Food-101 (the first run downloads several GB). `--classes` is useful for a small demo; omit it for all 101 categories.

```bash
python -m food_recognition.train --data-root data --output artifacts/food_model.pt --epochs 5 --batch-size 32 --classes pizza hamburger sushi spaghetti_bolognese ice_cream
```

For an existing folder dataset, use `--dataset folders` with `data/train/<class>/*.jpg` and `data/test/<class>/*.jpg`. The test split is evaluated only after training. Classes are inferred from matching directory names.

Start the API after a checkpoint exists:

```bash
FOOD_MODEL_PATH=artifacts/food_model.pt uvicorn food_recognition.api:app --reload
curl -F "file=@sample.jpg" http://127.0.0.1:8000/predict
```

Open the upload page with `python3 -m http.server 5173 --directory web` (see [web/README.md](web/README.md)). The API allows browser calls from `http://localhost:5173` and `http://127.0.0.1:5173`; set `FOOD_CORS_ORIGINS` (comma-separated) to allow other origins.

`GET /health` shows whether a checkpoint is available. `POST /predict` accepts a JPEG, PNG, or WebP image of at most 10 MB and returns the top categories and probabilities. API docs are at `/docs`.

## Reproducibility

Training uses a fixed seed and saves the architecture, class names, image size, and model weights together. Pretrained ImageNet weights are enabled by default and may download on the first run. Use `--no-pretrained` for an offline run. Model files, datasets, and virtual environments are excluded from Git.
