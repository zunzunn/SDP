# Project plan: food recognition

## Goal and scope

Build an image-based food category classifier using Food-101, with a simple upload interface suitable for a restaurant automation demo. The initial demo can use pizza, hamburger, sushi, spaghetti bolognese, and ice cream; the pipeline supports all 101 Food-101 classes. A prediction should include a category and confidence score. It should not claim to identify ingredients, allergens, calories, or multiple foods in one image.

## Work split

### You — model and API (implemented)

- Set up the Python package, dependencies, and reproducible training command.
- Load Food-101 or class-organized folders and preserve the official train/test split.
- Train a transfer-learning image classifier, save model weights and exact class order.
- Provide image preprocessing and top-k prediction logic.
- Expose `/health` and `/predict` with input type and size validation.
- Add automated tests for checkpoint round-tripping and API behavior.
- After Sparsh supplies the final data audit, run the agreed experiment and record its settings and checkpoint path.

### Sparsh — data and evaluation (implemented)

- Obtain Food-101 from its public source via the training command or torchvision; do not commit images to Git.
- Confirm class names, official split sizes, corrupt-image count, and per-class counts. Document the download source and license/usage notes in `docs/data.md`.
- Decide with the team whether the demo uses five classes or all 101, and record the exact Food-101 class IDs. The display label `burger` maps to Food-101 `hamburger`; `pasta` needs a specific class such as `spaghetti_bolognese`.
- Keep the official test set untouched during model selection. If tuning, split only the training partition into train/validation with a fixed seed.
- Evaluate the final checkpoint on the untouched test set: top-1 accuracy, top-5 accuracy, per-class precision/recall/F1, confusion matrix, and at least ten correctly/incorrectly classified sample images.
- Put the evaluation script, metrics, confusion matrix, and a short limitations section in `evaluation/`; report the exact checkpoint and command used. Never commit the full dataset.
- Acceptance: someone else can reproduce the evaluation from the documented command and obtain comparable numbers. *(Verified: see [docs/data.md](docs/data.md) and [evaluation/README.md](evaluation/README.md).)*

### Saket — interface and integration (implemented)

- Create a small, responsive upload page in `web/` with image preview, submit action, loading state, and clear error messages.
- Call `POST /predict` as multipart form data with field name `file`, show the top predictions as percentages, and display the chosen image.
- Show the API health state and explain that the model suggests a single food category; do not present confidence as a guarantee.
- Include accessible labels, keyboard operation, meaningful alt text, and a mobile layout.
- Add a README with local run instructions and a short end-to-end demo script/screenshots.
- Coordinate the local API URL/CORS configuration with the backend owner; do not hard-code a production origin.
- Acceptance: a new teammate can launch API + web app, upload a supported image, see predictions, and understand errors for invalid files or an unavailable model.

## Integration order

1. Agree on the five demo Food-101 class IDs and record them in `docs/data.md`.
2. Sparsh audits data while you train a baseline and Saket builds against the API response below.
3. Freeze a checkpoint, evaluate it on the official test split, then connect the interface.
4. Rehearse three live examples and one invalid-file case. Capture the final metrics and limitations for the presentation.

## API contract

`POST /predict`, multipart field `file`, returns:

```json
{"predictions": [{"class_name": "pizza", "confidence": 0.91}]}
```

The list is sorted by descending confidence, up to five categories. Errors return `{"detail": "..."}` with an appropriate HTTP status. `GET /health` returns `{"status":"ready"}` or `{"status":"model_unavailable"}`.
