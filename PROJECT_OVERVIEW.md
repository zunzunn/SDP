# Food Recognition Project — Simple Overview

## What is this project?

This project looks at a photo and suggests what food it shows. A user uploads an image on a web page, and a trained image classifier returns a ranked list of food names with scores. It is intended as a small restaurant or menu automation demo: for example, it could help suggest a tag for a menu photo.

The current saved model recognizes **five foods**: hamburger, ice cream, pizza, spaghetti bolognese, and sushi. The training code can also be used for all 101 categories in the Food-101 dataset, but the current demo model has only five outputs.

## Problem statement

Tagging many food photos by hand takes time and can produce inconsistent labels. We want a system that can suggest a food category from a single image, show how confident the model is, and make the suggestion easy to review. Photos vary in lighting, angle, background, and presentation, so the system must be evaluated on images it did not train on.

## How the system works

```text
Food-101 labeled images
        │
        ▼
Training script ──► MobileNetV3 model ──► saved checkpoint
                                           │
User photo ──► Web upload page ──► FastAPI prediction API
                                           │
                                           ▼
                              image checks + preprocessing
                                           │
                                           ▼
                                saved model predicts
                                           │
                                           ▼
                            ranked categories and scores
                                           │
                                           ▼
                                results on web page
```

### Main parts

| Part | What it does | Where it lives |
| --- | --- | --- |
| Dataset | Supplies labeled food photos for training and testing | `data/` (downloaded locally; excluded from Git), `docs/data.md` |
| Training | Loads images, trains the model, and saves a checkpoint | `food_recognition/train.py` |
| Model | Defines MobileNetV3, image preparation, checkpoint loading, and predictions | `food_recognition/model.py` |
| API | Receives uploads and returns predictions as JSON | `food_recognition/api.py` |
| Web page | Lets a user choose or drag in a photo and view results | `web/` |
| Evaluation | Audits the data and reports accuracy and common mistakes | `evaluation/` |
| Security experiments | Tests image attacks, simple defenses, and model-file integrity | `security/` |
| Tests | Checks backend, evaluation, security, and web behavior | `tests/`, `web/app.test.js` |

## Data and training, in plain terms

Food-101 contains 101 food categories, with 750 training photos and 250 test photos per category. The five-category demo uses 3,750 training photos and 1,250 test photos. The data audit found no unreadable images and no overlap between the official training and test files.

The model is **MobileNetV3 Small**, a compact image recognition network. Training starts with general image knowledge from ImageNet and adapts it to these food categories. Images are resized to 224 × 224 pixels and normalized. Training uses a fixed random seed. For the reported run, 10% of the training photos were held out to choose the best epoch; the official test photos were used afterward to measure performance. The checkpoint stores both the learned weights and the exact class order.

The five model outputs use the Food-101 names `hamburger`, `ice_cream`, `pizza`, `spaghetti_bolognese`, and `sushi`. The more familiar words “burger” and “pasta” in a demo refer specifically to `hamburger` and `spaghetti_bolognese`.

## What happens when someone uploads a photo?

1. The web page previews the image and checks its type and size.
2. It sends the image to `POST /predict` as a multipart upload named `file`.
3. The API accepts JPEG, PNG, or WebP files up to 10 MB and checks that the image can be opened.
4. The model converts the photo to RGB, resizes and normalizes it, and calculates scores for the five known categories.
5. The API returns the categories in score order; the page displays them as percentages.

`GET /health` reports whether the model checkpoint can be loaded. The API returns a clear error when the model is unavailable or an upload is invalid. If a trusted SHA-256 hash file exists next to the checkpoint, the API also checks that the model file has not changed.

## Current results

The reported five-category model got **94.16% top-1 accuracy** on the 1,250 official test photos: 1,177 correct and 73 incorrect. “Top-1” means the first suggestion matched the test label. The report also includes per-category precision, recall, a confusion matrix, and example successes and mistakes in `evaluation/README.md`.

The reported top-5 accuracy is 100%, but that is automatic when there are exactly five possible categories, so it does not add useful evidence for this demo.

The `security/` folder contains a separate robustness experiment. It shows that deliberately altered images can cause many wrong predictions. Simple blurring and additional training on altered images were tested, but they do not fully solve that issue. These results are separate from the main evaluation above.

## Important limitations

- **Only five known foods:** the current model always picks one of them, even for salad, tacos, a non-food photo, or another unsupported image. A high score is not proof that the food is actually one of the five.
- **One category per image:** it cannot separately identify several foods on one plate.
- **No nutrition or safety analysis:** it cannot determine ingredients, allergens, calories, or whether food is safe to eat.
- **Real photos may differ from the test set:** lighting, camera quality, unusual plating, and backgrounds can reduce accuracy.
- **Some labels are imperfect:** the evaluation report documents a few apparently mislabeled test images.

## How we can improve it

1. Add an “unknown or unsupported” response and test it with foods and non-food images outside the five categories. A score threshold alone must be checked carefully because the model can be confidently wrong.
2. Train and evaluate a model with more Food-101 categories if the intended product needs broader coverage.
3. Test with photos from the actual restaurant or users, review the mistakes, and improve the dataset and preprocessing based on those findings.
4. If the product needs multiple foods in one image, use an object detection or segmentation approach rather than this single-label classifier.

## Run the local demo

From the repository root, with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
FOOD_MODEL_PATH=artifacts/food_model.pt uvicorn food_recognition.api:app --port 8000
```

In another terminal:

```bash
python3 -m http.server 5173 --directory web
```

Open `http://localhost:5173`, upload a supported image, and select **Identify food**. The checkpoint is available locally at `artifacts/food_model.pt` but is excluded from Git. To retrain or reproduce the evaluation, use the exact commands in `evaluation/README.md`.

## Further reading

- `README.md` — quick start and overall repository introduction
- `PROJECT_PLAN.md` — original goals, responsibilities, and API contract
- `docs/data.md` — dataset source, class mapping, and data audit
- `evaluation/README.md` — training settings, test results, and mistakes
- `web/README.md` — interface behavior and demo instructions
