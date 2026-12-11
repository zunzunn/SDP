# Food-101 Model Evaluation Report

## 1. Reproducible Configuration & Commands

- **Checkpoint evaluated**: `artifacts/food_model.pt` (`mobilenet_v3_small`, `224x224`, 5 demo classes)
- **Model selection discipline**: Official Food-101 `test` split (`1,250` images across the 5 classes) was kept completely untouched during training and epoch selection; `10%` (`375` images) of the training partition was held out deterministically (`--val-fraction 0.1 --seed 42`) to select the best epoch (Epoch 2: `val_acc=0.9173`).

### Training command
```bash
python -m food_recognition.train --data-root data --output artifacts/food_model.pt --epochs 5 --batch-size 32 --val-fraction 0.1 --seed 42 --classes pizza hamburger sushi spaghetti_bolognese ice_cream
```

### Evaluation command
```bash
python -m evaluation.evaluate --checkpoint artifacts/food_model.pt --dataset food101 --data-root data --output-dir evaluation --sample-count 10
```

### Data audit command
```bash
python -m evaluation.audit_data --dataset food101 --data-root data --output evaluation/data_audit.json
```

---

## 2. Overall Test Metrics

Evaluated on **1,250** official Food-101 test images (**250** per class):

| Metric | Value |
| --- | --- |
| **Top-1 Accuracy** | **94.16%** (`1,177 / 1,250`) |
| **Top-5 Accuracy** (`k = min(5, 5) = 5`) | **100.00%** *(trivial for 5 classes; included for pipeline parity with 101-class runs)* |
| **Macro Precision / Recall / F1** | `0.9426` / `0.9416` / `0.9413` |
| **Weighted Precision / Recall / F1** | `0.9426` / `0.9416` / `0.9413` |

Raw machine-readable output: [metrics.json](metrics.json).

---

## 3. Per-Class Performance

| Class ID | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `hamburger` | `0.9605` | `0.8760` | `0.9163` | 250 |
| `ice_cream` | `0.9547` | `0.9280` | `0.9412` | 250 |
| `pizza` | `0.9286` | `0.9880` | `0.9574` | 250 |
| `spaghetti_bolognese` | `0.9595` | `0.9480` | `0.9537` | 250 |
| `sushi` | `0.9098` | `0.9680` | `0.9380` | 250 |

---

## 4. Confusion Matrix

![Test Confusion Matrix](confusion_matrix.png)

Rows correspond to true labels and columns to predicted labels (`hamburger`, `ice_cream`, `pizza`, `spaghetti_bolognese`, `sushi`). Most remaining errors come from `hamburger` being predicted as `sushi` (14 cases) or `ice_cream` / `spaghetti_bolognese` (7 cases each), and `ice_cream` being predicted as `sushi` (9 cases).

---

## 5. Sample Predictions (10 Correct & 10 Incorrect)

![Sample Test Predictions](sample_predictions.png)

Full metadata for the selected samples is stored in [samples.json](samples.json).

**Qualitative observations from inspecting misclassified test samples**:
- **Dataset label noise**: Several high-confidence "errors" in Food-101 are mislabeled ground-truth test images rather than model failures—for example, `pizza/2508636.jpg` depicts a hamburger with fries (model predicted `hamburger` at 97.1%), and `spaghetti_bolognese/1866856.jpg` depicts a pizza (model predicted `pizza` at 99.8%).
- **Visual similarity & plating**: Multi-item or top-down plated dishes (such as `hamburger/3700554.jpg` or `ice_cream/1961230.jpg`) can resemble `sushi` rolls or `pizza` under close-up framing.

---

## 6. Known Limitations

1. **Closed-world demo scope**: The metrics in this folder are for the earlier 5-class checkpoint. The current demo model has a sixth class, `not_food` (see [docs/data.md](../docs/data.md) section 5), which catches most ordinary non-food photos (about 98% of faces, cars, pets and scenes) but only about 39% of other foods, so an unfamiliar food such as salad or tacos can still be labelled as one of the five. Evaluate it with `--dataset folders`; its results (88.67% on 1,500 test photos, 92.64% on the five foods) are in `SDP_Final_Report.docx` and `docs/data.md`.
2. **Single-category prediction**: The classifier outputs one top category per image and cannot detect multiple foods on the same plate.
3. **No nutritional, allergen, or ingredient claims**: Confidence scores reflect visual similarity to Food-101 categories only and must be presented as suggestions, not guarantees.
4. **Top-5 metric interpretation**: Top-5 accuracy equals `100%` by definition when `num_classes == 5`; top-5 becomes meaningful when training and evaluating across all 101 Food-101 classes.
5. **Input resolution & label noise**: Inputs are resized directly to `224x224` (without aspect-ratio preservation) and trained on Food-101's intentionally uncleaned training partition, which caps achievable accuracy without additional cleaning or regularization.
