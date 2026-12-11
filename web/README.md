# Web interface

A small upload page for the food classifier API. It is plain HTML, CSS and JavaScript with no build step and no dependencies.

What it does:

- Lets you pick or drag in a JPEG, PNG or WebP image (up to 10 MB), checks it in the browser, and shows a preview.
- Sends it to `POST /predict` as multipart field `file` and lists the top predictions as percentages.
- Shows the API state (`API ready`, `API running, model not loaded`, or `API unreachable`) and re-checks every 15 seconds.
- Shows "predictions are suggestions only" in the footer and warns when the top confidence is below 60%.
- Shows "This doesn't look like one of our 5 foods" when the model's top answer is `not_food` (people, cars, scenes, other foods). Other foods are only partly caught, so treat this as a helper, not a guarantee.
- Shows a specific message for each failure: wrong file type, file too large, empty file, API unreachable, model unavailable (503), timeout.

## Run it locally

You need a trained checkpoint first (see the [main README](../README.md)). Use two terminals from the repository root.

**Terminal 1: API**

```bash
source .venv/bin/activate
FOOD_MODEL_PATH=artifacts/food_model.pt uvicorn food_recognition.api:app --port 8000
```

**Terminal 2: web page**

```bash
python3 -m http.server 5173 --directory web
```

Open <http://localhost:5173>. The status badge should read **API ready**.

## API address and CORS

- The page calls `http://127.0.0.1:8000` by default. Nothing else is hard-coded.
- To use a different API, open **Connection settings** on the page and save an address (stored in this browser only), or open the page with `?api=http://host:port`.
- The browser blocks calls from a page on one origin to an API on another unless the API allows it. The API allows `http://localhost:5173` and `http://127.0.0.1:5173` by default. If you serve the page from another address, start the API with a comma-separated list:

  ```bash
  FOOD_CORS_ORIGINS=http://localhost:3000,http://192.168.1.20:5173 uvicorn food_recognition.api:app
  ```

If the badge says **API unreachable** while the API is running, the usual cause is the page origin missing from `FOOD_CORS_ORIGINS`.

## Tests

The page's logic (file validation, address handling, request and error handling) is covered by Node's built-in test runner. It needs Node 18 or newer and no `npm install`:

```bash
node --test web/app.test.js
```

## Accessibility and layout

- Every control has a label, and the file picker is the real `<input type="file">`, so it works with the keyboard (Tab, then Enter or Space) and screen readers. A skip link jumps to the form.
- Status, errors and results are announced through live regions. The preview image has alt text naming the file.
- Focus outlines are always visible. Dark mode and reduced motion are respected.
- The layout is one column and works from about 320 px wide up. Buttons are at least 44 px tall.

## Demo script (about 3 minutes)

Prepare three photos (pizza, sushi, ice cream, or any of the five trained classes), one text file renamed `notes.txt`, and know which terminal holds the API.

1. **Start.** Run both terminals as above. Show the **API ready** badge and say out loud that the model suggests one category per photo, not ingredients or allergens, and that confidence is not a guarantee.
2. **Example 1: pizza.** Choose the pizza photo. Point out the preview, then press **Identify food**. Show the loading state, the best guess, and the percentage bars for all five classes.
3. **Example 2: sushi, by drag and drop.** Drag the photo onto the drop zone and identify it.
4. **Example 3: a hard case.** Use a photo of something outside the five classes (a salad, for example). The model must still pick one of its five classes, so expect a wrong answer. If the confidence is under 60% the page shows its warning. This is the closed-world limitation from [evaluation/README.md](../evaluation/README.md).
5. **Invalid file.** Choose `notes.txt`. The page refuses it immediately with "That file type is not supported."
6. **Unavailable API.** Stop the API (Ctrl+C in terminal 1), choose a photo and press **Identify food**. The badge turns to **API unreachable** and the page explains how to fix it. Restart the API and the badge recovers within 15 seconds.

Expected accuracy for the five-class model is about 94% on the official test split, so one of the three examples may legitimately be wrong.

## Screenshots

No screenshots are committed yet. After running the demo, save them in `web/screenshots/` (for example `ready.png`, `result.png`, `error.png`, and a narrow-window `mobile.png`) and link them here.
