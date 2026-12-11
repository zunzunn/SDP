"use strict";
// Run with: node --test web/
const test = require("node:test");
const assert = require("node:assert/strict");
const {
  validateFile, normalizeApiUrl, formatLabel, formatPercent, describeTop,
  describeHttpError, checkHealth, requestPrediction,
} = require("./app.js");

const MB = 1024 * 1024;
const png = (size = 1000) => ({ type: "image/png", size, name: "a.png" });

function mockFetch(handler) {
  globalThis.fetch = async (url, options) => handler(url, options);
}
const json = (status, body) => ({ ok: status < 400, status, json: async () => body });

test("validateFile accepts supported images and rejects the rest", () => {
  assert.equal(validateFile(png()), null);
  assert.equal(validateFile({ type: "image/webp", size: 10 * MB }), null);
  assert.match(validateFile(null), /Choose an image/);
  assert.match(validateFile({ type: "text/plain", size: 5 }), /not supported/);
  assert.match(validateFile({ type: "image/gif", size: 5 }), /not supported/);
  assert.match(validateFile(png(0)), /empty/);
  assert.match(validateFile(png(10 * MB + 1)), /10 MB/);
});

test("normalizeApiUrl keeps origin/path, drops trailing slashes, rejects junk", () => {
  assert.equal(normalizeApiUrl(" http://127.0.0.1:8000/ "), "http://127.0.0.1:8000");
  assert.equal(normalizeApiUrl("https://api.example.com/v1//"), "https://api.example.com/v1");
  assert.equal(normalizeApiUrl("javascript:alert(1)"), null);
  assert.equal(normalizeApiUrl("not a url"), null);
  assert.equal(normalizeApiUrl(""), null);
});

test("describeTop treats not_food as 'not one of our foods', not a guess", () => {
  assert.equal(describeTop({ class_name: "pizza", confidence: 0.91 }), "Best guess: Pizza (91.0% confidence)");
  assert.equal(
    describeTop({ class_name: "not_food", confidence: 0.995 }),
    "This doesn't look like one of our 5 foods (99.5% sure).",
  );
});

test("formatting helpers", () => {
  assert.equal(formatLabel("spaghetti_bolognese"), "Spaghetti bolognese");
  assert.equal(formatLabel("ice_cream"), "Ice cream");
  assert.equal(formatPercent(0.9123), "91.2%");
  assert.equal(formatPercent(1), "100%");
  assert.equal(formatPercent(0.00001), "0%");
  assert.equal(formatPercent(1.5), "100%");
});

test("describeHttpError prefers server detail, falls back per status", () => {
  assert.equal(describeHttpError(415, "Upload a JPEG, PNG, or WebP image"), "Upload a JPEG, PNG, or WebP image");
  assert.match(describeHttpError(503, undefined), /model is not available/);
  assert.match(describeHttpError(500, undefined), /HTTP 500/);
});

test("checkHealth maps API states", async () => {
  mockFetch(async () => json(200, { status: "ready" }));
  assert.equal(await checkHealth("http://x"), "ready");
  mockFetch(async () => json(200, { status: "model_unavailable" }));
  assert.equal(await checkHealth("http://x"), "unavailable");
  mockFetch(async () => json(500, {}));
  assert.equal(await checkHealth("http://x"), "offline");
  mockFetch(async () => { throw new TypeError("Failed to fetch"); });
  assert.equal(await checkHealth("http://x"), "offline");
});

test("requestPrediction posts multipart field 'file' and returns predictions", async () => {
  let seen;
  mockFetch(async (url, options) => {
    seen = { url, options };
    return json(200, { predictions: [{ class_name: "pizza", confidence: 0.9 }] });
  });
  const blob = new Blob(["x"], { type: "image/png" });
  const result = await requestPrediction("http://api", blob);
  assert.deepEqual(result, [{ class_name: "pizza", confidence: 0.9 }]);
  assert.equal(seen.url, "http://api/predict");
  assert.equal(seen.options.method, "POST");
  assert.ok(seen.options.body instanceof FormData);
  assert.ok(seen.options.body.has("file"));
});

test("requestPrediction surfaces API errors, network errors, and bad bodies", async () => {
  mockFetch(async () => json(415, { detail: "Upload a JPEG, PNG, or WebP image" }));
  await assert.rejects(requestPrediction("http://api", new Blob(["x"])), /Upload a JPEG/);

  mockFetch(async () => json(503, { detail: "Model checkpoint is unavailable" }));
  await assert.rejects(requestPrediction("http://api", new Blob(["x"])), /checkpoint is unavailable/);

  mockFetch(async () => { throw new TypeError("Failed to fetch"); });
  await assert.rejects(requestPrediction("http://api", new Blob(["x"])), /Could not reach the API at http:\/\/api/);

  mockFetch(async () => { const e = new Error("aborted"); e.name = "AbortError"; throw e; });
  await assert.rejects(requestPrediction("http://api", new Blob(["x"])), /took too long/);

  mockFetch(async () => json(200, { nope: true }));
  await assert.rejects(requestPrediction("http://api", new Blob(["x"])), /does not understand/);

  mockFetch(async () => ({ ok: false, status: 502, json: async () => { throw new Error("not json"); } }));
  await assert.rejects(requestPrediction("http://api", new Blob(["x"])), /HTTP 502/);
});
