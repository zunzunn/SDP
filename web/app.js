"use strict";

/* Food Recognition demo UI. Talks to the FastAPI backend:
 *   GET  /health   -> {"status": "ready" | "model_unavailable"}
 *   POST /predict  -> multipart field "file" -> {"predictions": [{class_name, confidence}]}
 * Errors from the API look like {"detail": "..."}.
 */

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // keep in sync with food_recognition/api.py
const SUPPORTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const DEFAULT_API_URL = "http://127.0.0.1:8000";
const LOW_CONFIDENCE = 0.6;
const REQUEST_TIMEOUT_MS = 30000;
const HEALTH_INTERVAL_MS = 15000;
const STORAGE_KEY = "food-recognition-api-url";

/* ---------- pure helpers (unit-tested under Node) ---------- */

function validateFile(file) {
  if (!file) return "Choose an image first.";
  if (!SUPPORTED_TYPES.includes(file.type)) {
    return "That file type is not supported. Upload a JPEG, PNG, or WebP image.";
  }
  if (file.size === 0) return "That file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) {
    return `That image is ${(file.size / 1024 / 1024).toFixed(1)} MB. The limit is 10 MB.`;
  }
  return null;
}

function normalizeApiUrl(value) {
  let url;
  try {
    url = new URL(String(value).trim());
  } catch {
    return null;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return null;
  return url.origin + url.pathname.replace(/\/+$/, "");
}

function formatLabel(className) {
  const text = String(className).replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const NOT_FOOD_CLASS = "not_food";

/* One line for the top prediction. "not_food" means the model thinks the photo is not
 * one of the foods it was trained on, so it must not be shown as a food guess. */
function describeTop(top) {
  const sure = formatPercent(top.confidence);
  if (top.class_name === NOT_FOOD_CLASS) {
    return `This doesn't look like one of our 5 foods (${sure} sure).`;
  }
  return `Best guess: ${formatLabel(top.class_name)} (${sure} confidence)`;
}

function formatPercent(confidence) {
  const pct = Math.max(0, Math.min(1, confidence)) * 100;
  return pct >= 99.95 ? "100%" : pct < 0.05 ? "0%" : `${pct.toFixed(1)}%`;
}

function describeHttpError(status, detail) {
  const fallback = {
    400: "The server could not read that image.",
    413: "That image is too large. The limit is 10 MB.",
    415: "That file type is not supported. Upload a JPEG, PNG, or WebP image.",
    503: "The model is not available on the server yet. Ask the backend owner to train or load a checkpoint.",
  }[status];
  if (typeof detail === "string" && detail) return detail;
  return fallback || `The server returned an unexpected error (HTTP ${status}).`;
}

/* ---------- API calls ---------- */

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function readDetail(response) {
  try {
    return (await response.json()).detail;
  } catch {
    return undefined;
  }
}

async function checkHealth(apiUrl) {
  try {
    const response = await fetchWithTimeout(`${apiUrl}/health`, {}, 5000);
    if (!response.ok) return "offline";
    const body = await response.json();
    return body.status === "ready" ? "ready" : "unavailable";
  } catch {
    return "offline";
  }
}

async function requestPrediction(apiUrl, file) {
  const form = new FormData();
  form.append("file", file);
  let response;
  try {
    response = await fetchWithTimeout(`${apiUrl}/predict`, { method: "POST", body: form }, REQUEST_TIMEOUT_MS);
  } catch (error) {
    const timedOut = error && error.name === "AbortError";
    throw new Error(timedOut
      ? "The request took too long. Try again."
      : `Could not reach the API at ${apiUrl}. Check that it is running and that its CORS settings allow this page.`);
  }
  if (!response.ok) throw new Error(describeHttpError(response.status, await readDetail(response)));
  const body = await response.json();
  if (!body || !Array.isArray(body.predictions) || body.predictions.length === 0) {
    throw new Error("The server returned a response this page does not understand.");
  }
  return body.predictions;
}

/* ---------- DOM wiring (browser only) ---------- */

function initApp() {
  const $ = (id) => document.getElementById(id);
  const els = {
    form: $("upload-form"), input: $("file-input"), dropZone: $("drop-zone"),
    fileError: $("file-error"), preview: $("preview"), caption: $("preview-caption"),
    submit: $("submit"), clear: $("clear"), spinner: $("spinner"),
    resultsCard: $("results-card"), error: $("error"), results: $("results"),
    summary: $("summary"), lowConfidence: $("low-confidence"), list: $("prediction-list"),
    health: $("health"), healthText: $("health-text"),
    apiUrl: $("api-url"), apiSave: $("api-save"),
  };

  let apiUrl = resolveInitialApiUrl();
  let selectedFile = null;
  let previewUrl = null;
  let previewImg = null;
  let busy = false;

  function resolveInitialApiUrl() {
    const fromQuery = normalizeApiUrl(new URLSearchParams(location.search).get("api") || "");
    if (fromQuery) return fromQuery;
    const stored = normalizeApiUrl(localStorage.getItem(STORAGE_KEY) || "");
    return stored || DEFAULT_API_URL;
  }

  /* health */
  const HEALTH_TEXT = {
    ready: "API ready",
    unavailable: "API running, model not loaded",
    offline: "API unreachable",
  };
  async function refreshHealth() {
    els.health.className = "badge badge-checking";
    const state = await checkHealth(apiUrl);
    els.health.className = `badge badge-${state}`;
    els.healthText.textContent = HEALTH_TEXT[state];
  }

  /* file selection */
  function showFileError(message) {
    els.fileError.textContent = message || "";
    els.fileError.hidden = !message;
  }

  function clearPreview() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (previewImg) previewImg.remove();
    previewUrl = previewImg = null;
    els.preview.hidden = true;
    els.caption.textContent = "";
  }

  function clearResults() {
    els.resultsCard.hidden = true;
    els.error.hidden = true;
    els.results.hidden = true;
    els.list.replaceChildren();
  }

  function selectFile(file) {
    clearResults();
    clearPreview();
    const problem = validateFile(file);
    showFileError(problem);
    if (problem) {
      selectedFile = null;
      els.input.value = "";
    } else {
      selectedFile = file;
      previewUrl = URL.createObjectURL(file);
      previewImg = document.createElement("img");
      previewImg.src = previewUrl;
      previewImg.alt = `Preview of the selected photo: ${file.name}`;
      els.preview.prepend(previewImg);
      els.caption.textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
      els.preview.hidden = false;
    }
    syncControls();
  }

  function syncControls() {
    els.submit.disabled = busy || !selectedFile;
    els.submit.textContent = busy ? "Identifying…" : "Identify food";
    els.clear.hidden = !selectedFile || busy;
    els.spinner.hidden = !busy;
    els.form.setAttribute("aria-busy", String(busy));
  }

  /* results */
  function renderError(message) {
    els.resultsCard.hidden = false;
    els.results.hidden = true;
    els.error.textContent = message;
    els.error.hidden = false;
  }

  function renderPredictions(predictions) {
    els.resultsCard.hidden = false;
    els.error.hidden = true;
    els.results.hidden = false;
    const sorted = [...predictions].sort((a, b) => b.confidence - a.confidence);
    const top = sorted[0];
    els.summary.textContent = describeTop(top);
    els.lowConfidence.hidden = top.class_name === NOT_FOOD_CLASS || top.confidence >= LOW_CONFIDENCE;
    els.list.replaceChildren(...sorted.map((item, index) => {
      const row = document.createElement("li");
      row.className = "prediction-row" + (index === 0 ? " top" : "");
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = formatLabel(item.class_name);
      const pct = document.createElement("span");
      pct.className = "pct";
      pct.textContent = formatPercent(item.confidence);
      const bar = document.createElement("span");
      bar.className = "bar";
      bar.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.style.width = `${Math.max(0, Math.min(1, item.confidence)) * 100}%`;
      bar.append(fill);
      row.append(name, pct, bar);
      return row;
    }));
  }

  /* events */
  els.input.addEventListener("change", () => selectFile(els.input.files[0] || null));

  ["dragenter", "dragover"].forEach((type) => els.dropZone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropZone.classList.add("is-dragging");
  }));
  ["dragleave", "drop"].forEach((type) => els.dropZone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropZone.classList.remove("is-dragging");
  }));
  els.dropZone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files[0];
    if (file) selectFile(file);
  });

  els.clear.addEventListener("click", () => {
    els.input.value = "";
    selectedFile = null;
    showFileError("");
    clearPreview();
    clearResults();
    syncControls();
    els.input.focus();
  });

  els.form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy) return;
    const problem = validateFile(selectedFile);
    if (problem) {
      showFileError(problem);
      return;
    }
    busy = true;
    clearResults();
    syncControls();
    try {
      renderPredictions(await requestPrediction(apiUrl, selectedFile));
    } catch (error) {
      renderError(error.message);
      refreshHealth();
    } finally {
      busy = false;
      syncControls();
    }
  });

  els.apiSave.addEventListener("click", () => {
    const normalized = normalizeApiUrl(els.apiUrl.value);
    if (!normalized) {
      els.apiUrl.setCustomValidity("Enter a full address such as http://127.0.0.1:8000");
      els.apiUrl.reportValidity();
      return;
    }
    els.apiUrl.setCustomValidity("");
    apiUrl = normalized;
    els.apiUrl.value = normalized;
    localStorage.setItem(STORAGE_KEY, normalized);
    refreshHealth();
  });
  els.apiUrl.addEventListener("input", () => els.apiUrl.setCustomValidity(""));

  els.apiUrl.value = apiUrl;
  syncControls();
  refreshHealth();
  setInterval(() => { if (!document.hidden && !busy) refreshHealth(); }, HEALTH_INTERVAL_MS);
}

if (typeof document !== "undefined") {
  initApp();
} else if (typeof module !== "undefined") {
  module.exports = {
    validateFile, normalizeApiUrl, formatLabel, formatPercent, describeTop,
    describeHttpError, checkHealth, requestPrediction,
  };
}
