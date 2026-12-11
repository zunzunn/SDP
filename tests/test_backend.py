import io

from fastapi.testclient import TestClient
from PIL import Image

from food_recognition.api import app, get_model
from food_recognition.model import load_checkpoint, make_model, predict, save_checkpoint


def test_checkpoint_and_prediction(tmp_path):
    path = tmp_path / "model.pt"
    save_checkpoint(path, make_model(2), ["pizza", "sushi"])
    model, classes = load_checkpoint(path)
    results = predict(model, classes, Image.new("RGB", (20, 20), "red"))
    assert {item["class_name"] for item in results} == set(classes)
    assert abs(sum(item["confidence"] for item in results) - 1) < 1e-5


def test_cors_allows_local_web_ui_only():
    client = TestClient(app)
    allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    other = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    preflight = client.options("/predict", headers={
        "Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST"})
    assert preflight.status_code == 200


def test_api_validates_and_predicts(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    save_checkpoint(path, make_model(2), ["pizza", "sushi"])
    monkeypatch.setenv("FOOD_MODEL_PATH", str(path))
    get_model.cache_clear()
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ready"}
    assert client.post("/predict", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/predict", files={"file": ("x.png", b"bad", "image/png")}).status_code == 400
    image = io.BytesIO()
    Image.new("RGB", (20, 20), "red").save(image, format="PNG")
    response = client.post("/predict", files={"file": ("x.png", image.getvalue(), "image/png")})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
    get_model.cache_clear()


def test_api_refuses_model_that_does_not_match_its_hash(tmp_path, monkeypatch):
    from security import integrity
    path = tmp_path / "model.pt"
    save_checkpoint(path, make_model(2), ["pizza", "sushi"])
    integrity.write_hash(path)
    monkeypatch.setenv("FOOD_MODEL_PATH", str(path))
    get_model.cache_clear()
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ready"}
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(bytes(data))
    get_model.cache_clear()
    assert client.get("/health").json() == {"status": "model_unavailable"}
    get_model.cache_clear()
