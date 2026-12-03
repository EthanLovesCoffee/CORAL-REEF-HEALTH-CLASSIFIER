"""Coral Reef Health Classifier - local web app (transect analysis).

Run:  python app.py   then open http://127.0.0.1:5000
Needs coral_model.pth (saved by the Colab notebook) in this folder.
"""
import os

import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms

MODEL_PATH = os.environ.get("MODEL_PATH", "coral_model.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MODEL_PATH):
    raise SystemExit(
        f"Could not find '{MODEL_PATH}'.\n"
        "Download coral_model.pth from your Google Drive and put it in this folder."
    )

ckpt = torch.load(MODEL_PATH, map_location=device)
CLASSES = ckpt["classes"]
DISPLAY = ckpt.get("display", {c: c for c in CLASSES})
WEIGHTS = ckpt.get("index_weights", {"healthy": 100, "bleached": 50, "dead_algae": 0})

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model = model.to(device).eval()

TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024  # 300 MB per request
MAX_IMAGES = 300


def status_for(index):
    if index >= 70:
        return "Good"
    if index >= 40:
        return "Fair"
    return "Poor"


@app.route("/")
def index():
    return render_template("index.html", n_classes=len(CLASSES))


@app.route("/analyze", methods=["POST"])
def analyze():
    files = request.files.getlist("images")
    if not files:
        return jsonify(error="No images uploaded."), 400
    files = files[:MAX_IMAGES]

    results = [None] * len(files)
    tensors, positions = [], []
    for i, f in enumerate(files):
        try:
            img = Image.open(f.stream).convert("RGB")
            tensors.append(TF(img))
            positions.append(i)
        except Exception:
            results[i] = {"name": f.filename, "error": "Not a valid image"}

    if not tensors:
        return jsonify(error="None of the files could be read as images."), 400

    all_probs = []
    with torch.no_grad():
        for s in range(0, len(tensors), 32):
            batch = torch.stack(tensors[s:s + 32]).to(device)
            all_probs.append(torch.softmax(model(batch), dim=1).cpu())
    probs = torch.cat(all_probs)

    counts = [0] * len(CLASSES)
    for row, pos in zip(probs, positions):
        k = int(row.argmax())
        counts[k] += 1
        results[pos] = {
            "name": files[pos].filename,
            "label": CLASSES[k],
            "conf": float(row[k]),
            "probs": {CLASSES[j]: float(row[j]) for j in range(len(CLASSES))},
        }

    n = len(tensors)
    percent = {CLASSES[j]: counts[j] / n * 100 for j in range(len(CLASSES))}
    index = sum(percent[c] * WEIGHTS.get(c, 0) for c in CLASSES) / 100

    return jsonify(
        results=results,
        classes=[{"key": c, "display": DISPLAY.get(c, c)} for c in CLASSES],
        summary={
            "n": n,
            "counts": {CLASSES[j]: counts[j] for j in range(len(CLASSES))},
            "percent": percent,
            "index": index,
            "status": status_for(index),
        },
        skipped=len(files) - n,
    )


if __name__ == "__main__":
    print(f"Model loaded ({len(CLASSES)} classes: {', '.join(CLASSES)}) on {device}.")
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(host="127.0.0.1", port=5000, debug=False)
