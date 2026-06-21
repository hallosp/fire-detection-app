from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io, os

app = FastAPI(title="Fire Detection API")
app.mount("/static", StaticFiles(directory="static"), name="static")

model = load_model("model/fire_detection_best.h5")
with open("model/labels.txt") as f:
    label_names = [l.strip() for l in f.readlines()]

IMG_SIZE = (224, 224)

RISK = {
    "fire_images"    : ("🔴 BAHAYA", "Api terdeteksi! Segera evakuasi!"),
    "non_fire_images": ("🟢 AMAN",   "Tidak ada api. Kondisi normal.")
}

def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0).astype(np.float32), img

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html") as f:
        return f.read()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img_array, _ = preprocess(image_bytes)

    prob = float(model.predict(img_array)[0][0])
    pred_index = 1 if prob >= 0.5 else 0
    pred_label = label_names[pred_index]
    confidence = prob if pred_index == 1 else 1 - prob

    risk_level, risk_msg = RISK.get(pred_label, ("UNKNOWN", ""))

    return JSONResponse({
        "label"           : pred_label,
        "confidence"      : round(confidence * 100, 2),
        "risk_level"      : risk_level,
        "risk_message"    : risk_msg,
        "all_probabilities": {
            label_names[0]: round((1 - prob) * 100, 2),
            label_names[1]: round(prob * 100, 2)
        }
    })

@app.post("/predict-batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    results = []
    for file in files:
        image_bytes = await file.read()
        img_array, _ = preprocess(image_bytes)
        prob = float(model.predict(img_array)[0][0])
        pred_index = 1 if prob >= 0.5 else 0
        pred_label = label_names[pred_index]
        confidence = prob if pred_index == 1 else 1 - prob
        risk_level, risk_msg = RISK.get(pred_label, ("UNKNOWN", ""))
        results.append({
            "filename"    : file.filename,
            "label"       : pred_label,
            "confidence"  : round(confidence * 100, 2),
            "risk_level"  : risk_level,
            "risk_message": risk_msg
        })
    return JSONResponse({"results": results, "total": len(results)})