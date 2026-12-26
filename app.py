"""A small server that marks algae in a photo. See the README for how often it is wrong.

    uvicorn app:app            # then open http://127.0.0.1:8000/docs
"""
import base64
import io

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

app = FastAPI(title="Algae type detection")
model = YOLO("best_yolov8m_model.pt")


@app.post("/predict/")
def predict(file: UploadFile = File(...)):
    """Returns every marked place, and the photo with the marks as base64 text (JPEG)."""
    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "This file is not a picture.")
    result = model.predict(image, verbose=False)[0]
    _, jpeg = cv2.imencode(".jpg", result.plot())
    return {
        "detections": [
            {"class": model.names[int(box.cls)], "confidence": float(box.conf), "bbox": box.xyxy[0].tolist()} for box in result.boxes
        ],
        "image": base64.b64encode(jpeg.tobytes()).decode("ascii"),
    }
