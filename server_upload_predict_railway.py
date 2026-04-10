import os
from datetime import datetime
from collections import deque
from typing import Dict, Any

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from ultralytics import YOLO
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess

from fastapi import FastAPI, UploadFile, File, HTTPException


# =========================================================
# FastAPI Upload -> Predict in memory only
# - No ESP32
# - No file saving
# - Railway-friendly
# =========================================================

# =========================
# SETTINGS
# =========================
MODEL_CANDIDATES = [
    "garbage_classifier_pro.keras",
    "garbage_classifier.h5",
]

YOLO_SEG_MODEL = "yolo11n-seg.pt"
IMAGE_SIZE = 224
CLASS_NAMES = ['glass', 'metal', 'paper', 'plastic']

YOLO_CONF = 0.15
CLASSIFIER_CONFIDENCE_THRESHOLD = 0.60
SMOOTHING_FRAMES = 5
MASK_THRESHOLD = 0.50
CENTER_BIAS = 2.5
MIN_MASK_AREA_RATIO = 0.01
BACKGROUND_COLOR = (255, 255, 255)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# GLOBALS
# =========================
prediction_buffer = deque(maxlen=SMOOTHING_FRAMES)

latest_result: Dict[str, Any] = {
    "ok": False,
    "timestamp": None,
    "message": "server_started",
    "class": None,
    "confidence": 0.0,
    "label": None,
    "probs_text": None,
}


# =========================
# FASTAPI APP
# =========================
app = FastAPI(
    title="Garbage Upload Predict API",
    description="Upload an image and run prediction in memory only",
    version="1.0.0"
)


# =========================
# HELPERS
# =========================
def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def set_latest_result(data: Dict[str, Any]):
    global latest_result
    latest_result = data


def get_latest_result() -> Dict[str, Any]:
    return dict(latest_result)


def find_model_path():
    for path in MODEL_CANDIDATES:
        candidate = os.path.join(BASE_DIR, path)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "No classifier model found. Put one of these files next to the script:\n"
        + "\n".join(MODEL_CANDIDATES)
    )


print("Loading classifier model...")
MODEL_PATH = find_model_path()
classifier_model = tf.keras.models.load_model(MODEL_PATH)

print("Loading YOLO segmentation model...")
local_yolo_path = os.path.join(BASE_DIR, YOLO_SEG_MODEL)
seg_model = YOLO(local_yolo_path if os.path.exists(local_yolo_path) else YOLO_SEG_MODEL)

print("Models loaded successfully.")


def preprocess_image_for_classifier(image_rgb: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(image_rgb).convert("RGB")
    pil = pil.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.array(pil).astype(np.float32)
    arr = densenet_preprocess(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


def classify_item(image_rgb: np.ndarray):
    x = preprocess_image_for_classifier(image_rgb)
    preds = classifier_model.predict(x, verbose=0)[0]

    prediction_buffer.append(preds)
    avg_preds = np.mean(np.array(prediction_buffer), axis=0)

    top_idx = int(np.argmax(avg_preds))
    top_class = CLASS_NAMES[top_idx]
    top_conf = float(avg_preds[top_idx])

    if top_conf < CLASSIFIER_CONFIDENCE_THRESHOLD:
        label = f"Low confidence: {top_class} ({top_conf * 100:.1f}%)"
    else:
        label = f"Predicted: {top_class} ({top_conf * 100:.1f}%)"

    probs_text = " | ".join(
        f"{CLASS_NAMES[i]}: {avg_preds[i] * 100:.1f}%"
        for i in np.argsort(avg_preds)[::-1]
    )

    return label, top_class, top_conf, probs_text


def refine_binary_mask(mask_uint8: np.ndarray) -> np.ndarray:
    kernel_close = np.ones((9, 9), np.uint8)
    kernel_open = np.ones((5, 5), np.uint8)

    cleaned = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel_close)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return cleaned

    largest = max(contours, key=cv2.contourArea)
    final_mask = np.zeros_like(cleaned)
    cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)
    return final_mask


def choose_main_detection(frame_shape, boxes_xyxy, scores):
    h, w = frame_shape[:2]
    frame_center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    frame_area = float(w * h)

    best_idx = None
    best_score = -1e9

    for i, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = box.astype(np.float32)
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        area_ratio = (bw * bh) / frame_area

        box_center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
        center_dist = np.linalg.norm(box_center - frame_center)
        max_dist = np.linalg.norm(np.array([w, h], dtype=np.float32))
        center_score = 1.0 - (center_dist / max_dist)

        score = (CENTER_BIAS * center_score) + (1.2 * area_ratio) + (1.0 * float(scores[i]))

        if area_ratio < MIN_MASK_AREA_RATIO:
            continue

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


def make_square_object_image(cropped_rgb: np.ndarray, size=224):
    obj_h, obj_w = cropped_rgb.shape[:2]
    if obj_h == 0 or obj_w == 0:
        return None

    scale = min(size / obj_w, size / obj_h)
    new_w = max(1, int(round(obj_w * scale)))
    new_h = max(1, int(round(obj_h * scale)))

    resized = cv2.resize(cropped_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), BACKGROUND_COLOR, dtype=np.uint8)

    x_off = (size - new_w) // 2
    y_off = (size - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def segment_and_isolate_main_object(frame_bgr: np.ndarray):
    results = seg_model.predict(
        source=frame_bgr,
        conf=YOLO_CONF,
        verbose=False,
        retina_masks=True
    )

    result = results[0]

    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return None, "No segmented object"

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    masks = result.masks.data.cpu().numpy()

    best_idx = choose_main_detection(frame_bgr.shape, boxes_xyxy, scores)
    if best_idx is None:
        return None, "No suitable object"

    raw_mask = masks[best_idx]
    raw_mask = cv2.resize(
        raw_mask,
        (frame_bgr.shape[1], frame_bgr.shape[0]),
        interpolation=cv2.INTER_LINEAR
    )
    mask_uint8 = ((raw_mask > MASK_THRESHOLD).astype(np.uint8) * 255)

    cleaned_mask = refine_binary_mask(mask_uint8)
    ys, xs = np.where(cleaned_mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        return None, "Mask became empty after cleanup"

    mx1, mx2 = xs.min(), xs.max()
    my1, my2 = ys.min(), ys.max()

    cropped_bgr = frame_bgr[my1:my2 + 1, mx1:mx2 + 1]
    if cropped_bgr.size == 0:
        return None, "Empty crop"

    cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
    object_rgb = make_square_object_image(cropped_rgb, size=IMAGE_SIZE)

    if object_rgb is None:
        return None, "Failed to build isolated object"

    debug_text = f"Seg conf: {scores[best_idx] * 100:.1f}%"
    return object_rgb, debug_text


def decode_uploaded_image(file_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image")
    return frame


def process_uploaded_image_bytes(file_bytes: bytes) -> Dict[str, Any]:
    # كل request صورة مستقلة، فبنفضي الـ buffer
    prediction_buffer.clear()

    frame = decode_uploaded_image(file_bytes)
    isolated_rgb, seg_info = segment_and_isolate_main_object(frame)

    if isolated_rgb is None:
        return {
            "ok": False,
            "timestamp": now_iso(),
            "message": seg_info,
            "class": None,
            "confidence": 0.0,
            "label": None,
            "probs_text": None,
        }

    label, pred_class, pred_conf, probs_text = classify_item(isolated_rgb)

    return {
        "ok": True,
        "timestamp": now_iso(),
        "message": seg_info,
        "class": pred_class,
        "confidence": pred_conf,
        "label": label,
        "probs_text": probs_text,
    }


# =========================
# API ROUTES
# =========================
@app.get("/")
def root():
    return {
        "message": "Upload Predict API is running",
        "docs": "/docs",
        "health": "/health",
        "latest": "/latest",
        "upload_endpoint": "/predict/upload"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "timestamp": now_iso(),
        "model_path": MODEL_PATH,
        "yolo_model": YOLO_SEG_MODEL,
        "railway_port_env": os.getenv("PORT"),
    }


@app.get("/latest")
def latest():
    return get_latest_result()


@app.post("/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    if file is None:
        raise HTTPException(status_code=400, detail="No file uploaded")

    if file.content_type is not None and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty uploaded file")

    try:
        result = process_uploaded_image_bytes(file_bytes)
        set_latest_result(result)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
