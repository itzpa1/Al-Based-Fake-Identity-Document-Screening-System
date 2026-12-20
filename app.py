import base64
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from paddleocr import PaddleOCR
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"
TMP_DIR = BASE_DIR / "tmp_runtime"

DEFAULT_CONFIG = {
    "models": {
        "Id_Classifier": {
            "type": "classification",
            "path": "models/Id_Classifier.pt",
            "classes": [
                "aadhar_back",
                "aadhar_front",
                "driving_license_back",
                "driving_license_front",
                "pan_card_front",
                "passport",
                "voter_id",
            ],
        },
        "Pan_Card": {
            "type": "detection",
            "path": "models/Pan_Card.pt",
            "classes": ["PAN", "Name", "Father's Name", "DOB", "Pan Card"],
        },
    },
    "doc_type_to_model": {
        "pan_card_front": "Pan_Card",
    },
}

VISUAL_REGION_LABELS = {
    "person",
    "photo",
    "portrait",
    "face",
    "signature",
    "sign",
    "qr",
    "qr code",
    "emblem",
    "symbol",
    "pan card",
}

def load_config() -> dict:
    cfg_path = BASE_DIR / "config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return DEFAULT_CONFIG

CONFIG = load_config()
_YOLO_CACHE: dict[str, YOLO] = {}

def _init_ocr():
    try:
        return PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    except (TypeError, ValueError):
        return PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            enable_mkldnn=False,
        )

OCR = _init_ocr()

def get_yolo_model(model_key: str) -> YOLO:
    if model_key not in _YOLO_CACHE:
        rel_path = CONFIG["models"][model_key]["path"]
        model_path = BASE_DIR / rel_path
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")
        _YOLO_CACHE[model_key] = YOLO(str(model_path))
    return _YOLO_CACHE[model_key]

def assess_image_quality(img, min_width=320, min_height=200, blur_thresh=80.0) -> dict:
    if img is None or img.size == 0:
        return {
            "ok": False,
            "blur_score": 0.0,
            "is_blurry": True,
            "glare_ratio": 1.0,
            "has_glare": True,
            "low_res": True,
            "width": 0,
            "height": 0,
        }
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float(np.mean(gray >= 248))
    is_blurry = blur_score < blur_thresh
    has_glare = glare_ratio > 0.25
    low_res = (w < min_width) or (h < min_height)
    return {
        "ok": not (is_blurry or has_glare or low_res),
        "width": w,
        "height": h,
        "blur_score": round(blur_score, 2),
        "is_blurry": is_blurry,
        "glare_ratio": round(glare_ratio, 4),
        "has_glare": has_glare,
        "low_res": low_res,
    }

def auto_crop_and_deskew(img_path: str, out_path: str):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    non_white = ((hsv[:, :, 1] > 20) | (hsv[:, :, 2] < 235)).astype(np.uint8) * 255
    closed = cv2.morphologyEx(non_white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_cnt, best_area = None, 0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area > best_area and cw > w * 0.12 and ch > h * 0.08 and not (cw > w * 0.95 and ch > h * 0.95):
            best_area = area
            best_cnt = cnt

    cropped, deskewed, out_img = False, False, img
    if best_cnt is not None:
        x, y, cw, ch = cv2.boundingRect(best_cnt)
        px, py = int(cw * 0.04), int(ch * 0.04)
        out_img = img[max(0, y - py) : min(h, y + ch + py), max(0, x - px) : min(w, x + cw + px)]
        cropped = True
        angle = cv2.minAreaRect(best_cnt)[2]
        if angle < -45:
            angle += 90
        if 1.0 < abs(angle) < 15.0:
            oh, ow = out_img.shape[:2]
            mat = cv2.getRotationMatrix2D((ow / 2.0, oh / 2.0), angle, 1.0)
            out_img = cv2.warpAffine(out_img, mat, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            deskewed = True

    cv2.imwrite(out_path, out_img)
    return out_path, cropped, deskewed

def _pad_crop(region, pad=24, min_h=48, max_side=960):
    rh, rw = region.shape[:2]
    if rh < min_h:
        s = min_h / max(rh, 1)
        region = cv2.resize(region, (max(1, int(rw * s)), min_h), interpolation=cv2.INTER_CUBIC)
    rh, rw = region.shape[:2]
    if max(rh, rw) > max_side:
        s = max_side / max(rh, rw)
        region = cv2.resize(region, (max(1, int(rw * s)), max(1, int(rh * s))), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(region, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

def enhance_crop_for_ocr(crop, scale=2):
    up = cv2.resize(crop, (crop.shape[1] * scale, crop.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    contrast = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    gaussian = cv2.GaussianBlur(contrast, (0, 0), 1.2)
    return cv2.addWeighted(contrast, 1.6, gaussian, -0.6, 0)

def _run_paddle_with_conf(image):
    if hasattr(OCR, "predict"):
        results = OCR.predict(image)
        texts, scores = [], []
        for res in results or []:
            try:
                rt, rs = res["rec_texts"], res["rec_scores"]
            except (KeyError, TypeError):
                rt = getattr(res, "rec_texts", [])
                rs = getattr(res, "rec_scores", [])
            texts.extend(str(t) for t in (rt or []) if t)
            scores.extend(float(s) for s in (rs or []) if s is not None)
        return (" ".join(texts) if texts else "No text detected"), (float(np.mean(scores)) if scores else 0.0)

    res = OCR.ocr(image, cls=True)
    texts, scores = [], []
    for line in res or []:
        for item in line or []:
            if item and len(item) >= 2 and item[1]:
                texts.append(str(item[1][0]))
                scores.append(float(item[1][1]))
    return (" ".join(texts) if texts else "No text detected"), (float(np.mean(scores)) if scores else 0.0)

def ocr_with_adaptive_enhancement(crop) -> dict:
    q = assess_image_quality(crop, min_width=50, min_height=16, blur_thresh=80.0)
    base_text, base_conf = _run_paddle_with_conf(_pad_crop(crop))
    best_text, best_conf, mode = base_text, base_conf, "standard"
    if q["is_blurry"] or base_text == "No text detected" or base_conf < 0.70:
        enh_text, enh_conf = _run_paddle_with_conf(_pad_crop(enhance_crop_for_ocr(crop, scale=2)))
        if enh_text != "No text detected" and (best_text == "No text detected" or enh_conf >= best_conf):
            best_text, best_conf, mode = enh_text, enh_conf, "enhanced"
    return {
        "text": best_text,
        "ocr_conf": round(best_conf, 4),
        "ocr_mode": mode,
        "raw_text": base_text,
        "raw_conf": round(base_conf, 4),
    }

def compute_risk_assessment(doc_conf: float, quality_check: dict, detections: list) -> dict:
    score, reasons = 0, []
    if doc_conf < 0.70:
        score += 20
        reasons.append(f"Low document classification confidence ({doc_conf:.2f}).")
    if not detections:
        score += 25
        reasons.append("No document fields detected.")
    if quality_check.get("is_blurry"):
        score += 15
        reasons.append(f"Blurry input image (Laplacian={quality_check.get('blur_score')}).")
    if quality_check.get("has_glare"):
        score += 10
        reasons.append("Significant glare/overexposure detected.")
    score = min(100, score)
    verdict = "CLEAR" if score < 25 else ("REVIEW" if score < 60 else "FLAGGED")
    return {"risk_score": score, "verdict": verdict, "reasons": reasons}

def screen_document(image_path: str, model_name: Optional[str] = None, auto_crop: bool = True, return_image_b64: bool = False) -> dict:
    t0 = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    target_path, cropped, deskewed = (
        auto_crop_and_deskew(image_path, str(TMP_DIR / f"{uuid.uuid4().hex[:8]}.jpg"))
        if auto_crop
        else (image_path, False, False)
    )

    img = cv2.imread(target_path)
    if img is None:
        raise ValueError(f"Failed to load image: {target_path}")
    h, w = img.shape[:2]
    if max(h, w) > 1024:
        scale = 1024.0 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        target_path = str(TMP_DIR / f"{uuid.uuid4().hex[:8]}_resized.jpg")
        cv2.imwrite(target_path, img)
        h, w = img.shape[:2]

    quality_check = assess_image_quality(img)
    quality_check["deskewed"] = deskewed

    clf = get_yolo_model("Id_Classifier")
    clf_res = clf(img)
    doc_type = clf_res[0].names[clf_res[0].probs.top1]
    doc_conf = float(clf_res[0].probs.top1conf.item())
    selected_model = model_name or CONFIG["doc_type_to_model"].get(doc_type)

    fields, detections = {}, []
    if selected_model and selected_model in CONFIG["models"]:
        det_model = get_yolo_model(selected_model)
        cfg_classes = CONFIG["models"][selected_model].get("classes", [])
        best_boxes = {}
        for res in det_model(target_path):
            use_model_names = (not cfg_classes) or (len(res.names) != len(cfg_classes))
            for box in res.boxes or []:
                cls = int(box.cls[0].item())
                label = res.names[cls] if use_model_names else cfg_classes[cls]
                conf = float(box.conf[0].item())
                xyxy = [int(v) for v in box.xyxy[0].tolist()]
                if cls not in best_boxes or conf > best_boxes[cls]["conf"]:
                    best_boxes[cls] = {"conf": conf, "xyxy": xyxy, "label": label}

        for data in best_boxes.values():
            x1, y1, x2, y2 = data["xyxy"]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            if data["label"].strip().lower() in VISUAL_REGION_LABELS:
                fields[data["label"]] = "[visual region]"
                detections.append(
                    {
                        "label": data["label"],
                        "text": "[visual region]",
                        "conf": round(data["conf"], 4),
                        "bbox": [x1, y1, x2, y2],
                        "ocr_conf": None,
                        "ocr_mode": "visual_region",
                    }
                )
                continue
            ocr_info = ocr_with_adaptive_enhancement(crop)
            fields[data["label"]] = ocr_info["text"]
            detections.append(
                {
                    "label": data["label"],
                    "text": ocr_info["text"],
                    "conf": round(data["conf"], 4),
                    "bbox": [x1, y1, x2, y2],
                    "ocr_conf": ocr_info["ocr_conf"],
                    "ocr_mode": ocr_info["ocr_mode"],
                }
            )

    face_sig_path = MODELS_DIR / "face_sig.pt"
    if face_sig_path.is_file():
        if "face_sig" not in _YOLO_CACHE:
            _YOLO_CACHE["face_sig"] = YOLO(str(face_sig_path))
        for res in _YOLO_CACHE["face_sig"](target_path):
            for box in res.boxes or []:
                cls = int(box.cls[0].item())
                label = res.names[cls]
                if label.strip().lower() not in ("person", "photo", "portrait", "face", "signature", "sign"):
                    continue
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "label": label,
                        "text": "[visual region]",
                        "conf": round(conf, 4),
                        "bbox": [max(0, x1), max(0, y1), min(w, x2), min(h, y2)],
                        "ocr_conf": None,
                        "ocr_mode": "face_sig",
                    }
                )

    risk = compute_risk_assessment(doc_conf, quality_check, detections)
    risk["processing_time_sec"] = round(time.perf_counter() - t0, 3)

    out = {
        "doc_type": doc_type,
        "doc_confidence": round(doc_conf, 4),
        "model_used": selected_model or "none",
        "image_width": w,
        "image_height": h,
        "fields": fields,
        "detections": detections,
        "auto_cropped": cropped,
        "quality_check": quality_check,
        "risk_assessment": risk,
    }
    if return_image_b64:
        _, buf = cv2.imencode(".jpg", img)
        out["image_base64"] = base64.b64encode(buf).decode("utf-8")
    return out

app = FastAPI(title="AI-Based Fake Identity and Document Screening System (Phase 1)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    ui_path = BASE_DIR / "index.html"
    if not ui_path.is_file():
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)
    return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/samples")
def list_samples():
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    if not SAMPLES_DIR.is_dir():
        return {"samples": []}
    files = sorted(
        p.name
        for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("uploaded_")
    )
    return {"samples": files}

@app.get("/samples/{filename}")
def get_sample(filename: str):
    safe_name = Path(filename).name
    path = SAMPLES_DIR / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample not found: {safe_name}")
    return FileResponse(str(path))

@app.post("/validate")
def validate_id(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    auto_crop: bool = Form(True),
):
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    cleanup_path = None
    try:
        if file is not None and file.filename:
            cleanup_path = TMP_DIR / f"{uid}_{Path(file.filename).name}"
            with open(cleanup_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            target_input = str(cleanup_path)
        elif sample_name and sample_name.strip():
            safe_name = Path(sample_name.strip()).name
            sample_path = SAMPLES_DIR / safe_name
            if not sample_path.is_file():
                raise HTTPException(status_code=404, detail=f"Sample not found: {safe_name}")
            target_input = str(sample_path)
        else:
            raise HTTPException(status_code=400, detail="Provide either an uploaded file or sample_name.")

        selected_model = model_name.strip() if model_name and model_name.strip() else None
        return screen_document(target_input, model_name=selected_model, auto_crop=auto_crop, return_image_b64=True)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if cleanup_path and cleanup_path.exists():
            cleanup_path.unlink(missing_ok=True)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
