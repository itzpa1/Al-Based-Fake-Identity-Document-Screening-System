# AI-Based Fake Identity and Document Screening System (Phase 1)

Final Year Academic Project (Phase 1) for automated classification, image quality screening, field localization, and text extraction on Indian identity documents.

## 1. Problem Statement
Manual verification of identity documents at checkpoints and onboarding counters is slow and prone to errors when dealing with blurred mobile captures, tilted scans, or inconsistent card layouts. Phase 1 establishes an automated computer vision pipeline to classify the document, assess capture quality, isolate fields of interest, and extract structured text for downstream verification.

## 2. Objectives (Phase 1)
1. **Document Classification:** Identify the input document category using a YOLO11 classification model (`Id_Classifier.pt`).
2. **Capture Quality Screening:** Detect blurry captures (Laplacian variance), overexposure/glare, and low-resolution inputs before text extraction.
3. **Document Isolation and Deskewing:** Crop the document card from full-page scan margins and correct slight angular tilt.
4. **Field and Visual Region Detection:** Localize text fields (`PAN`, `Name`, `Father's Name`, `DOB`) using YOLO11 object detection (`Pan_Card.pt`), with optional support for a secondary `Face` and `Signature` model (`models/face_sig.pt`).
5. **Adaptive OCR:** Extract text using PaddleOCR and re-run targeted enhancement (upscaling, CLAHE, unsharp masking) when a crop is blurry or returns low OCR confidence.
6. **Web Demonstration Interface:** Provide a FastAPI backend and browser UI (`index.html`) showing detected bounding boxes, confidence scores, and extracted JSON output.

## 3. System Pipeline
```text
Input Image
   |
   +--> Auto-Crop & Deskew (HSV masking + minAreaRect)
   |
   +--> Quality Assessment (Laplacian blur, glare ratio, resolution)
   |
   +--> Document Classification (YOLO11: Id_Classifier.pt)
   |
   +--> Field Detection (YOLO11: Pan_Card.pt + optional face_sig.pt)
   |
   +--> Adaptive OCR (PaddleOCR -> enhanced pass if blurry/low-conf)
   |
   +--> Phase 1 Risk Score (CLEAR / REVIEW / FLAGGED) & JSON + Canvas UI
```

## 4. Repository Structure
```text
AI-Based-Fake-Identity-Document-Screening-System/
├── Indian_ID_Validator.ipynb   # Main notebook (Colab and local PC compatible)
├── app.py                      # Standalone FastAPI server for local PC execution
├── index.html                  # Browser UI with bounding-box canvas visualization
├── config.json                 # Model paths and class mappings
├── requirements.txt            # Cross-platform Python dependencies
├── models/
│   ├── Id_Classifier.pt        # YOLO11 document classifier
│   └── Pan_Card.pt             # YOLO11 PAN card field detector
│   └── (face_sig.pt)           # Optional Face & Signature detector (add after training)
└── samples/
    └── pan_front.jpg           # Sample PAN card image for evaluation
```

## 5. How to Run

### Option A: Local PC (Windows, Linux, macOS)
1. Install Python 3.9 to 3.13 and run:
   ```bash
   pip install -r requirements.txt
   python app.py
   ```
2. Open `http://127.0.0.1:8000` in your browser.

### Option B: Google Colab
1. Open `Indian_ID_Validator.ipynb` in Google Colab.
2. In **Step 2**, set `GITHUB_REPO` to your repository URL.
3. Run all cells in order. **Step 6** prints a public tunnel URL (`pinggy`, `cloudflared`, `ngrok`, or `localtunnel`) serving the web UI directly.

## 6. API Endpoints
- `GET /` : Serves the Phase 1 web interface (`index.html`).
- `GET /health` : Returns backend health status (`{"status": "ok"}`).
- `GET /samples` : Lists available sample images in `samples/`.
- `GET /samples/{filename}` : Serves a sample image for preview.
- `POST /validate` : Accepts an uploaded `file` or `sample_name`, optional `model_name`, and `auto_crop`, returning extracted fields, bounding boxes, quality metrics, and Phase 1 risk score.

## 7. Future Work (Phase 2)
- Rule and checksum validation (12-digit Verhoeff checksum, PAN/DL/Passport regex, date consistency, MRZ cross-checks).
- Forensic tampering checks (EXIF metadata analysis and Error Level Analysis).
- 1:1 biometric face verification using the extracted portrait region.
