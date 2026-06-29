# -*- coding: utf-8 -*-
"""
ocr_engine.py
─────────────────────────────────────────────────────────────
OCR engine using PaddleOCR for medicine package text extraction.

PaddleOCR uses a 3-stage pipeline:
  1. Text Detection  → finds WHERE text is in the image
  2. Direction Classification → corrects rotated/angled text
  3. Text Recognition → reads WHAT the text says

This is why it handles medicine strips better than EasyOCR —
curved packaging, embossed foil, and angled labels all get
corrected before recognition.
─────────────────────────────────────────────────────────────
"""
import paddle
print(paddle.device.get_device())

import cv2
import re
import numpy as np
import os
from paddleocr import PaddleOCR

# ─────────────────────────────────────────────────────────────
# Initialize PaddleOCR (runs on CPU — no CUDA needed)
# use_angle_cls=True  → auto-corrects rotated text
# lang='en'           → English recognition model
# use_gpu=False       → CPU mode (fast enough, no setup headaches)
# show_log=False      → suppress verbose PaddleOCR logs
# ─────────────────────────────────────────────────────────────
print("🔄 Loading PaddleOCR model (first run downloads ~100MB)...")
ocr_engine = PaddleOCR(
    use_angle_cls=True,
    lang='en',
    use_gpu=True,
    show_log=False
)
print("✅ PaddleOCR loaded successfully!")


# ─────────────────────────────────────────────────────────────
# STEP 1: Image Preprocessing
# ─────────────────────────────────────────────────────────────
def preprocess_image(image_path):
    """
    Cleans the image before OCR to improve text detection.

    Pipeline:
      • Convert to grayscale   → removes color noise
      • CLAHE equalisation     → improves contrast on foil packaging
      • Denoising              → removes grain from phone camera
      • Sharpening             → makes text edges crisp
      • Upscaling (if small)   → PaddleOCR performs better on larger images

    Returns path to the preprocessed image file.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # ── Grayscale ──────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── CLAHE (Contrast Limited Adaptive Histogram Equalisation)
    # Especially useful for embossed text on metallic medicine strips
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalised = clahe.apply(gray)

    # ── Denoising ──────────────────────────────────────────
    denoised = cv2.fastNlMeansDenoising(equalised, h=10)

    # ── Sharpening ─────────────────────────────────────────
    kernel = np.array([[0, -1, 0],
                       [-1,  5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(denoised, -1, kernel)

    # ── Upscale if image is small (PaddleOCR needs ≥640px wide)
    h, w = sharpened.shape[:2]
    if w < 640:
        scale = 640 / w
        sharpened = cv2.resize(
            sharpened,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC
        )

    # ── Convert back to BGR (PaddleOCR expects 3-channel image)
    output = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

    preprocessed_path = image_path + "_preprocessed.jpg"
    cv2.imwrite(preprocessed_path, output, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return preprocessed_path


# ─────────────────────────────────────────────────────────────
# STEP 2: Extract medicine name from word list
# ─────────────────────────────────────────────────────────────
def extract_medicine_name(candidates):
    """
    Finds the brand/medicine name from OCR candidate list.
    Each candidate is (text, confidence, font_size).

    Priority:
      1. Largest text that isn't a stopword.
      2. Patterns ending in common medicinal suffixes (e.g. -zole, -mol).
      3. Brand + Number combinations.
    """
    stopwords = {
        'tablet', 'tablets', 'capsule', 'capsules', 'ip', 'bp', 'usp',
        'mg', 'ml', 'mcg', 'iu', 'vitamin', 'storage', 'store', 'cool',
        'dry', 'dosage', 'dose', 'physician', 'approved', 'colour', 'color',
        'pharmaceuticals', 'manufactured', 'manufacturing', 'injection',
        'syrup', 'solution', 'ointment', 'cream', 'drops', 'suspension',
        'granule', 'sachet', 'infusion', 'sterile', 'india', 'ltd', 'pvt',
        'mfg', 'exp', 'batch', 'no', 'date', 'use', 'keep', 'out', 'reach',
        'children', 'doctor', 'prescription', 'only', 'each', 'contains',
        'net', 'content', 'contents', 'warning', 'caution', 'for', 'the',
        'and', 'with', 'without', 'before', 'after', 'food', 'water',
        'room', 'temperature', 'light', 'place', 'protect', 'from',
        'composition', 'composition:', 'warning:', 'caution:', 'schedule',
        'h1', 'prescription', 'drug', 'caution', 'not', 'to', 'be', 'sold',
        'retail', 'registered', 'medical', 'practitioner',
    }

    # Common drug endings to boost candidates
    medicinal_suffixes = [
        'in', 'ol', 'mol', 'fen', 'pine', 'zole', 'pril', 'sartan',
        'pam', 'one', 'ide', 'mycin', 'vir', 'setron', 'line', 'mine',
        'sine', 'zine', 'lone', 'statin', 'dine'
    ]

    scored_candidates = []

    for text, confidence, font_size in candidates:
        text_clean = text.strip()
        text_lower = text_clean.lower()

        # ── Skip criteria ──────────────────────────────────
        if len(text_clean) < 3: continue
        if any(p in stopwords for p in text_lower.split()): continue
        if re.fullmatch(r'\d+[\.,]?\d*', text_clean): continue # pure number
        if re.fullmatch(r'[A-Za-z]{0,3}[\-]?\d{3,}[A-Za-z0-9]*', text_clean): continue # batch
        if re.fullmatch(r'\d{1,2}[/\-]\d{2,4}', text_clean): continue # date
        if text_clean.isupper() and len(text_clean) <= 4:
            if text_lower not in medicinal_suffixes: continue # e.g. MFG, EXP

        # ── Start with base font size score ────────────────
        score = font_size

        # ── Boost medicinal patterns (anywhere in word) ────
        # (Using word-level search or end of base name)
        base_name = re.sub(r'\s+\d+.*', '', text_lower) # remove dose
        if any(base_name.endswith(s) for s in medicinal_suffixes):
            score += 30

        # ── Boost drug + dose (e.g., Dolo 650, Mox-CV 500) ──
        # Handles hyphens and spaces
        if re.search(r'[A-Za-z0-9\-]{3,}\s+\d+[a-zA-Z]*', text_clean):
            score += 25

        # ── Boost central text (roughly) ───────────────────
        # (Assuming name is likely middle or top) — not implemented here
        # but size is the best indicator.

        scored_candidates.append((text_clean, score))

    if not scored_candidates:
        return None

    # Pick the highest score
    scored_candidates.sort(key=lambda x: x[1], reverse=True)
    return scored_candidates[0][0]


# ─────────────────────────────────────────────────────────────
# STEP 3: Extract dates and batch number
# ─────────────────────────────────────────────────────────────
def extract_fields(text):
    """
    Extracts:
      • Manufacturing Date (MFG)
      • Expiry Date (EXP)
      • Batch Number
    """
    clean = text.lower()

    # Find date patterns
    raw_dates = re.findall(r'\d{1,2}[/\-]\d{2,4}', clean)
    raw_dates = list(set(raw_dates))

    mfg = None
    exp = None

    if len(raw_dates) >= 2:
        def year_of(d):
            parts = re.split(r'[/\-]', d)
            y = int(parts[-1])
            return y + 2000 if y < 100 else y

        sorted_dates = sorted(raw_dates, key=year_of)
        mfg = sorted_dates[0]
        exp = sorted_dates[-1]
    elif len(raw_dates) == 1:
        exp = raw_dates[0]

    # Find batch number
    batch_match = re.search(
        r'\b([A-Za-z]{1,4}[\-]?\d{3,}[A-Za-z0-9]*)\b', clean
    )
    batch = batch_match.group(1).upper() if batch_match else None

    return {
        "mfg": mfg,
        "exp": exp,
        "batch": batch
    }


# ─────────────────────────────────────────────────────────────
# MAIN: Full pipeline
# ─────────────────────────────────────────────────────────────
def extract_text_from_image(image_path):
    """
    Runs the full OCR pipeline on a medicine package image.
    Now incorporates visual hierarchy (font size) for accuracy.
    """
    preprocessed_path = None

    try:
        preprocessed_path = preprocess_image(image_path)
        raw_results = ocr_engine.ocr(preprocessed_path, cls=True)

        candidates = [] # list of (text, confidence, font_size)
        text_parts = []

        if raw_results and raw_results[0]:
            for line in raw_results[0]:
                if line is None: continue
                bbox, (text, confidence) = line

                if confidence > 0.45:
                    cleaned = text.strip()
                    if cleaned:
                        # ── Calculate Font Size (Height of bbox) ──
                        # bbox is [ [x,y], [x,y], [x,y], [x,y] ] (tl, tr, br, bl)
                        try:
                            h1 = abs(bbox[3][1] - bbox[0][1]) # left side
                            h2 = abs(bbox[2][1] - bbox[1][1]) # right side
                            font_size = (h1 + h2) / 2
                        except:
                            font_size = 10 # fallback

                        candidates.append((cleaned, confidence, font_size))
                        text_parts.append(cleaned)

        full_text = " ".join(text_parts)
        medicine_name = extract_medicine_name(candidates)
        fields = extract_fields(full_text)

        return {
            "medicine_name": medicine_name,
            "raw_text": full_text[:600],
            "mfg_date": fields["mfg"],
            "exp_date": fields["exp"],
            "batch": fields["batch"]
        }

    except Exception as e:
        return {
            "medicine_name": None,
            "raw_text": "",
            "mfg_date": None,
            "exp_date": None,
            "batch": None,
            "word_count": 0,
            "error": str(e)
        }

    finally:
        # Clean up the preprocessed temp file
        if preprocessed_path and os.path.exists(preprocessed_path):
            os.remove(preprocessed_path)
