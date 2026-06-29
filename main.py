# -*- coding: utf-8 -*-
"""
main.py
─────────────────────────────────────────────────────────────
FastAPI Backend — Smart Banned Drug Detection System
Using PaddleOCR for text extraction.

Start server:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

API Endpoints:
    GET  /health           → Server status check
    POST /scan             → Upload image, get drug safety result
    POST /check-manual     → Check drug by typed name
    POST /upload-dataset   → Admin: upload new NSQ PDF
    GET  /dataset-info     → Info about current dataset
─────────────────────────────────────────────────────────────
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import shutil
import os
import uuid

from ocr_engine   import extract_text_from_image
from drug_matcher import check_drug, load_dataset
from pdf_converter import convert_pdf_to_csv, load_initial_dataset

# ─────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Drug Detection API",
    description="Smart Banned Drug Detection System — PaddleOCR Backend",
    version="2.0.0"
)

# Allow Flutter app to connect from any origin (local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False, # MUST BE FALSE when allow_origins is ["*"] for browser security
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
NSQ_CSV    = "nsq_data.csv"

os.makedirs(UPLOAD_DIR, exist_ok=True)

# Auto-load sample dataset on first run if none exists
if not os.path.exists(NSQ_CSV):
    print("📦 No dataset found — loading March 2025 NSQ sample data...")
    load_initial_dataset()


# ─────────────────────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    """Flutter app calls this to check if the backend is running."""
    df = load_dataset()
    return {
        "status": "ok",
        "message": "Drug Detection API (PaddleOCR) is running!",
        "ocr_engine": "PaddleOCR v2.7",
        "dataset_loaded": not df.empty,
        "drug_count": len(df) if not df.empty else 0
    }


# ─────────────────────────────────────────────────────────────
# POST /scan
# ─────────────────────────────────────────────────────────────
@app.post("/scan")
async def scan_medicine(file: UploadFile = File(...)):
    """
    Main scan endpoint.
    Receives a medicine package image from the Flutter app,
    runs PaddleOCR, and returns drug safety status.
    """
    ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload JPG or PNG."
        )

    # Save with unique name to avoid clashes
    ext       = os.path.splitext(file.filename or "img.jpg")[1] or ".jpg"
    save_name = f"{uuid.uuid4().hex}{ext}"
    save_path = os.path.join(UPLOAD_DIR, save_name)

    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File save failed: {e}")

    try:
        print(f"\n📸 Scanning: {file.filename}")

        # ── OCR extraction ───────────────────────────────
        extracted = extract_text_from_image(save_path)

        if "error" in extracted:
            print(f"   OCR error: {extracted['error']}")

        med_name = extracted.get("medicine_name")
        exp_date = extracted.get("exp_date")
        batch    = extracted.get("batch")

        print(f"   Name   : {med_name}")
        print(f"   Expiry : {exp_date}")
        print(f"   Batch  : {batch}")
        print(f"   Words  : {extracted.get('word_count', 0)} detected")

        # ── NSQ check ────────────────────────────────────
        drug_result = check_drug(
            drug_name=med_name,
            batch_no=batch,
            exp_date=exp_date
        )

        return JSONResponse(content={
            "ocr": {
                "medicine_name": med_name or "Not detected",
                "mfg_date":      extracted.get("mfg_date") or "Not detected",
                "exp_date":      exp_date or "Not detected",
                "batch":         batch or "Not detected",
                "raw_text":      extracted.get("raw_text", "")[:500],
                "word_count":    extracted.get("word_count", 0)
            },
            "result": drug_result
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {e}")

    finally:
        if os.path.exists(save_path):
            os.remove(save_path)


# ─────────────────────────────────────────────────────────────
# POST /check-manual
# ─────────────────────────────────────────────────────────────
@app.post("/check-manual")
async def check_manual(
    drug_name: str = Form(...),
    batch_no:  str = Form(default=""),
    exp_date:  str = Form(default="")
):
    """Check a drug by manually typed name (no image needed)."""
    if not drug_name or not drug_name.strip():
        raise HTTPException(status_code=400, detail="Drug name cannot be empty.")

    drug_name = drug_name.strip()
    print(f"\n🔎 Manual check: '{drug_name}'")

    result = check_drug(
        drug_name=drug_name,
        batch_no=batch_no.strip() or None,
        exp_date=exp_date.strip() or None
    )

    return JSONResponse(content={
        "input": {
            "drug_name": drug_name,
            "batch_no":  batch_no or "Not provided",
            "exp_date":  exp_date or "Not provided"
        },
        "result": result
    })


# ─────────────────────────────────────────────────────────────
# POST /upload-dataset
# ─────────────────────────────────────────────────────────────
@app.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Admin uploads latest monthly NSQ Alert PDF from CDSCO.
    Automatically converted to CSV and database is updated.
    """
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    pdf_path = os.path.join(UPLOAD_DIR, "nsq_dataset_upload.pdf")

    try:
        with open(pdf_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")

    success = convert_pdf_to_csv(pdf_path, NSQ_CSV)

    if not success:
        # Fallback to sample data if PDF extraction fails
        load_initial_dataset()
        return JSONResponse(content={
            "status":  "partial",
            "message": (
                "Could not auto-extract tables from PDF. "
                "Sample data loaded instead. Try the latest CDSCO PDF format."
            )
        })

    df    = load_dataset()
    count = len(df) if not df.empty else 0

    return JSONResponse(content={
        "status":     "success",
        "message":    f"✅ Dataset updated! {count} drugs loaded.",
        "drug_count": count
    })


# ─────────────────────────────────────────────────────────────
# GET /dataset-info
# ─────────────────────────────────────────────────────────────
@app.get("/dataset-info")
def dataset_info():
    """Returns info about the currently loaded NSQ dataset."""
    df = load_dataset()

    if df.empty:
        return {
            "loaded":      False,
            "drug_count":  0,
            "columns":     [],
            "sample_drugs": [],
            "message":     "No dataset. Please upload NSQ PDF via Admin."
        }

    # Get a few sample drug names for display
    name_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ['drug', 'product', 'name'])),
        df.columns[1] if len(df.columns) > 1 else df.columns[0]
    )
    samples = df[name_col].dropna().head(3).tolist()

    return {
        "loaded":       True,
        "drug_count":   len(df),
        "columns":      list(df.columns),
        "sample_drugs": samples
    }


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
