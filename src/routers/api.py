import os
import glob
import json
import shutil
import tempfile

import torch
from zipfile import ZipFile
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from model.model import load_na_model
from utils.utils import dicom_to_image, extract_dicom_metadata, preprocess_image
from src.configuration.config import DICOM_TEMP_PATH, outputDir, dtype, device, VIEW_MAP, SEX_MAP

os.makedirs(DICOM_TEMP_PATH, exist_ok=True)
os.makedirs(outputDir, exist_ok=True)

model = load_na_model()
router = APIRouter(tags=["Abnormality Detection"])

@router.post("/predictdisease/")
async def predict_disease(
    file: UploadFile = File(...),
):
    
    temp_dir = tempfile.mkdtemp(dir=DICOM_TEMP_PATH)

    try:
        # ── 1. Save uploaded ZIP ─────────────────────────────────────────
        temp_file = os.path.join(temp_dir, file.filename)
        with open(temp_file, "wb") as out_file:
            out_file.write(await file.read())

        # ── 2. Extract ZIP ───────────────────────────────────────────────
        with ZipFile(temp_file, "r") as zip_ref:
            root_dir = zip_ref.namelist()[0].split("/")[0]
            zip_ref.extractall(temp_dir)

        root_dir_path = os.path.join(temp_dir, root_dir)

        # ── 3. Find first DICOM file ─────────────────────────────────────
        file_paths  = glob.glob(root_dir_path + "/**/*.dcm", recursive=True)
        file_paths += glob.glob(os.path.join(temp_dir, "**", "*.dicom"), recursive=True)

        if not file_paths:
            return JSONResponse(
                status_code=400,
                content={"error": "No .dcm file found inside the ZIP."}
            )

        dicom_path  = file_paths[0]
        print("DICOM FILE:", dicom_path)

        sex, view = extract_dicom_metadata(dicom_path)

        output_path = os.path.splitext(dicom_path)[0] + ".png"

        # ── 4. DICOM → PNG ───────────────────────────────────────────────
        dicom_to_image(dicom_path, output_path, format="png")

        # ── 5. Preprocess image ──────────────────────────────────────────
        pixel_values = preprocess_image(output_path)   # (1, C, H, W)

        sex  = sex.capitalize()
        view_tensor = torch.tensor([VIEW_MAP[view]], dtype=torch.long).to(device)
        sex_tensor  = torch.tensor([SEX_MAP[sex]], dtype=torch.long).to(device)

        # ── 6. Inference ─────────────────────────────────────────────────
        with torch.no_grad():
            logits, _, _ = model(pixel_values, view_tensor, sex_tensor)

        # ── 7. Post-process ──────────────────────────────────────────────
        prob    = torch.sigmoid(logits).squeeze().item()   # scalar float
        pred    = 1 if prob >= 0.5 else 0
        finding = "Abnormal" if pred == 1 else "Normal"

        # ── 8. Save finding to predictions.json ──────────────────────────
        predictions   = {"finding": finding}
        json_filepath = os.path.join(outputDir, "predictions.json")

        with open(json_filepath, "w", encoding="utf-8") as json_file:
            json.dump(predictions, json_file, indent=4)

        # ── 9. Move JSON to fresh temp dir, return file_id ───────────────
        temp_dir_return = tempfile.mkdtemp(dir=DICOM_TEMP_PATH)
        shutil.move(json_filepath, temp_dir_return)

        return JSONResponse(content={
            "file_id": os.path.basename(temp_dir_return)
        })

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

    finally:
        # ── Clean up upload temp dir ──────────────────────────────────────
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.get("/json/{file_id}")
async def get_json_object(file_id: str):

    path     = os.path.join(DICOM_TEMP_PATH, file_id, "predictions.json")
    dir_path = os.path.join(DICOM_TEMP_PATH, file_id)

    try:
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            return data
        else:
            raise HTTPException(status_code=404, detail="File not found")

    except Exception as e:
        raise e

    finally:
        # Clean up temp dir after reading
        if os.path.exists(path):
            os.remove(path)
        if os.path.exists(dir_path) and not os.listdir(dir_path):
            os.rmdir(dir_path)