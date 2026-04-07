import os
import glob
import json
import shutil
import tempfile
from fastapi import Form

import torch
from zipfile import ZipFile
from PIL import Image
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from transformers import AutoModel, AutoProcessor, AutoConfig

from model.model import CheXagentSigLIPBinary
from utils.utils import dicom_to_image
from src.configuration.config import DICOM_TEMP_PATH, outputDir


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
MODEL_NAME = "StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli"
CHECKPOINT = r"C:\Users\Acer\Desktop\Office\X-ray-NormalVsAbnormal\Gradio-chexAgent-TB\checkpoint\version3.pt"
dtype  = torch.float32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(DICOM_TEMP_PATH, exist_ok=True)
os.makedirs(outputDir, exist_ok=True)

VIEW_MAP = {"AP": 1, "PA": 0, "Lateral": 2}
SEX_MAP  = {"M": 0, "F": 1}


# ──────────────────────────────────────────────
# Load model ONCE at module import (not per request)
# ──────────────────────────────────────────────
print("[startup] Loading XraySigLIP processor ...")
processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

print("[startup] Loading vision encoder ...")
_config      = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
_vision_full = AutoModel.from_pretrained(
    MODEL_NAME, config=_config, trust_remote_code=True
).to(device, dtype)
vision_encoder = _vision_full.vision_model
del _vision_full                                  # free the text tower

print("[startup] Loading CheXagentSigLIPBinary checkpoint ...")
_model = CheXagentSigLIPBinary(vision_encoder=vision_encoder)
_ckpt  = torch.load(CHECKPOINT, map_location=device)
_model.load_state_dict(_ckpt)
_model.to(device).eval()
print("[startup] Model ready.")


# ──────────────────────────────────────────────
# ONE router only — do not declare this twice
# ──────────────────────────────────────────────
router = APIRouter(tags=["Abnormality Detection"])


# ──────────────────────────────────────────────
# Helper — image preprocessing
# ──────────────────────────────────────────────
def preprocess_image(image_path: str) -> torch.Tensor:
    """
    Open a PNG/JPG chest X-ray, handle 16-bit DICOM artifacts,
    convert to RGB, run through XraySigLIP processor.

    Returns pixel_values of shape (1, C, H, W) on the correct device.
    """
    image = Image.open(image_path)

    # ── Convert any mode (L, RGBA, P ...) to RGB ─────────────────────────
    image = image.convert("RGB")

    # ── XraySigLIP processor ─────────────────────────────────────────────
    inputs       = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"]            # (1, C, H, W)
    pixel_values = pixel_values.to(device, dtype)

    return pixel_values


# ──────────────────────────────────────────────
# ENDPOINT 1 — POST /predictdiseasev2/
# Step 1 of 2: upload ZIP, run inference, get file_id
# ──────────────────────────────────────────────
@router.post("/predictdiseasev2/")
async def predict_disease_v2(
    file: UploadFile = File(...),
    view: str = Form(...),
    sex: str = Form(...)
):
    """
    Upload a ZIP containing a DICOM chest X-ray.
    Runs Normal-Abnormal classification.

    Returns:
        { "file_id": "tmpXXXXXX" }

    Then call GET /json/{file_id} to get the finding.
    """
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
        output_path = os.path.splitext(dicom_path)[0] + ".png"

        # ── 4. DICOM → PNG ───────────────────────────────────────────────
        dicom_to_image(dicom_path, output_path, format="png")

        # ── 5. Preprocess image ──────────────────────────────────────────
        pixel_values = preprocess_image(output_path)   # (1, C, H, W)

        sex  = sex.capitalize()
        view_tensor = torch.tensor([VIEW_MAP[view]], dtype=torch.long).to(device)
        sex_tensor  = torch.tensor([SEX_MAP[sex]], dtype=torch.long).to(device)

        print("View:", view)
        print("Sex:", sex)

        # ── 6. Inference ─────────────────────────────────────────────────
        with torch.no_grad():
            logits, attention, pooling_attn_weights = _model(pixel_values, view_tensor, sex_tensor)
            # logits shape: (1, 1)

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


# ──────────────────────────────────────────────
# ENDPOINT 2 — GET /json/{file_id}
# Step 2 of 2: fetch finding using file_id
# ──────────────────────────────────────────────
@router.get("/json/{file_id}")
async def get_json_object(file_id: str):
    """
    Fetch Normal-Abnormal finding result using file_id returned from /predictdiseasev2/

    Returns:
        { "finding": "Normal" }
        or
        { "finding": "Abnormal" }
    """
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