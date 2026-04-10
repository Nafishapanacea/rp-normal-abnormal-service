import numpy as np
import cv2
import torch
from PIL import Image
import pydicom
from transformers import AutoProcessor
from src.configuration.config import MODEL_NAME

dtype  = torch.float32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

def dicom_to_image(dicom_path,output_path,format="png"):
    try:
        dicom=pydicom.dcmread(dicom_path)
        pixel_array = dicom.pixel_array
        
        pixel_array=(pixel_array-pixel_array.min())/(pixel_array.max()-pixel_array.min())*255
        pixel_array=pixel_array.astype(np.uint8)

        if dicom.PhotometricInterpretation=="MONOCHROME1":
            pixel_array=255-pixel_array

        if format=="jpg":
            cv2.imwrite(output_path,pixel_array)
        else:
            Image.fromarray(pixel_array).save(output_path)

    except Exception as e:
        raise RuntimeError(f"Failed to convert Dicom to {format}:{str(e)}")
    

def extract_dicom_metadata(dicom_path):
    ds = pydicom.dcmread(dicom_path)

    # Safe extraction with fallback
    sex = getattr(ds, "PatientSex", None)
    view = getattr(ds, "ViewPosition", None)

    return sex, view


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