import torch

DICOM_TEMP_PATH = '/tmp/dicom_uploads'
outputDir       = 'outputs'

MODEL_NAME = "StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli"
CHECKPOINT = r"C:\Users\Acer\Desktop\Office\X-ray-NormalVsAbnormal\Gradio-chexAgent-TB\checkpoint\version3.pt"
dtype  = torch.float32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VIEW_MAP = {"AP": 1, "PA": 0, "Lateral": 2}
SEX_MAP  = {"M": 0, "F": 1}