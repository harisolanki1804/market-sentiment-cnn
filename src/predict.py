import torch
import os
from PIL import Image
import easyocr
from transformers import AutoTokenizer, AutoModel
from torchvision import models, transforms

# -------------------------
# Load Fusion Model
# -------------------------
from src.fusion.fusion_model import FusionModel

device = "cuda" if torch.cuda.is_available() else "cpu"

fusion_model = FusionModel()
fusion_model.load_state_dict(torch.load("fusion_sentiment_model.pt", map_location=device))
fusion_model.to(device)
fusion_model.eval()

# -------------------------
# Load FinBERT
# -------------------------
tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
finbert = AutoModel.from_pretrained("yiyanghkust/finbert-tone").to(device)
finbert.eval()

# -------------------------
# Load MobileNetV2
# -------------------------
mobilenet = models.mobilenet_v2(pretrained=True).features.to(device)
mobilenet.eval()

img_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# -------------------------
# EasyOCR Reader
# -------------------------
reader = easyocr.Reader(['en'])

# -------------------------
# Helper: Extract Visual Features
# -------------------------
def get_visual_features(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        vis = mobilenet(img)
        vis = torch.mean(vis, dim=[2, 3])  # GAP
    return vis  # shape: [1, 1280]

# -------------------------
# Helper: Extract Text Features (FinBERT)
# -------------------------
def get_text_features(text):
    encoding = tokenizer(
        text,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=256
    ).to(device)

    with torch.no_grad():
        outputs = finbert(**encoding)
        pooled = outputs.last_hidden_state[:, 0, :]  # CLS token
    return pooled  # shape: [1, 768]

# -------------------------
# Prediction Function
# -------------------------
def predict_sentiment(image_path):
    # OCR
    result = reader.readtext(image_path, detail=0)
    extracted_text = " ".join(result)

    if extracted_text.strip() == "":
        extracted_text = "no text found"

    # Visual & Text Features
    visual = get_visual_features(image_path)
    text = get_text_features(extracted_text)

    # Fusion Model Prediction
    with torch.no_grad():
        output = fusion_model(visual, text)
        pred = torch.argmax(output, dim=1).item()

    mapping = {0: "Negative", 1: "Neutral", 2: "Positive"}
    return mapping[pred], extracted_text


if __name__ == "__main__":
    test_image = input("Enter image path: ")
    sentiment, text = predict_sentiment(test_image)

    print("\nExtracted Text:")
    print(text)
    print("\nPredicted Sentiment:", sentiment)
