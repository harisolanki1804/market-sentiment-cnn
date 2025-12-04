import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

# Paths
image_folder = "data/raw_images"
output_folder = "data/visual_features"

os.makedirs(output_folder, exist_ok=True)

# Load pretrained MobileNetV2
mobilenet = models.mobilenet_v2(pretrained=True)
mobilenet.classifier = nn.Identity()  # remove final classification layer
mobilenet.eval()

# Preprocessing
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@torch.no_grad()
def extract_features(image_path):
    img = Image.open(image_path).convert("RGB")
    img_tensor = preprocess(img).unsqueeze(0)
    features = mobilenet(img_tensor)
    return features.squeeze(0)

# Loop through all images
for image_file in tqdm(os.listdir(image_folder)):
    if image_file.lower().endswith((".jpg", ".png", ".jpeg")):
        image_path = os.path.join(image_folder, image_file)

        features = extract_features(image_path)

        torch.save(
            features,
            os.path.join(output_folder, image_file.replace(".jpg", ".pt").replace(".png", ".pt").replace(".jpeg", ".pt"))
        )

print("MobileNetV2 visual features extracted!")
