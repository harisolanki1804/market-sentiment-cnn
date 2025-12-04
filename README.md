# **CNN + FINBERT Based Market Sentiment Analysis from Financial News Screenshots**

This project implements a **multi-modal sentiment analysis pipeline** for financial news **screenshots**, combining:

- **EasyOCR** → Extract noisy text
- **Text Cleaning** → Preprocess for NLP
- **FinBERT** → Finance-specific sentiment embeddings
- **MobileNetV2 CNN** → Visual feature extraction
- **Fusion Model (PyTorch)** → Visual + Text fusion for sentiment classification
- **Final Prediction** → Output POSITIVE / NEGATIVE / NEUTRAL

Traditional sentiment models work only on clean text.
This model improves reliability when the input is a **screenshot with noise, distortions, and mixed layouts**.

# **📌 PROJECT WORKFLOW**

### **1. Preprocessing**

- Load financial screenshot
- Resize, normalize (for CNN)
- Clean OCR text (lowercase, remove symbols, remove extra whitespace)

### **2. OCR Text Extraction (EasyOCR)**

Extracts text from screenshot images:

- Handles noise
- Works across fonts and backgrounds
  Output → `processed_text/*.txt`

### **3. FinBERT Text Feature Extraction**

For each extracted `*.txt` file:

- Tokenize text
- Generate embeddings using **FinBERT**
- Save vector embedding
  Output → `text_features/*.pt`

### **4. MobileNetV2 Visual Feature Extraction**

For each image:

- Load RGB image
- Pass through MobileNetV2 without classifier (`features` only)
- Save 1280-dim visual feature vector
  Output → `visual_features/*.pt`

### **5. Fusion Dataset Preparation**

A CSV file matches:

- image filename
- visual feature file
- text feature file
- label (0=neg, 1=neu, 2=pos)

### **6. Fusion Training (PyTorch)**

Text + Visual embeddings are concatenated and passed to:

- Dense layers
- Softmax classifier
  Output → `fusion_sentiment_model.pt`

### **7. Inference on New Images**

A full pipeline:
OCR → text_clean → FinBERT → MobileNet → Fusion model → Sentiment

# **📌 TECHNOLOGY STACK**

### **Languages**

- Python 3.10+

### **Deep Learning**

- PyTorch → model building + training
- Transformers (HuggingFace) → FinBERT

### **Computer Vision**

- TorchVision → MobileNet model & transforms

### **OCR**

- EasyOCR

### **Utilities**

- Pandas (CSV handling)
- tqdm (progress bar)
- Pillow (image loading)

# **📦 REQUIRED PYTHON PACKAGES**

| Package        | Use                           |
| -------------- | ----------------------------- |
| `easyocr`      | Extract text from screenshots |
| `torch`        | Deep learning core            |
| `torchvision`  | Pretrained MobileNetV2        |
| `transformers` | FinBERT tokenizer + model     |
| `pandas`       | Dataset CSV handling          |
| `tqdm`         | CLI progress bar              |
| `pillow`       | Image processing              |
| `scikit-learn` | (Optional) train/test split   |

# **📁 PROJECT STRUCTURE**

project/
│
├── data/
│ ├── processed_text/
│ │ ├── image-01.txt
│ │ ├── image-02.txt
│ │ ├── image-03.txt
│ │ └── and so on till the last image file in data/raw_images
│ ├── raw_images/
│ │ ├── image-01.png / image-01.jpg / image-01.jpeg
│ │ ├── image-02.png / image-02.jpg / image-02.jpeg
│ │ ├── image-03.png / image-03.jpg / image-03.jpeg
│ │ └── and so till the last image file in this folder
│ ├── text_features/
│ │ ├── image-01.pt
│ │ ├── image-02.pt
│ │ ├── image-03.pt
│ │ └── and so on till the last .txt file in data/processed_text
│ ├── Visual_features/
│ │ ├── image-01.pt
│ │ ├── image-02.pt
│ │ ├── image-03.pt
│ │ └── and so on till the last image file in data/raw_images
│ └── labels.csv (Contains the list of all the images along with their sentiment labels - Negative/Positive/Neutral)
│  
├── src/
│ ├── finbert/
│ │ └── finbert_features.py
│ ├── fusion/
│ │ └── fusion_model.py
│ ├── ocr/
│ │ └── extract_text.py
│ ├── training/
│ │ └── train_fusion.py
│ ├── utils/
│ │ ├── text_cleaner.py
│ │ └── dataset_loader.py
│ ├── vision/
│ │ └── mobilenet_features.py
│ └── predict.py
│
└── fusion_sentiment_model.pt # Final saved model

# **📌 DESCRIPTION OF ALL PYTHON FILES**

| File                      | Purpose                                              |
| ------------------------- | ---------------------------------------------------- |
| **extract_text.py**       | Runs EasyOCR on all images → saves `.txt`            |
| **text_cleaner.py**       | Lowercasing, punctuation removal, whitespace cleanup |
| **finbert_features.py**   | Converts `.txt` into FinBERT embeddings (`.pt`)      |
| **mobilenet_features.py** | Extracts CNN visual features (`.pt`)                 |
| **dataset_loader.py**     | Loads visual/text features + labels for training     |
| **train_text.py**         | (Optional) train only FinBERT classifier             |
| **train_visual.py**       | (Optional) train only CNN classifier                 |
| **train_fusion.py**       | Trains combined multi-modal fusion classifier        |
| **predict.py**            | Full pipeline for predicting sentiment of new images |

---

# **📁 GENERATED FILE TYPES**

### **1️⃣ `.txt` files (processed_text/)**

- Output from EasyOCR
- Cleaned text stored for each screenshot
- Used as input to FinBERT

### **2️⃣ `.pt` files (text_features/)**

- FinBERT embedding tensor
- Shape: `(768,)`

### **3️⃣ `.pt` files (visual_features/)**

- MobileNetV2 embedding tensor
- Shape: `(1280,)`

### **4️⃣ `fusion_model.pth`**

- Final trained fusion model

# **📌 TRAINING SEQUENCE**

Run these in order:

### 1. **Extract text**

py -m src.ocr.extract_text

### 2. **Generate FinBERT text embeddings**

py -m src.text.finbert_features

### 3. **Generate MobileNetV2 visual embeddings**

py -m src.vision.mobilenet_features

### 4. **Prepare data.csv**

Contains:
filename,label
image-1.jpg,0
image-2.jpg,2

### 5. **Train the fusion model**

py -m src.training.train_fusion

# **📌 RUN INFERENCE ON ANY NEW IMAGE**

py -m src.predict --image "path/to/news_image.jpg"

Enter image path: D:/Hari/test/image12.jpg

Extracted Text:
"Stocks fall after inflation fears..."

Predicted Sentiment: Negative

# **📌 PROJECT OUTCOME**

✔ Handles screenshots, not just clean text
✔ Robust to noise, clutter, logo, watermark
✔ Multi-modal learning improves accuracy
✔ End-to-end pipeline automates sentiment extraction
