import os
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

print("🔥 Loading FinBERT model...")
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModel.from_pretrained("ProsusAI/finbert").to(device)
print("✔ FinBERT loaded.")

def extract_finbert_embeddings(text):
    encoded = tokenizer(text, return_tensors='pt', padding=True,
                        truncation=True, max_length=256)
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        output = model(**encoded)

    cls_embedding = output.last_hidden_state[:, 0, :].cpu().numpy().flatten()
    return cls_embedding


def process_all_text(input_folder="data/processed_text",
                     output_folder="data/text_features"):

    input_folder = os.path.abspath(input_folder)
    output_folder = os.path.abspath(output_folder)

    print(f"\n📁 Input folder: {input_folder}")
    print(f"📁 Output folder: {output_folder}")

    os.makedirs(output_folder, exist_ok=True)

    files = os.listdir(input_folder)
    print(f"📄 Found {len(files)} files in processed_text folder.")

    txt_files = [f for f in files if f.endswith(".txt")]
    print(f"📝 TXT files detected: {len(txt_files)}\n")

    if not txt_files:
        print("❌ No .txt files found. Nothing to process.")
        return

    for txt_file in tqdm(txt_files):
        print(f"→ Processing: {txt_file}")

        path = os.path.join(input_folder, txt_file)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        embedding = extract_finbert_embeddings(text)

        out_path = os.path.join(
            output_folder, txt_file.replace(".txt", ".pt")
        )
        torch.save(torch.tensor(embedding), out_path)

        print(f"✔ Saved: {out_path}")

    print("\n🎉 FinBERT text embedding extraction complete!")


if __name__ == "__main__":
    process_all_text()
