import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from src.fusion.fusion_model import FusionModel
from src.utils.dataset_loader import FusionDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def train():
    dataset = FusionDataset(
        csv_path="data/labels.csv",
        visual_dir="data/visual_features",
        text_dir="data/text_features"
    )

    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    model = FusionModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(10):
        total_loss = 0

        for visual, text, label in loader:
            visual, text, label = visual.to(DEVICE), text.to(DEVICE), label.to(DEVICE)

            optimizer.zero_grad()
            out = model(visual, text)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {total_loss:.4f}")

    torch.save(model.state_dict(), "fusion_sentiment_model.pt")

if __name__ == "__main__":
    train()
