import torch
from torch.utils.data import Dataset
import os
import pandas as pd

class FusionDataset(Dataset):
    def __init__(self, csv_path, visual_dir, text_dir):
        self.df = pd.read_csv(csv_path)
        self.visual_dir = visual_dir
        self.text_dir = text_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        base = os.path.splitext(row['image_name'])[0]

        # load visual feature
        visual = torch.load(os.path.join(self.visual_dir, base + ".pt"))

        # load text feature
        text = torch.load(os.path.join(self.text_dir, base + ".pt"))

        # convert label string → integer
        label_str = row['sentiment'].strip().lower()
        label_map = {
            "positive": 0,
            "neutral": 1,
            "negative": 2
        }
        label = label_map[label_str]

        return visual, text, torch.tensor(label, dtype=torch.long)
