import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from trainlens import on_batch_elements
from trainlens.decorators import trace_step

SEED = 42
INPUT_DIM = 1024
HIDDEN_DIM = 2048
NUM_CLASSES = 10
NUM_SAMPLES = int(os.getenv("TRAINLENS_DEMO_SAMPLES", "4096"))
BATCH_SIZE = int(os.getenv("TRAINLENS_DEMO_BATCH_SIZE", "64"))
MAX_STEPS = int(os.getenv("TRAINLENS_DEMO_STEPS", "120"))
SLEEP_PER_SAMPLE = float(os.getenv("TRAINLENS_DEMO_SLEEP_PER_SAMPLE", "0.012"))


class SlowSyntheticDataset(Dataset):
    def __init__(self, num_samples: int):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        time.sleep(SLEEP_PER_SAMPLE)
        x = torch.randn(INPUT_DIM)
        y = torch.randint(0, NUM_CLASSES, (1,), dtype=torch.long).item()
        return x, y


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"broken_train.py running on {device}")
    print(f"sleep per sample: {SLEEP_PER_SAMPLE:.3f}s")

    loader = DataLoader(
        SlowSyntheticDataset(NUM_SAMPLES),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    model = TinyClassifier().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    step = 0
    while step < MAX_STEPS:
        for batch_x, batch_y in loader:
            step += 1
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with trace_step(model):
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

            on_batch_elements(step=step, element_count=int(batch_x.numel()))

            if step % 20 == 0:
                print(f"step {step:04d} loss={loss.item():.4f}")
            if step >= MAX_STEPS:
                break

    print("Done. This run intentionally simulates a slow input pipeline.")


if __name__ == "__main__":
    main()

