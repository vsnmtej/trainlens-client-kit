import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from trainlens import on_batch_elements
from trainlens.decorators import trace_step

SEED = 42
INPUT_DIM = 1024
HIDDEN_DIM = 2048
NUM_CLASSES = 10
NUM_SAMPLES = int(os.getenv("TRAINLENS_DEMO_SAMPLES", "4096"))
BATCH_SIZE = int(os.getenv("TRAINLENS_DEMO_BATCH_SIZE", "64"))
MAX_STEPS = int(os.getenv("TRAINLENS_DEMO_STEPS", "120"))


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
    print(f"fixed_train.py running on {device}")

    x = torch.randn(NUM_SAMPLES, INPUT_DIM)
    y = torch.randint(0, NUM_CLASSES, (NUM_SAMPLES,))
    loader = DataLoader(
        TensorDataset(x, y),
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

    print("Done. This comparison run removes the artificial input stall.")


if __name__ == "__main__":
    main()

