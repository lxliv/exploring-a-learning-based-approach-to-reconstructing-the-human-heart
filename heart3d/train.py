"""Train the U-Net.    python -m heart3d.train --data path/to/ACDC/database"""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import STRUCTURES, load_volumes, split_patients
from .model import UNet
from .predict import device


def augment(x, y):
    """Randomly turn, zoom, shift, mirror and re-light a batch.

    The network never sees exactly the same picture twice, so it can't just memorise.
    """
    n = len(x)
    rand = lambda low, high: torch.empty(n, device=x.device).uniform_(low, high)
    angle = rand(-math.pi / 6, math.pi / 6)
    zoom = rand(0.8, 1.25)
    mirror = torch.where(rand(0, 1) < 0.5, -1.0, 1.0)

    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = torch.cos(angle) * zoom * mirror
    theta[:, 0, 1] = -torch.sin(angle) * zoom
    theta[:, 1, 0] = torch.sin(angle) * zoom * mirror
    theta[:, 1, 1] = torch.cos(angle) * zoom
    theta[:, 0, 2] = rand(-0.1, 0.1)
    theta[:, 1, 2] = rand(-0.1, 0.1)

    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()

    x = x * rand(0.8, 1.2)[:, None, None, None] + rand(-0.2, 0.2)[:, None, None, None]
    return x + torch.randn_like(x) * 0.05, y


def loss_fn(logits, y):
    """Cross-entropy judges each pixel; Dice judges how well whole shapes overlap."""
    probs = logits.softmax(1)[:, 1:]
    truth = F.one_hot(y, 4).permute(0, 3, 1, 2)[:, 1:].float()
    overlap = (probs * truth).sum((0, 2, 3))
    dice = (2 * overlap + 1) / (probs.sum((0, 2, 3)) + truth.sum((0, 2, 3)) + 1)
    return F.cross_entropy(logits, y) + 1 - dice.mean()


@torch.no_grad()
def validate(model, volumes):
    """Average Dice for each structure over the validation hearts (1.0 is perfect)."""
    model.eval()
    scores = []
    for x, y in volumes:
        guess = torch.cat([model(b.to(device())).argmax(1).cpu() for b in x.split(8)])
        row = []
        for label in STRUCTURES:
            a, b = guess == label, y == label
            total = a.sum().item() + b.sum().item()
            row.append(2 * (a & b).sum().item() / total if total else 1.0)
        scores.append(row)
    model.train()
    return np.mean(scores, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="folder that contains train/ or training/")
    parser.add_argument("--out", default="runs", help="where to save the best model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train, val, test = split_patients(args.data, args.seed)
    print(f"{len(train)} training, {len(val)} validation, {len(test)} test patients")
    if not train:
        raise SystemExit("No patients found. --data must be the folder that contains train/ or training/")

    train_volumes, val_volumes = load_volumes(train), load_volumes(val)
    x_all = torch.cat([x for x, _ in train_volumes])
    y_all = torch.cat([y for _, y in train_volumes])

    model = UNet(width=args.width).to(device())
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # The learning rate rises briefly, then falls smoothly to almost zero
    steps = math.ceil(len(x_all) / args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1e-3, total_steps=steps * args.epochs)
    use_amp = device() == "cuda"  # half precision: roughly twice as fast on a GPU
    scaler = torch.amp.GradScaler(enabled=use_amp)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for batch in torch.randperm(len(x_all)).split(args.batch):
            x, y = augment(x_all[batch].to(device()), y_all[batch].to(device()))
            with torch.autocast(device(), enabled=use_amp):
                loss = loss_fn(model(x), y)
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()

        dice = validate(model, val_volumes)
        print(f"epoch {epoch:3d}  loss {total / steps:.3f}  "
              f"dice RV {dice[0]:.3f}  muscle {dice[1]:.3f}  LV {dice[2]:.3f}", flush=True)
        if dice.mean() > best:
            best = float(dice.mean())
            torch.save({"weights": model.state_dict(), "width": args.width, "seed": args.seed}, out / "best.pt")
    print(f"Best validation Dice {best:.3f}, saved to {out / 'best.pt'}")


if __name__ == "__main__":
    main()
