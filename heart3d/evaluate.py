"""Measure the model on patients it never saw.

python -m heart3d.evaluate --data path/to/ACDC/database --model runs/best.pt
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage

from .data import STRUCTURES, load_phase, split_patients
from .predict import load_model, predict


def dice(a, b):
    """Overlap between two shapes: 1 is identical, 0 is no overlap."""
    total = a.sum() + b.sum()
    return 2 * (a & b).sum() / total if total else 1.0


def hd95(a, b, spacing):
    """How far apart the two surfaces are, in mm (ignoring the worst 5%)."""
    if not a.any() or not b.any():
        return float("nan")
    surface = lambda m: m & ~ndimage.binary_erosion(m)
    sa, sb = surface(a), surface(b)
    # distance_transform_edt gives each voxel its distance to the nearest surface voxel
    to_b = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    to_a = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([to_a, to_b]), 95))


def millilitres(mask, label, spacing):
    return (mask == label).sum() * np.prod(spacing) / 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0, help="must match training")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    _, _, test = split_patients(args.data, args.seed)
    model = load_model(args.model)
    rows, ef_errors = [], []

    for patient in test:
        volumes = {}
        for phase in ("ED", "ES"):
            image, truth, spacing = load_phase(patient, phase)
            guess = predict(model, image, spacing)
            volumes[phase] = (millilitres(truth, 3, spacing), millilitres(guess, 3, spacing))
            for label, name in STRUCTURES.items():
                a, b = guess == label, truth == label
                rows.append([patient.name, phase, name, dice(a, b), hd95(a, b, spacing)])
        # Ejection fraction: the share of blood the left ventricle pumps out each beat
        true_ef, guess_ef = (100 * (volumes["ED"][i] - volumes["ES"][i]) / volumes["ED"][i] for i in (0, 1))
        ef_errors.append(abs(true_ef - guess_ef))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient", "phase", "structure", "dice", "hd95_mm"])
        writer.writerows(rows)

    lines = [f"Test patients: {len(test)}", "", "| Structure | Dice | HD95 (mm) |", "| --- | --- | --- |"]
    for name in STRUCTURES.values():
        mine = [r for r in rows if r[2] == name]
        lines.append(f"| {name} | {np.mean([r[3] for r in mine]):.3f} | {np.nanmean([r[4] for r in mine]):.1f} |")
    lines += ["", f"Left ventricle ejection fraction, mean absolute error: {np.mean(ef_errors):.1f} points"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
