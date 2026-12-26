"""Make tiny fake 'patients' (simple shapes) to check the code runs without ACDC.

python tests/make_fake_data.py fake_data
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def make_patient(folder, number, group, rng):
    name = f"patient{number:03d}"
    patient = folder / name
    patient.mkdir(parents=True, exist_ok=True)
    (patient / "Info.cfg").write_text(f"ED: 1\nES: 10\nGroup: {group}\n")
    y, x = np.mgrid[:160, :180]
    cx, cy = 90 + rng.integers(-8, 8), 80 + rng.integers(-8, 8)
    for frame, radius in ((1, 22), (10, 15)):
        mask = np.zeros((160, 180, 8), np.uint8)
        for z in range(8):
            r = radius * (1 - z / 14)
            distance = np.hypot(x - cx, y - cy)
            mask[..., z][np.hypot(x - cx + 28, y - cy) < r] = 1  # right ventricle
            mask[..., z][distance < r + 7] = 2                   # muscle ring
            mask[..., z][distance < r] = 3                       # left ventricle
        image = np.choose(mask, [40, 200, 90, 230]) + rng.normal(0, 12, mask.shape)
        affine = np.diag([1.4, 1.4, 10, 1])
        for suffix, data in (("", image.astype(np.int16)), ("_gt", mask)):
            nib.save(nib.Nifti1Image(data, affine), patient / f"{name}_frame{frame:02d}{suffix}.nii.gz")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    for i in range(1, 21):
        make_patient(root / "training", i, ["NOR", "DCM"][i % 2], rng)
