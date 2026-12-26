"""Finding, loading and preparing ACDC patients.

Two folder layouts work, so you can use either download:
  Hugging Face (mathpluscode/ACDC):  train/patient001/patient001_sax_ed.nii.gz  + train.csv
  Official ACDC:                     training/patient001/patient001_frame01.nii.gz + Info.cfg
"""
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

# The numbers used in the ground truth masks (0 is background)
STRUCTURES = {1: "Right ventricle", 2: "Heart muscle", 3: "Left ventricle"}

# Every slice is rescaled so one pixel is this many millimetres, then cut to a square
PIXEL_MM = 1.5
SIZE = 192


def find_patients(folder):
    """All patientXXX folders inside `folder`, in order."""
    return sorted(p for p in Path(folder).glob("patient*") if p.is_dir())


def read_info(patient):
    """Facts about one patient: which frames are ED and ES, and the diagnosis group."""
    config = patient / "Info.cfg"
    if config.exists():  # official layout: lines such as 'ED: 1'
        pairs = (line.split(":", 1) for line in config.read_text().splitlines() if ":" in line)
        return {key.strip(): value.strip() for key, value in pairs}

    # Hugging Face layout: one spreadsheet per split, sitting next to the split folder
    table = patient.parent.parent / f"{patient.parent.name}.csv"
    with open(table, newline="") as f:
        for row in csv.DictReader(f):
            if row["pid"] == patient.name:
                return {"ED": row["ed_frame"], "ES": row["es_frame"], "Group": row["pathology"]}
    raise ValueError(f"{patient.name} is not listed in {table}")


def load_phase(patient, phase):
    """The 3D scan at one moment ('ED' or 'ES'), its mask, and the voxel size in mm."""
    name = f"{patient.name}_sax_{phase.lower()}"
    if not (patient / f"{name}.nii.gz").exists():  # official files are numbered by frame
        name = f"{patient.name}_frame{int(read_info(patient)[phase]):02d}"
    image = nib.load(patient / f"{name}.nii.gz")
    mask = nib.load(patient / f"{name}_gt.nii.gz")
    spacing = tuple(float(s) for s in image.header.get_zooms()[:3])
    return image.get_fdata(dtype=np.float32), np.asarray(mask.dataobj).astype(np.uint8), spacing


def resized_shape(shape, spacing):
    """Height and width of a slice once its pixels are PIXEL_MM wide."""
    return tuple(int(round(shape[i] * spacing[i] / PIXEL_MM)) for i in range(2))


def centre_fit(x, height, width):
    """Crop or pad the last two dimensions around the middle."""
    dh, dw = height - x.shape[-2], width - x.shape[-1]
    # F.pad with negative numbers crops, so one call does both jobs
    return F.pad(x, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))


def prepare_image(image, spacing):
    """(H, W, slices) scan -> (slices, 1, SIZE, SIZE) tensor the network understands."""
    # MRI brightness has no fixed units, so give every scan mean 0 and spread 1
    image = (image - image.mean()) / (image.std() + 1e-6)
    x = torch.from_numpy(image).permute(2, 0, 1)[:, None]
    x = F.interpolate(x, size=resized_shape(image.shape, spacing), mode="bilinear", align_corners=False)
    return centre_fit(x, SIZE, SIZE)


def prepare_mask(mask, spacing):
    """Same steps for the mask. 'nearest' stops labels being blended into new numbers."""
    y = torch.from_numpy(mask).permute(2, 0, 1)[:, None].float()
    y = F.interpolate(y, size=resized_shape(mask.shape, spacing), mode="nearest")
    return centre_fit(y, SIZE, SIZE).long()[:, 0]


def load_volumes(patients):
    """Both labelled moments (ED = relaxed, ES = squeezed) for every patient."""
    volumes = []
    for patient in patients:
        for phase in ("ED", "ES"):
            image, mask, spacing = load_phase(patient, phase)
            volumes.append((prepare_image(image, spacing), prepare_mask(mask, spacing)))
    return volumes


def split_patients(data_dir, seed=0):
    """Split by PATIENT, so slices from one heart never appear in two groups.

    Each diagnosis group is shared out evenly. If the official testing folder
    exists it is kept for the final test; otherwise some training patients are.
    """
    data_dir = Path(data_dir)
    training = find_patients(data_dir / "training") or find_patients(data_dir / "train")
    test = find_patients(data_dir / "testing") or find_patients(data_dir / "test")

    groups = {}
    for patient in training:
        groups.setdefault(read_info(patient).get("Group", "?"), []).append(patient)

    rng = np.random.default_rng(seed)
    train, val, held_out = [], [], []
    for name in sorted(groups):
        members = [groups[name][i] for i in rng.permutation(len(groups[name]))]
        n_val = max(1, round(len(members) * 0.15))
        n_test = 0 if test else max(1, round(len(members) * 0.2))
        val += members[:n_val]
        held_out += members[n_val:n_val + n_test]
        train += members[n_val + n_test:]
    return train, val, test or held_out
