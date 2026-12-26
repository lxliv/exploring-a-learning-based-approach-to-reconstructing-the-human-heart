"""Turn a mask into a 3D heart you can rotate in a web browser.

Hand-drawn labels:  python -m heart3d.reconstruct --patient path/to/patient001
Model's labels:     add  --model runs/best.pt
"""
import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy import ndimage
from skimage import measure

from .data import STRUCTURES, load_phase

COLOURS = {1: "#3b6fd8", 2: "#e8a33d", 3: "#d13b3b"}
OPACITY = {1: 0.6, 2: 0.35, 3: 1.0}


def surface(mask, label, spacing):
    """Triangles for one structure, measured in real millimetres."""
    volume = (mask == label).astype(np.float32)
    if not volume.any():
        return None
    # Slices are several mm apart but pixels are about 1.5 mm. Fill in the gaps
    # between slices, then blur slightly, so the surface isn't a staircase.
    stretch = spacing[2] / spacing[0]
    volume = ndimage.zoom(volume, (1, 1, stretch), order=1, mode="nearest", grid_mode=True)
    volume = ndimage.gaussian_filter(np.pad(volume, 2), 0.8)
    if volume.max() <= 0.5:
        return None
    step = (spacing[0], spacing[1], spacing[2] * mask.shape[2] / (volume.shape[2] - 4))
    vertices, faces, _, _ = measure.marching_cubes(volume, level=0.5, spacing=step)
    return vertices, faces


def heart_figure(mask, spacing, title):
    figure = go.Figure()
    for label, name in STRUCTURES.items():
        mesh = surface(mask, label, spacing)
        if mesh is None:
            continue
        v, f = mesh
        figure.add_trace(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=COLOURS[label], opacity=OPACITY[label], name=name, showlegend=True,
        ))
    # aspectmode="data" keeps 1 mm the same length in every direction
    figure.update_layout(title=title, scene_aspectmode="data", template="plotly_dark")
    return figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", required=True, type=Path)
    parser.add_argument("--model", help="use the trained model instead of the hand-drawn labels")
    parser.add_argument("--phase", choices=["ED", "ES"], default="ED")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    image, mask, spacing = load_phase(args.patient, args.phase)
    source = "hand-drawn labels"
    if args.model:
        from .predict import load_model, predict
        mask = predict(load_model(args.model), image, spacing)
        source = "model prediction"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.patient.name}_{args.phase}_{'model' if args.model else 'labels'}.html"
    heart_figure(mask, spacing, f"{args.patient.name} {args.phase}: {source}").write_html(path)
    print(f"Open {path} in your browser. Click a name in the legend to show or hide it.")


if __name__ == "__main__":
    main()
