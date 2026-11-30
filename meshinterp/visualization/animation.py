from pathlib import Path

import numpy as np
from PIL import Image

from .renderer import parse_view, render_mesh, sequence_bounds


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)
    return str(path)


def save_gif(
    path, frames, faces, view="front", size=400, fps=12, pingpong=True, bg=(1.0, 1.0, 1.0), **kwargs
):
    azimuth, elevation = parse_view(view)
    bounds = sequence_bounds(frames)
    images = [
        render_mesh(vertices, faces, azimuth, elevation, size=size, bounds=bounds, bg=bg, **kwargs)
        for vertices in frames
    ]
    if pingpong and len(images) > 2:
        images += images[-2:0:-1]
    images = [Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)) for image in images]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    return str(path)
