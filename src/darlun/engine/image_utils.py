"""FLUX.3 reference-image (i2i / edit) preprocessing — owned port.

Ground truth: diffusers ``main`` ``Flux3ImageProcessor``
(modular_pipelines/flux3/image_processor.py, itself mirroring the released BFL
code ``reference_canvas`` / ``prepare_reference`` / ``prepare_single_reference``
in flux-3-image-klein's pipeline). ``diffusers`` is a DEV-ONLY dependency
(oracle), so the serving path owns this math. The T1 test
(`tests/t1_arch/test_flux3_edit.py`) asserts bit-exactness of every function
here against the oracle class.

The recipe (per the oracle):

* ``fill`` (single reference — the "keep it whole" path): downscale so the
  *canvas* (size rounded UP to the token grid, clamped to [64, 4096]) fits
  under 4 MP and the sides under 4096, then reflect-pad to the canvas. The
  output defaults to the canvas size; postprocess crops back to the reference
  box (``reference_crop``).
* ``crop`` (multi reference): downscale each image past 1 MP to 1 MP, then
  resize all of them to the first image's size rounded DOWN to the token grid.

Both end in the shared VaeImageProcessor preprocess: resize (Lanczos) -> RGB
-> float32/255 -> CHW -> ``2x - 1`` ([-1, 1]).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image as PILImage

# FLUX.3 token grid: VAE 8x compression x 2x2 latent packing = 16 px/token
FLUX3_TOKEN_GRID = 16
FILL_MAX_AREA = 4 * 1024 * 1024   # single-reference canvas cap (oracle default)
CROP_MAX_AREA = 1024 * 1024       # multi-reference per-image cap (oracle default)
_MAX_SIDE = 4096
_MIN_SIDE = 64


def _resize_pil(image: PILImage.Image, height: int, width: int) -> PILImage.Image:
    """diffusers VaeImageProcessor.resize (PIL branch, default mode): Lanczos."""
    if image.size == (width, height):
        return image
    return image.resize((width, height), resample=PILImage.Resampling.LANCZOS)


def resize_if_exceeds_area(image: PILImage.Image, target_area: int = CROP_MAX_AREA) -> PILImage.Image:
    """Downscale to ``target_area`` keeping the aspect ratio (BFL prepare_reference)."""
    image_width, image_height = image.size
    pixel_count = image_width * image_height
    if pixel_count <= target_area:
        return image
    scale = math.sqrt(target_area / (image_width * image_height))
    width = int(image_width * scale)
    height = int(image_height * scale)
    return image.resize((width, height), PILImage.Resampling.LANCZOS)


def get_canvas_height_width(
    image_height: int, image_width: int, max_side: int = _MAX_SIDE, min_side: int = _MIN_SIDE
) -> tuple[int, int]:
    """The canvas of an image kept whole: size rounded UP to the token grid,
    clamped to [min_side, max_side] (BFL reference_canvas)."""
    return tuple(
        min(max_side, max(min_side, -(-side // FLUX3_TOKEN_GRID) * FLUX3_TOKEN_GRID))
        for side in (image_height, image_width)
    )


def resize_if_canvas_exceeds_area(
    image: PILImage.Image, target_area: int = FILL_MAX_AREA, max_side: int = _MAX_SIDE
) -> PILImage.Image:
    """Downscale keeping aspect ratio so the CANVAS fits under ``target_area``
    and the sides under ``max_side``. The scale is backed off by 0.5% per pass
    until the rounded-up canvas fits (oracle loop)."""
    image_width, image_height = image.size
    scale = min(1.0, math.sqrt(target_area / (image_width * image_height)), max_side / max(image.size))
    while True:
        height, width = (max(1, round(side * scale)) for side in (image_height, image_width))
        canvas_height, canvas_width = get_canvas_height_width(height, width, max_side=max_side)
        if canvas_height * canvas_width <= target_area:
            break
        scale *= 0.995
    if (width, height) == image.size:
        return image
    return _resize_pil(image, height, width)


def get_fill_region(image: PILImage.Image, height: int, width: int) -> tuple[int, int, int, int]:
    """The (left, top, right, bottom) box the image occupies once padded to
    ``height`` x ``width`` with fill mode: centered."""
    image_width, image_height = image.size
    if image_width > width or image_height > height:
        raise ValueError(
            f"fill pads the image to the given size, got a {image_width} x {image_height} image "
            f"for a {width} x {height} canvas"
        )
    left, top = (width - image_width) // 2, (height - image_height) // 2
    return left, top, left + image_width, top + image_height


def resize_and_fill(image: PILImage.Image, width: int, height: int) -> PILImage.Image:
    """Center the image within (width, height), filling with its reflection.
    Reflection excludes the edge pixel; an image smaller than one token is
    mirrored instead (oracle ``_resize_and_fill``)."""
    left, top, right, bottom = get_fill_region(image, height, width)
    if image.size == (width, height):
        return image
    padding = ((top, height - bottom), (left, width - right), (0, 0))
    mode = "reflect" if min(image.size) > FLUX3_TOKEN_GRID else "symmetric"
    return PILImage.fromarray(np.pad(np.asarray(image.convert("RGB")), padding, mode=mode))


def pil_to_tensor01(images: list[PILImage.Image]) -> torch.Tensor:
    """PIL -> (B, C, H, W) float32 in [0, 1] (diffusers pil_to_numpy +
    numpy_to_pt: /255 then CHW transpose)."""
    arr = np.stack([np.array(img).astype(np.float32) / 255.0 for img in images])
    return torch.from_numpy(arr.transpose(0, 3, 1, 2))


def center_crop(image: PILImage.Image, width: int, height: int) -> PILImage.Image:
    """Center crop to (width, height) WITHOUT resizing (oracle
    ``Flux3ImageProcessor._resize_and_crop``); regions outside the source are
    filled black by PIL, exactly like the oracle."""
    image_width, image_height = image.size
    left = (image_width - width) // 2
    top = (image_height - height) // 2
    right = left + width
    bottom = top + height
    return image.crop((left, top, right, bottom))


def preprocess_reference_images(
    images: list[PILImage.Image], resize_mode: str = "fill"
) -> tuple[list[torch.Tensor], tuple[int, int] | None]:
    """FLUX.3 reference preprocessing.

    ``images``: one or more PIL references. ``resize_mode``: ``"fill"`` keeps a
    single reference whole (canvas + reflect pad; the oracle uses this for the
    one-image edit path); ``"crop"`` downsizes each past 1 MP and resizes them
    all to the first image's size floored to the token grid.

    Returns ``(tensors, reference_crop)``: one (1, 3, H, W) float32 tensor in
    [-1, 1] per image (the VAE input), and the box of the (first) reference
    inside its padded canvas for the decode-time crop-back (``None`` in crop
    mode, exactly like the oracle).
    """
    if not images:
        raise ValueError("no reference images")
    if resize_mode == "fill":
        if len(images) > 1:
            raise ValueError("fill mode keeps ONE reference whole; use crop mode for multiple")
        img = resize_if_canvas_exceeds_area(images[0])
        if img.mode != "RGB":
            img = img.convert("RGB")
        canvas_h, canvas_w = get_canvas_height_width(img.height, img.width)
        # the crop-back box is that of the UNPADDED image inside the canvas
        # (the oracle computes it before the parent's fill-resize)
        reference_crop = get_fill_region(img, canvas_h, canvas_w)
        img = resize_and_fill(img, canvas_w, canvas_h)
        tensor = pil_to_tensor01([img])
        tensor = 2.0 * tensor - 1.0  # VaeImageProcessor.normalize
        return [tensor], reference_crop
    elif resize_mode == "crop":
        images = [resize_if_exceeds_area(img, CROP_MAX_AREA) for img in images]
        # diffusers get_default_height_width: the first image's size floored to
        # the token grid — every reference is CENTER-CROPPED to it (no resize;
        # smaller images are black-padded by the out-of-bounds crop)
        target_h, target_w = (
            s - s % FLUX3_TOKEN_GRID for s in (images[0].height, images[0].width)
        )
        tensors = []
        for img in images:
            img = center_crop(img, target_w, target_h)
            if img.mode != "RGB":
                img = img.convert("RGB")
            t = pil_to_tensor01([img])
            tensors.append(2.0 * t - 1.0)
        return tensors, None
    else:
        raise ValueError(f"resize_mode must be 'fill' or 'crop', got {resize_mode!r}")


def crop_reference(image: torch.Tensor, reference_crop: tuple[int, int, int, int] | None) -> torch.Tensor:
    """Decode-time crop-back: slice the generated image to the reference box
    inside the padded canvas (oracle Flux3ImageProcessor.postprocess)."""
    if reference_crop is None:
        return image
    left, top, right, bottom = reference_crop
    return image[..., top:bottom, left:right]
