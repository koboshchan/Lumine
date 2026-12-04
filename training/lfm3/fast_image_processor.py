"""Experimental batched LFM3-VL uint8 RGB preprocessing on CPU or CUDA.

The layout and smart-resize rule follow the checkpoint's Apache-2.0
image_processing_lfm3_vl.py (Copyright 2026 The HuggingFace Team).
No tiling, thumbnail generation, attention mask or spatial_shapes exist in this
checkpoint. Images are temporally duplicated inside patches, not across frames.
CUDA bicubic uint8 rounding can differ from CPU's integer antialias kernel.
Not enabled in production. Only use server-owned, bounded decoded RGB frames.
"""
import math
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as tvF


def smart_resize(height, width, factor, min_pixels, max_pixels):
    if min(height, width) <= 0 or max(height, width) / min(height, width) > 200:
        raise ValueError("Invalid image dimensions or aspect ratio")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = (max(factor, math.floor(v / beta / factor) * factor) for v in (height, width))
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = (math.ceil(v * beta / factor) * factor for v in (height, width))
    return h, w


class FastImageProcessor:
    """Group all history frames by shape, transfer uint8 once per shape.

    Returns float32 pixel_values on the chosen device and CPU int64
    image_grid_thw, just like HF's CPU metadata. Callers control final dtype.
    Input arrays are HWC, tensors CHW or BCHW, PIL images must already be RGB.
    There is no cross-request cache. Pinned buffers are retained until transfer
    completion by PyTorch's pinned allocator event tracking.
    """
    def __init__(self, reference, device="cuda"):
        self.device = torch.device(device)
        for name in ("do_resize", "do_rescale", "do_normalize", "do_convert_rgb"):
            if not getattr(reference, name, False):
                raise ValueError("Unsupported processor setting " + name)
        if int(reference.resample) != 3:
            raise ValueError("Only checkpoint bicubic interpolation is supported")
        self.size = dict(reference.size)
        self.patch = reference.patch_size
        self.merge = reference.merge_size
        self.temporal = reference.temporal_patch_size
        self.factor = float(reference.rescale_factor)
        self.mean = torch.tensor(reference.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(reference.image_std, device=self.device).view(1, 3, 1, 1)
        # HF fuses rescaling into the mean/std, preserving operation order.
        self.mean = self.mean * (1.0 / self.factor)
        self.std = self.std * (1.0 / self.factor)
        if self.patch <= 0 or self.merge <= 0 or self.temporal <= 0:
            raise ValueError("Invalid patch configuration")

    @torch.inference_mode()
    def __call__(self, images):
        if isinstance(images, (Image.Image, np.ndarray)) or (
                isinstance(images, torch.Tensor) and images.ndim == 3):
            images = [images]
        if not 1 <= len(images) <= 32:
            raise ValueError("Expected 1..32 bounded RGB frames")
        grouped = defaultdict(list)
        total = 0
        for i, image in enumerate(images):
            if isinstance(image, Image.Image):
                if image.mode != "RGB":
                    raise ValueError("Expected decoded RGB image")
                image = np.array(image)
            if isinstance(image, np.ndarray):
                if image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError("Expected HWC RGB numpy array")
                image = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)
            if not isinstance(image, torch.Tensor) or image.dtype != torch.uint8:
                raise ValueError("Expected uint8 frames")
            if image.ndim != 3 or image.shape[0] != 3:
                raise ValueError("Expected CHW RGB tensor")
            h, w = image.shape[-2:]
            total += h * w
            if min(h, w) < 1 or max(h, w) > 4096 or total > 32 * 640 * 360:
                raise ValueError("Decoded frame pixel budget exceeded")
            if image.device.type not in ("cpu", self.device.type):
                raise ValueError("Unsupported input device")
            grouped[(h, w, image.device)].append((i, image))
        pixels, grids = [None] * len(images), [None] * len(images)
        for (h, w, _), group in grouped.items():
            batch = torch.stack([im for _, im in group])
            if self.device.type == "cuda" and batch.device.type == "cpu":
                batch = batch.pin_memory().to(self.device, non_blocking=True)
            else:
                batch = batch.to(self.device)
            rh, rw = smart_resize(h, w, self.patch * self.merge,
                                  self.size["shortest_edge"], self.size["longest_edge"])
            if rh * rw > 32 * 640 * 360:
                raise ValueError("Resized image pixel budget exceeded")
            # torchvision handles float interpolation + clamp/round on CUDA,
            # and the reference integer antialiased path on CPU.
            batch = tvF.resize(batch, [rh, rw], interpolation=tvF.InterpolationMode.BICUBIC,
                               antialias=True)
            batch = batch.float().sub_(self.mean).div_(self.std)
            gh, gw = rh // self.patch, rw // self.patch
            patches = batch.reshape(len(group), 3, gh // self.merge, self.merge,
                                    self.patch, gw // self.merge, self.merge, self.patch)
            patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
            patches = patches.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, self.temporal, -1, -1)
            patches = patches.reshape(len(group), gh * gw, 3 * self.temporal * self.patch**2)
            for j, (i, _) in enumerate(group):
                pixels[i] = patches[j]
                grids[i] = [1, gh, gw]
        return {"pixel_values": torch.cat(pixels),
                "image_grid_thw": torch.tensor(grids, dtype=torch.long)}
