"""Bounded server-owned image feature LRU for the public vLLM embedding API.

Cache scope is one immutable checkpoint/processor and one serialized backend.
Never use untrusted client IDs as content identity. Resolution is part of the
key, so promotion to a thumbnail is a real miss. CUDA timing belongs outside
this class with synchronization, including hash, transfers, fill and assembly.
"""
import hashlib
from collections import OrderedDict

import torch


class VisionCache:
    def __init__(self, preprocessor, encode, max_bytes=128 * 1024**2):
        self.preprocessor, self.encode = preprocessor, encode
        self.max_bytes = max_bytes
        self.items = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def clear(self):
        self.items.clear()
        self.bytes = self.hits = self.misses = 0

    @torch.inference_mode()
    def __call__(self, images, *, cache=True):
        if not 1 <= len(images) <= 32:
            raise ValueError("Expected 1..32 images")
        keys = []
        for im in images:
            if im.mode != "RGB" or im.size not in ((640, 360), (320, 180)):
                raise ValueError("Expected immutable server-owned RGB frame")
            keys.append((im.size, hashlib.sha256(im.tobytes()).digest()))
        found, missing, unique = {}, [], {}
        for key, im in zip(keys, images):
            if cache and key in self.items:
                self.hits += 1
                self.items.move_to_end(key)
                found[key] = self.items[key][0]
            elif key not in unique:
                unique[key] = im
                missing.append(key)
                self.misses += 1
        if missing:
            batch = self.preprocessor([unique[k] for k in missing])
            grid = batch["image_grid_thw"]
            sizes = (grid.prod(-1) // self.preprocessor.merge**2).tolist()
            features = self.encode(batch)
            if features.ndim != 2 or features.shape[0] != sum(sizes):
                raise ValueError("Encoder returned invalid embedding shape")
            # CPU tensors are compatible with vLLM's multiprocess public API.
            # This is a real D2H copy, counted in caller wallclock measurements.
            parts = features.to("cpu").split(sizes)
            for key, part, shape in zip(missing, parts, grid):
                part = part.clone()
                found[key] = (part, shape.clone())
                size = part.numel() * part.element_size() + shape.numel() * shape.element_size()
                if cache and size <= self.max_bytes:
                    self.items[key] = (found[key], size)
                    self.bytes += size
                    while self.bytes > self.max_bytes:
                        _, (_, old_size) = self.items.popitem(last=False)
                        self.bytes -= old_size
        embeds = torch.cat([found[k][0] for k in keys])
        grid = torch.stack([found[k][1] for k in keys])
        if not torch.isfinite(embeds).all():
            raise ValueError("Nonfinite image embeddings")
        return {"image_embeds": embeds, "image_grid_thw": grid}
