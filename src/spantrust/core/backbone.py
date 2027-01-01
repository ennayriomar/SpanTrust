"""Frozen backbones. A call returns the mean patch token of a span of blocks, [B, h, w, D] float32."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch

DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
DINOV3_VITB16 = {"timm": "vit_base_patch16_dinov3", "bytes": 342_579_728,
                 "sha256": "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"}
Span = Tuple[int, int]
SPAN: Span = (2, 9)  # first and last block, counted from 0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


class DINOv3ViTB16:
    patch, prefix = 16, 5

    def __init__(self, weights: Path, device: str = "cuda", precision: str = "fp32", span: Span = SPAN):
        import timm
        from safetensors.torch import load_file
        self.device, self.dtype, self.span = torch.device(device), DTYPES[precision], tuple(span)
        if self.device.type == "cpu" and precision != "fp32":
            raise ValueError("use fp32 on the CPU")
        if not Path(weights).is_file():
            raise SystemExit(f"no weights at {weights}: see 'Backbone weights' in README.md")
        if Path(weights).stat().st_size != DINOV3_VITB16["bytes"] or file_sha256(weights) != DINOV3_VITB16["sha256"]:
            raise SystemExit(f"{weights} is not the expected DINOv3 ViT-B/16 file (size or SHA-256 differs)")
        model = timm.create_model(DINOV3_VITB16["timm"], pretrained=False, num_classes=0, dynamic_img_size=True)
        model.load_state_dict(load_file(str(weights)), strict=True)
        if model.num_prefix_tokens != self.prefix or len(model.blocks) != 12:
            raise RuntimeError("unexpected DINOv3 ViT-B/16 architecture")
        self.model = model.eval().requires_grad_(False).to(self.device, self.dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.spans(x, [self.span])[0]

    @torch.inference_mode()
    def spans(self, x: torch.Tensor, spans: Sequence[Span]) -> List[torch.Tensor]:
        """One forward pass, several spans of blocks. Blocks after the last span are not run."""
        b, _, height, width = x.shape
        if height % self.patch or width % self.patch:
            raise ValueError(f"input {height} x {width} is not a multiple of the patch size {self.patch}")
        t, rope = self.model._pos_embed(self.model.patch_embed(x.to(self.device, self.dtype)))
        t = self.model.norm_pre(t)
        sums: List[Optional[torch.Tensor]] = [None] * len(spans)
        for i, block in enumerate(self.model.blocks[: max(last for _, last in spans) + 1]):
            t = block(t, rope=rope)
            for j, (first, last) in enumerate(spans):
                if first <= i <= last:
                    p = t[:, self.prefix:].float()
                    sums[j] = p.clone() if sums[j] is None else sums[j] + p
        shape = (b, height // self.patch, width // self.patch, -1)
        return [(s / (last - first + 1)).reshape(shape) for s, (first, last) in zip(sums, spans)]


class TinyRandom:
    """A fixed random projection of 16 x 16 patches. For tests and dry runs only: its scores mean nothing."""

    patch = 16

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        g = torch.Generator().manual_seed(0)
        self.first = (torch.randn(3 * 256, 48, generator=g) / 16).to(self.device)
        self.second = (torch.randn(48, 32, generator=g) / 4).to(self.device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        b, _, height, width = x.shape
        t = torch.nn.functional.unfold(x.to(self.device), 16, stride=16).transpose(1, 2)
        return (torch.tanh(t @ self.first) @ self.second).reshape(b, height // 16, width // 16, -1)


def build_backbone(name: str, weights, device: str, precision: str = "fp32", span: Span = SPAN):
    if name == "tiny_random":
        return TinyRandom(device)
    if name != "dinov3_vitb16":
        raise ValueError(f"unknown backbone {name!r}")
    return DINOv3ViTB16(Path(weights), device, precision, span)
