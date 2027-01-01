"""E8 Lattice (`SeedVQ`) quantized drop-in replacement for `nn.Embedding`.

Compresses large vocabulary tables (e.g., ModernBERT `102,414 x 768` = 314.6 MB FP32)
to 2.0 bpw (~21.1 MB, 14.9x smaller) or 1.5 bpw (~16.2 MB, 19.4x smaller) while
decoding ONLY the unique token IDs present in each forward pass (< 0.1 ms).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from kiri.seed_vq import SeedVQLinear, SeedVQSpec, encode_seed_vq_block_obq


class SeedVQEmbedding(nn.Module):
    """On-the-fly E8 Voronoi lattice quantized embedding (`e8_2p0` / `e8_1p5` / `e8_1p0`)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        spec: SeedVQSpec,
        codes: torch.Tensor,
        scales: torch.Tensor,
        scale_row: Optional[torch.Tensor] = None,
        padding_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.spec = spec
        self.padding_idx = padding_idx
        self.register_buffer("codes", codes.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        if scale_row is not None:
            self.register_buffer("scale_row", scale_row.detach().to(torch.float16).contiguous())
        else:
            self.scale_row = None

    @classmethod
    def from_embedding(
        cls,
        emb: nn.Embedding,
        spec: SeedVQSpec,
        *,
        chunk_rows: int = 8192,
        device: Optional[torch.device] = None,
    ) -> "SeedVQEmbedding":
        w = emb.weight.detach()
        dev = device if device is not None else w.device
        v_sz, d = int(w.shape[0]), int(w.shape[1])
        c_parts = []
        s_parts = []
        sr_parts = []
        for r0 in range(0, v_sz, chunk_rows):
            r1 = min(v_sz, r0 + chunk_rows)
            sub = w[r0:r1].to(device=dev, dtype=torch.float32)
            res = encode_seed_vq_block_obq(sub, spec, scale_refit_sweeps=2)
            sl = SeedVQLinear.from_encode_result(res, d, r1 - r0, spec, bias=None)
            c_parts.append(sl.codes.detach().cpu())
            s_parts.append(sl.scales.detach().cpu())
            if getattr(sl, "scale_row", None) is not None:
                sr_parts.append(sl.scale_row.detach().cpu())
        codes_all = torch.cat(c_parts, dim=0).to(dev).contiguous()
        scales_all = torch.cat(s_parts, dim=0).to(dev).contiguous()
        sr_all = torch.cat(sr_parts, dim=0).to(dev).contiguous() if sr_parts else None
        return cls(
            v_sz,
            d,
            spec,
            codes=codes_all,
            scales=scales_all,
            scale_row=sr_all,
            padding_idx=emb.padding_idx,
        )

    def _apply(self, fn):
        c0 = self._buffers.get("codes")
        s0 = self._buffers.get("scales")
        sr0 = self._buffers.get("scale_row")
        self._buffers["codes"] = None
        self._buffers["scales"] = None
        if "scale_row" in self._buffers:
            self._buffers["scale_row"] = None
        try:
            res = super()._apply(fn)
        finally:
            ref_dev = fn(torch.empty(0, device=c0.device, dtype=torch.float32)).device
            self._buffers["codes"] = c0.to(device=ref_dev, dtype=torch.uint8)
            s_dt = torch.uint8 if self.spec.scale_quant == "uint8_row" else self.spec.scale_dtype
            self._buffers["scales"] = s0.to(device=ref_dev, dtype=s_dt)
            if sr0 is not None:
                self._buffers["scale_row"] = sr0.to(device=ref_dev, dtype=torch.float16)
        return res

    def physical_bytes(self) -> int:
        tot = int(self.codes.numel() * self.codes.element_size())
        tot += int(self.scales.numel() * self.scales.element_size())
        if self.scale_row is not None:
            tot += int(self.scale_row.numel() * self.scale_row.element_size())
        return tot

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat = input_ids.reshape(-1).long().clamp(0, self.num_embeddings - 1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        c_sub = self.codes[uniq]
        s_sub = self.scales[uniq]
        sr_sub = self.scale_row[uniq] if self.scale_row is not None else None
        # Decode ONLY the unique rows via SeedVQLinear's exact dequantization path
        tmp = SeedVQLinear(
            in_features=self.embedding_dim,
            out_features=int(uniq.numel()),
            spec=self.spec,
            codes=c_sub,
            scales=s_sub,
            scale_row=sr_sub,
            bias=None,
        )
        w_uniq = tmp.dequantize_weight(dtype=torch.float32)  # (U, D)
        out = w_uniq[inv].reshape(*orig_shape, self.embedding_dim)
        return out
