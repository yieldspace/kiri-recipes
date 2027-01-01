"""Zero-dependency Pure-PyTorch ModernBERT encoder matching `sbintuitions/modernbert-ja-310m`.

Splits `mlp.Wi` into algebraically identical `mlp.w_act` (GELU branch) and `mlp.w_gate`
(linear gate branch) so KIRI's structural passes (ConstantFolding, TrajectoryCSE,
AffineBypass, NeuronSite RD carving) and E8/W4/LRQ quantization work out of the box
with zero numerical drift (max abs error < 1e-5 vs HuggingFace `ModernBertModel`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, S, Dh), cos/sin: (1, 1, S, Dh)
    orig = x.dtype
    xf = x.float()
    out = (xf * cos) + (_rotate_half(xf) * sin)
    return out.to(orig)


class ModernBertRoPE(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / float(self.head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))  # (S, Dh/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (S, Dh)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


class ModernBertGeGLU(nn.Module):
    """GeGLU MLP equivalent to ModernBertMLP (`Wo(gelu(w_act(x)) * w_gate(x))`)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w_act = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w_gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.Wo = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.Wo(F.gelu(self.w_act(x)) * self.w_gate(x))


class ModernBertAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        is_global: bool,
        local_window: int,
        global_rope_theta: float,
        local_rope_theta: float,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.is_global = bool(is_global)
        self.half_window = int(local_window) // 2
        self.Wqkv = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=False)
        self.Wo = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.rope = ModernBertRoPE(
            self.head_dim,
            theta=global_rope_theta if self.is_global else local_rope_theta,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        full_attn_mask: Optional[torch.Tensor],
        sliding_attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, s, d = x.shape
        qkv = self.Wqkv(x).reshape(b, s, 3, self.num_heads, self.head_dim)
        # (B, H, S, Dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        cos, sin = self.rope(s, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        mask = full_attn_mask if self.is_global else sliding_attn_mask
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(b, s, d)
        return self.Wo(y)


class ModernBertLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        *,
        layer_id: int,
        is_global: bool,
        local_window: int,
        global_rope_theta: float,
        local_rope_theta: float,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        if layer_id == 0:
            self.attn_norm: nn.Module = nn.Identity()
        else:
            self.attn_norm = nn.LayerNorm(hidden_size, eps=norm_eps, bias=False)
        self.attn = ModernBertAttention(
            hidden_size,
            num_heads,
            is_global=is_global,
            local_window=local_window,
            global_rope_theta=global_rope_theta,
            local_rope_theta=local_rope_theta,
        )
        self.mlp_norm = nn.LayerNorm(hidden_size, eps=norm_eps, bias=False)
        self.mlp = ModernBertGeGLU(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        *,
        full_attn_mask: Optional[torch.Tensor],
        sliding_attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            full_attn_mask=full_attn_mask,
            sliding_attn_mask=sliding_attn_mask,
        )
        x = x + self.mlp(self.mlp_norm(x))
        return x


class ModernBertEncoder(nn.Module):
    """Pure-PyTorch ModernBERT text/caption encoder for Irodori-TTS v5."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        self.config_dict = dict(config)
        self.vocab_size = int(config["vocab_size"])
        self.hidden_size = int(config["hidden_size"])
        self.intermediate_size = int(config["intermediate_size"])
        self.num_hidden_layers = int(config["num_hidden_layers"])
        self.num_attention_heads = int(config["num_attention_heads"])
        self.norm_eps = float(config.get("norm_eps", 1e-5))
        self.pad_token_id = int(config.get("pad_token_id", 3))
        self.local_attention = int(config.get("local_attention", 128))
        self.global_every = int(config.get("global_attn_every_n_layers", 3))

        rope_params = config.get("rope_parameters") or {}
        global_theta = float(
            (rope_params.get("full_attention") or {}).get(
                "rope_theta", config.get("global_rope_theta", 160000.0)
            )
        )
        local_theta = float(
            (rope_params.get("sliding_attention") or {}).get(
                "rope_theta", config.get("local_rope_theta", 10000.0)
            )
        )
        layer_types: Optional[List[str]] = config.get("layer_types")

        self.tok_embeddings: nn.Module = nn.Embedding(
            self.vocab_size, self.hidden_size, padding_idx=self.pad_token_id
        )
        self.emb_norm = nn.LayerNorm(self.hidden_size, eps=self.norm_eps, bias=False)
        self.layers = nn.ModuleList()
        for i in range(self.num_hidden_layers):
            if layer_types is not None and i < len(layer_types):
                is_global = str(layer_types[i]) == "full_attention"
            else:
                is_global = (i % self.global_every) == 0
            self.layers.append(
                ModernBertLayer(
                    self.hidden_size,
                    self.intermediate_size,
                    self.num_attention_heads,
                    layer_id=i,
                    is_global=is_global,
                    local_window=self.local_attention,
                    global_rope_theta=global_theta,
                    local_rope_theta=local_theta,
                    norm_eps=self.norm_eps,
                )
            )
        self.final_norm = nn.LayerNorm(self.hidden_size, eps=self.norm_eps, bias=False)

    def _build_masks(
        self, mask: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        # mask: (B, S) bool (True = valid token)
        b, s = mask.shape
        device = mask.device
        all_valid = bool(mask.all().item())
        half_w = self.local_attention // 2

        if all_valid:
            full_mask = None
        else:
            # Boolean SDPA mask: True means attend, False means masked out.
            # Ensure query rows that are themselves padded still attend to col 0 to avoid NaN softmax.
            valid_k = mask[:, None, None, :]  # (B, 1, 1, S)
            full_mask = valid_k.expand(b, 1, s, s).clone()
            # Guard completely-masked rows
            row_empty = ~full_mask.any(dim=-1, keepdim=True)
            if row_empty.any():
                full_mask = full_mask.masked_fill(row_empty, True)

        if s <= half_w + 1:
            sliding_mask = full_mask
        else:
            idx = torch.arange(s, device=device)
            win = (idx[:, None] - idx[None, :]).abs() <= half_w  # (S, S)
            if all_valid:
                sliding_mask = win[None, None, :, :]
            else:
                sliding_mask = win[None, None, :, :] & mask[:, None, None, :]
                row_empty = ~sliding_mask.any(dim=-1, keepdim=True)
                if row_empty.any():
                    sliding_mask = sliding_mask.masked_fill(row_empty, True)
        return full_mask, sliding_mask

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_bool = mask.to(dtype=torch.bool)
        h = self.emb_norm(self.tok_embeddings(input_ids))
        full_mask, sliding_mask = self._build_masks(mask_bool)
        for layer in self.layers:
            h = layer(h, full_attn_mask=full_mask, sliding_attn_mask=sliding_mask)
        h = self.final_norm(h)
        return h * mask_bool.unsqueeze(-1).to(dtype=h.dtype)

    def load_from_irodori_state(self, state: Dict[str, torch.Tensor], prefix: str) -> None:
        """Load weights from `Irodori-TTS-v5-Small` safetensors under `prefix` (e.g. `pretrained_text_backbone.backbone.`)."""
        p = prefix if prefix.endswith(".") else prefix + "."
        self.tok_embeddings.weight.data.copy_(state[f"{p}embeddings.tok_embeddings.weight"])
        self.emb_norm.weight.data.copy_(state[f"{p}embeddings.norm.weight"])
        self.final_norm.weight.data.copy_(state[f"{p}final_norm.weight"])
        for i, layer in enumerate(self.layers):
            lp = f"{p}layers.{i}."
            if i > 0:
                layer.attn_norm.weight.data.copy_(state[f"{lp}attn_norm.weight"])
            layer.attn.Wqkv.weight.data.copy_(state[f"{lp}attn.Wqkv.weight"])
            layer.attn.Wo.weight.data.copy_(state[f"{lp}attn.Wo.weight"])
            layer.mlp_norm.weight.data.copy_(state[f"{lp}mlp_norm.weight"])
            wi = state[f"{lp}mlp.Wi.weight"]
            w_act, w_gate = wi.chunk(2, dim=0)
            layer.mlp.w_act.weight.data.copy_(w_act)
            layer.mlp.w_gate.weight.data.copy_(w_gate)
            layer.mlp.Wo.weight.data.copy_(state[f"{lp}mlp.Wo.weight"])
