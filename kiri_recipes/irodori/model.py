"""Zero-dependency Pure-PyTorch Irodori-TTS-v5-Small (`TextToLatentRFDiT`) adapter for KIRI.

Supports ALL v5 features with 1:1 numerical parity against `Aratako/Irodori-TTS`:
  1. Voice Design (text + voice caption)
  2. Voice Cloning (text + reference audio up to 120s)
  3. Style Control (style caption, independent or combined with cloning/design)
  4. Tag Control (free-form `[...]` tags & scoped `<whisper>`/`<emphasis>`/... tags with dedicated CFG)
  5. Continuation (preceding audio prefix on a shared rotary frame time axis)
  6. Tag-aware Duration Predictor (automatic frame-count prediction)
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri_recipes.irodori.modernbert import ModernBertEncoder

CONDITION_NAMES = ("text", "speaker", "voice", "style")
DURATION_MAX_LOG_RATE = 3.0
FRAMES_PER_SECOND = 25

BRACKET_OPEN = 1
BRACKET_CLOSE_FIRST = 2
BRACKET_INSIDE_AFTER = 4
BRACKET_SELF_CLOSED = 8

_SCOPED_TAG_RE = re.compile(r"</?(?:whisper|emphasis|soft|fast|slow|stress|forceful)>")
_FREEFORM_TAG_RE = re.compile(r"\[[^\]]*\]")


# ---------------------------------------------------------------------------
# Basic layers & rotary helpers
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int | Tuple[int, ...], eps: float = 1e-5) -> None:
        super().__init__()
        if isinstance(dim, int):
            dim = (dim,)
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(orig)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class LowRankAdaLN(nn.Module):
    def __init__(self, model_dim: int, rank: int, eps: float = 1e-5) -> None:
        super().__init__()
        rank = max(1, min(int(rank), int(model_dim)))
        self.eps = float(eps)
        self.shift_down = nn.Linear(model_dim, rank, bias=False)
        self.scale_down = nn.Linear(model_dim, rank, bias=False)
        self.gate_down = nn.Linear(model_dim, rank, bias=False)
        self.shift_up = nn.Linear(rank, model_dim, bias=True)
        self.scale_up = nn.Linear(rank, model_dim, bias=True)
        self.gate_up = nn.Linear(rank, model_dim, bias=True)

    def modulation(self, cond_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shift, scale, gate = cond_embed.chunk(3, dim=-1)
        shift = self.shift_up(self.shift_down(F.silu(shift))) + shift
        scale = self.scale_up(self.scale_down(F.silu(scale))) + scale
        gate = self.gate_up(self.gate_down(F.silu(gate))) + gate
        return shift, scale, torch.tanh(gate)

    def forward(self, x: torch.Tensor, cond_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = self.modulation(cond_embed)
        orig = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        xf = xf * (1.0 + scale.float()) + shift.float()
        return xf.to(orig), gate


def get_timestep_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = 1000.0 * torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timestep.device, dtype=torch.float32) / half
    )
    args = timestep[:, None].float() * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(timestep.dtype)


def rotary_interleaved(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Interleaved rotary embedding for `(B, S, H, Dh)` with per-row `positions (B, S)`."""
    dim = x.shape[-1]
    inv = 10000.0 ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / float(dim))
    angle = positions.float()[:, :, None] * inv
    cos = angle.cos()[:, :, None, :]
    sin = angle.sin()[:, :, None, :]
    xf = x.float()
    a, b = xf[..., 0::2], xf[..., 1::2]
    out = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
    return out.to(x.dtype)


def half_rotary(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-2)
    return torch.cat((rotary_interleaved(a, positions), b), dim=-2)


def patch_sequence_with_mask(
    seq: torch.Tensor, mask: torch.Tensor, patch_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, dim = seq.shape
    seq = seq.masked_fill(~mask.unsqueeze(-1), 0)
    padding = (-seq_len) % patch_size if seq_len else patch_size
    if padding > 0:
        seq = F.pad(seq, (0, 0, 0, padding))
        mask = F.pad(mask, (0, padding))
    return (
        seq.reshape(bsz, -1, dim * patch_size),
        mask.reshape(bsz, -1, patch_size).any(dim=-1),
    )


def masked_mean(state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.unsqueeze(-1).to(dtype=state.dtype)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (state * mask_f).sum(dim=1) / denom


def prepend_masked_mean_token(
    state: torch.Tensor, mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    mask_f = mask.unsqueeze(-1).to(dtype=state.dtype)
    denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_token = (state * mask_f).sum(dim=1, keepdim=True) / denom
    has_any = mask.any(dim=1, keepdim=True)
    return torch.cat([mean_token, state], dim=1), torch.cat([has_any, mask], dim=1)


# ---------------------------------------------------------------------------
# Conditions & Guidance
# ---------------------------------------------------------------------------


@dataclass
class Conditions:
    text: torch.Tensor
    text_mask: torch.Tensor
    speaker: torch.Tensor
    speaker_mask: torch.Tensor
    voice: torch.Tensor
    voice_mask: torch.Tensor
    style: torch.Tensor
    style_mask: torch.Tensor
    prefix: torch.Tensor
    prefix_mask: torch.Tensor
    prefix_positions: torch.Tensor
    target_start: torch.Tensor

    def drop(self, name: str, rows: Optional[torch.Tensor] = None) -> "Conditions":
        key = name + "_mask"
        mask = getattr(self, key).clone()
        if rows is None:
            mask.zero_()
        else:
            mask[rows] = False
        return replace(self, **{key: mask})

    def to(self, device: torch.device) -> "Conditions":
        return Conditions(**{f.name: getattr(self, f.name).to(device=device) for f in fields(self)})

    @classmethod
    def cat(cls, parts: Sequence["Conditions"]) -> "Conditions":
        return cls(**{f.name: torch.cat([getattr(p, f.name) for p in parts], dim=0) for f in fields(cls)})


@dataclass(frozen=True)
class CfgGuidance:
    scale_text: float = 3.0
    scale_speaker: float = 5.0
    scale_voice: float = 3.0
    scale_style: float = 5.0
    scale_tag: float = 5.0
    min_t: float = 0.5
    max_t: float = 1.0
    min_t_voice: float = 0.7
    min_t_style: float = 0.7
    min_t_tag: float = 0.7

    @property
    def tag_start(self) -> float:
        return max(float(self.min_t_tag), float(self.min_t))

    @property
    def needs_tag_branch(self) -> bool:
        text = max(0.0, self.scale_text)
        later = text > 0 and self.min_t_tag > self.min_t
        return self.scale_tag != text or later


# ---------------------------------------------------------------------------
# Sub-modules: Projectors, LatentEncoder, DurationPredictor, JointAttention, DiffusionBlock
# ---------------------------------------------------------------------------


class PretrainedConditionProjector(nn.Module):
    def __init__(
        self,
        backbone_dim: int,
        output_dim: int,
        *,
        hidden_ratio: float = 2.0,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.projector = nn.Linear(backbone_dim, output_dim, bias=True)
        hidden_dim = max(1, int(round(output_dim * float(hidden_ratio))))
        self.residual_norm = RMSNorm(backbone_dim, eps=norm_eps)
        self.residual_up = nn.Linear(backbone_dim, hidden_dim, bias=True)
        self.residual_down = nn.Linear(hidden_dim, output_dim, bias=True)

    def project(self, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        projected = self.projector(state)
        residual = self.residual_down(F.silu(self.residual_up(self.residual_norm(state))))
        return (projected + residual) * mask.unsqueeze(-1).to(dtype=projected.dtype)

    def forward(self, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.project(state, mask)


class LatentSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm((self.heads, self.head_dim), eps=norm_eps)
        self.k_norm = RMSNorm((self.heads, self.head_dim), eps=norm_eps)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q = rotary_interleaved(self.q_norm(self.wq(x).reshape(b, s, self.heads, self.head_dim)), positions)
        k = rotary_interleaved(self.k_norm(self.wk(x).reshape(b, s, self.heads, self.head_dim)), positions)
        v = self.wv(x).reshape(b, s, self.heads, self.head_dim)
        gate = self.gate(x)

        if bool(mask.all().item()):
            attn_mask = None
        else:
            attn_mask = mask[:, None, None, :].expand(b, 1, s, s).clone()
            empty = ~attn_mask.any(dim=-1, keepdim=True)
            if empty.any():
                attn_mask = attn_mask.masked_fill(empty, True)

        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask
        )
        y = y.transpose(1, 2).reshape(b, s, d) * torch.sigmoid(gate)
        return self.wo(y)


class LatentEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(dim, eps=norm_eps)
        self.attention = LatentSelfAttention(dim, heads, norm_eps=norm_eps)
        self.mlp_norm = RMSNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), mask, positions)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class LatentEncoder(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        dim: int,
        layers: int,
        heads: int,
        mlp_ratio: float,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim, bias=True)
        self.blocks = nn.ModuleList(
            LatentEncoderBlock(dim, heads, mlp_ratio, norm_eps=norm_eps) for _ in range(layers)
        )

    def forward(self, latent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, s, _ = latent.shape
        mask_bool = mask.to(dtype=torch.bool)
        positions = torch.arange(s, device=latent.device).unsqueeze(0).expand(b, s)
        x = self.in_proj(latent) * mask_bool.unsqueeze(-1).to(dtype=latent.dtype)
        for blk in self.blocks:
            x = blk(x, mask_bool, positions)
        return x * mask_bool.unsqueeze(-1).to(dtype=x.dtype)


class DurationSwiGLUBlock(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        hidden_dim: int,
        norm_eps: float,
        speaker_dim: int,
        caption_dim: int,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim, hidden_dim)
        self.modulation = nn.Linear(speaker_dim, dim * 3, bias=True)
        self.voice_modulation = nn.Linear(caption_dim, dim * 3, bias=False)
        self.style_modulation = nn.Linear(caption_dim, dim * 3, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        speaker_vec: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm(x)
        mod = (
            self.modulation(F.silu(speaker_vec))
            + self.voice_modulation(F.silu(voice_vec))
            + self.style_modulation(F.silu(style_vec))
        )
        shift, scale, gate = (p.unsqueeze(1) for p in mod.chunk(3, dim=-1))
        h = h * (1.0 + scale) + shift
        return x + torch.tanh(gate) * self.mlp(h)


def _scope_token_pairs(special_tokens: Sequence[str], base_vocab_size: int) -> List[Tuple[int, int]]:
    ids = {tok: int(base_vocab_size) + idx for idx, tok in enumerate(special_tokens)}
    pairs: List[Tuple[int, int]] = []
    for tok, tid in ids.items():
        if tok.startswith("<") and not tok.startswith("</") and tok.endswith(">"):
            close = "</" + tok[1:]
            if close in ids:
                pairs.append((tid, ids[close]))
    return pairs


def _shift_right(x: torch.Tensor, fill: Any) -> torch.Tensor:
    return F.pad(x[:, :-1], (1, 0), value=fill)


@dataclass
class DurationTokenLayout:
    silent: torch.Tensor
    unit: torch.Tensor
    scope_source: torch.Tensor


def build_duration_token_layout(
    ids: torch.Tensor,
    mask: torch.Tensor,
    *,
    bracket_codes: torch.Tensor,
    scope_open_ids: torch.Tensor,
    scope_close_ids: torch.Tensor,
) -> DurationTokenLayout:
    mask = mask.to(dtype=torch.bool)
    b, s = ids.shape
    dev = ids.device
    pos = torch.arange(s, device=dev).expand(b, s)
    silent = torch.zeros_like(mask)
    member = torch.zeros_like(mask)
    start = torch.zeros_like(mask)

    codes = bracket_codes.to(device=dev).long()[ids.clamp(0, bracket_codes.numel() - 1)]
    codes = torch.where(mask, codes, torch.zeros_like(codes))
    has_bracket = codes != 0
    opens = (codes & BRACKET_OPEN) != 0
    close_first = (codes & BRACKET_CLOSE_FIRST) != 0
    inside_after = (codes & BRACKET_INSIDE_AFTER) != 0
    self_closed = (codes & BRACKET_SELF_CLOSED) != 0

    last_bracket = torch.where(has_bracket, pos, -1).cummax(dim=1).values
    state_after = inside_after.gather(1, last_bracket.clamp_min(0)) & (last_bracket >= 0)
    inside_before = _shift_right(state_after, False)

    first_at_or_after = torch.where(has_bracket, pos, s).flip(1).cummin(dim=1).values.flip(1)
    next_bracket = F.pad(first_at_or_after[:, 1:], (0, 1), value=s)
    next_closes = close_first.gather(1, next_bracket.clamp_max(s - 1)) & (next_bracket < s)
    closed_at_open = opens & torch.where(inside_after, next_closes, self_closed)

    last_open = torch.where(opens, pos, -1).cummax(dim=1).values
    unit_closed = closed_at_open.gather(1, last_open.clamp_min(0)) & (last_open >= 0)
    member = mask & (inside_before | opens) & unit_closed
    start = member & opens
    silent = silent | member

    flat_idx = torch.full((b, s), -1, device=dev, dtype=torch.long)
    n_valid = int(mask.sum().item())
    flat_idx[mask] = torch.arange(n_valid, device=dev, dtype=torch.long)

    # Bracket unit index: flat index of the unit's opening token
    unit_start_pos = torch.where(start, pos, -1).cummax(dim=1).values
    unit_flat = flat_idx.gather(1, unit_start_pos.clamp_min(0))
    unit = torch.where(member & (unit_start_pos >= 0), unit_flat, torch.full_like(unit_flat, -1))

    num_pairs = int(scope_open_ids.numel())
    if num_pairs > 0:
        valid = mask.unsqueeze(-1)
        is_open = valid & (ids.unsqueeze(-1) == scope_open_ids.to(dev))
        is_close = valid & (ids.unsqueeze(-1) == scope_close_ids.to(dev))
        silent = silent | (is_open | is_close).any(-1)
        raw = (is_open.long() - is_close.long()).cumsum(dim=1)
        min_raw = raw.cummin(dim=1).values.clamp_max(0)
        depth = raw - min_raw
        depth_before = F.pad(depth[:, :-1, :], (0, 0, 1, 0), value=0)
        inside_scope = (depth_before > 0) & (~is_open) & (~is_close)
        open_pos = torch.where(is_open, pos.unsqueeze(-1), -1).cummax(dim=1).values
        open_flat = flat_idx.unsqueeze(-1).expand(b, s, num_pairs).gather(1, open_pos.clamp_min(0))
        scope_src_grid = torch.where(
            inside_scope & (open_pos >= 0), open_flat, torch.full_like(open_flat, -1)
        )
        scope_source = scope_src_grid[mask]
    else:
        scope_source = torch.empty((n_valid, 0), device=dev, dtype=torch.long)

    return DurationTokenLayout(
        silent=silent[mask],
        unit=unit[mask],
        scope_source=scope_source,
    )


class DurationPredictor(nn.Module):
    def __init__(
        self,
        *,
        text_dim: int,
        hidden_dim: int,
        layers: int,
        speaker_dim: int,
        caption_dim: int,
        norm_eps: float,
        scope_pairs: Sequence[Tuple[int, int]],
        bracket_vocab_size: int,
    ) -> None:
        super().__init__()
        self.text_dim = int(text_dim)
        self.speaker_dim = int(speaker_dim)
        self.caption_dim = int(caption_dim)
        self.token_input_proj = nn.Linear(text_dim, hidden_dim)
        self.token_blocks = nn.ModuleList(
            DurationSwiGLUBlock(
                dim=hidden_dim,
                hidden_dim=hidden_dim,
                norm_eps=norm_eps,
                speaker_dim=speaker_dim,
                caption_dim=caption_dim,
            )
            for _ in range(layers)
        )
        self.null_speaker = nn.Parameter(torch.zeros(speaker_dim))
        self.token_out_norm = RMSNorm(hidden_dim, eps=norm_eps)
        self.token_out_proj = nn.Linear(hidden_dim, 1)
        self.scope_rate_norm = RMSNorm(hidden_dim, eps=norm_eps)
        self.scope_rate_out_proj = nn.Linear(hidden_dim, 1)
        self.unit_out_norm = RMSNorm(hidden_dim, eps=norm_eps)
        self.unit_out_proj = nn.Linear(hidden_dim, 1)

        open_ids = [int(a) for a, _ in scope_pairs]
        close_ids = [int(b) for _, b in scope_pairs]
        self.register_buffer("scope_open_ids", torch.tensor(open_ids, dtype=torch.long), persistent=False)
        self.register_buffer("scope_close_ids", torch.tensor(close_ids, dtype=torch.long), persistent=False)
        self.register_buffer("bracket_codes", torch.zeros(int(bracket_vocab_size), dtype=torch.int8))

    def token_states(
        self,
        text_state: torch.Tensor,
        speaker_state: torch.Tensor,
        has_speaker: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> torch.Tensor:
        b = text_state.shape[0]
        null_vec = self.null_speaker.to(device=text_state.device, dtype=text_state.dtype)[None, :].expand(b, -1)
        spk_vec = torch.where(has_speaker[:, None], speaker_state[:, 0].to(dtype=text_state.dtype), null_vec)
        h = self.token_input_proj(text_state)
        for blk in self.token_blocks:
            h = blk(h, spk_vec, voice_vec.to(dtype=text_state.dtype), style_vec.to(dtype=text_state.dtype))
        return h

    def forward(
        self,
        text_state: torch.Tensor,
        *,
        text_mask: torch.Tensor,
        text_ids: torch.Tensor,
        speaker_state: torch.Tensor,
        has_speaker: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> torch.Tensor:
        mask = text_mask.to(dtype=torch.bool)
        if not bool(mask.any(dim=1).all().item()):
            text_state = text_state.clone()
            mask = mask.clone()
            empty = ~mask.any(dim=1)
            text_state[empty] = 0
            mask[empty, 0] = True
        h = self.token_states(text_state, speaker_state, has_speaker.to(dtype=torch.bool), voice_vec, style_vec)
        b, s = mask.shape
        layout = build_duration_token_layout(
            text_ids.to(device=mask.device),
            mask,
            bracket_codes=self.bracket_codes,
            scope_open_ids=self.scope_open_ids,
            scope_close_ids=self.scope_close_ids,
        )
        rows = torch.arange(b, device=h.device)[:, None].expand(b, s)[mask]
        hf = h[mask]
        token_logits = self.token_out_proj(self.token_out_norm(hf)).squeeze(-1)
        frames = F.softplus(token_logits.float())
        if layout.scope_source.shape[1] > 0:
            alpha = self.scope_rate_out_proj(self.scope_rate_norm(hf)).squeeze(-1).float()
            src = layout.scope_source
            gathered = alpha[src.clamp_min(0)]
            log_rate = torch.where(src >= 0, gathered, torch.zeros_like(gathered)).sum(-1)
            frames = frames * torch.exp(log_rate.clamp(-DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE))
        frames = torch.where(layout.silent, torch.zeros_like(frames), frames)
        n_tok = hf.shape[0]
        member = layout.unit >= 0
        idx = torch.where(member, layout.unit, torch.full_like(layout.unit, n_tok))
        pooled = hf.new_zeros(n_tok + 1, hf.shape[-1], dtype=torch.float32)
        pooled.index_add_(0, idx, hf.float())
        count = frames.new_zeros(n_tok + 1).index_add_(0, idx, torch.ones_like(frames))[:n_tok]
        mean = (pooled[:n_tok] / count.clamp_min(1.0)[:, None]).to(hf.dtype)
        unit_logits = self.unit_out_proj(self.unit_out_norm(mean)).squeeze(-1)
        share = F.softplus(unit_logits.float()) / count.clamp_min(1.0)
        unit_share = share[layout.unit.clamp_min(0)]
        frames = frames + torch.where(member, unit_share, torch.zeros_like(unit_share))
        total = frames.new_zeros(b + 1).index_add_(0, rows, frames)[:b]
        return torch.log1p(total.clamp_min(0.0))


class JointAttention(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        dim = int(cfg["model_dim"])
        heads = int(cfg["num_heads"])
        norm_eps = float(cfg.get("norm_eps", 1e-5))
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wk_text = nn.Linear(int(cfg["text_dim"]), dim, bias=False)
        self.wv_text = nn.Linear(int(cfg["text_dim"]), dim, bias=False)
        self.wk_speaker = nn.Linear(int(cfg["speaker_dim"]), dim, bias=False)
        self.wv_speaker = nn.Linear(int(cfg["speaker_dim"]), dim, bias=False)
        self.wk_voice = nn.Linear(int(cfg["caption_dim"]), dim, bias=False)
        self.wv_voice = nn.Linear(int(cfg["caption_dim"]), dim, bias=False)
        self.wk_style = nn.Linear(int(cfg["caption_dim"]), dim, bias=False)
        self.wv_style = nn.Linear(int(cfg["caption_dim"]), dim, bias=False)
        self.wk_latent = nn.Linear(int(cfg["prefix_dim"]), dim, bias=False)
        self.wv_latent = nn.Linear(int(cfg["prefix_dim"]), dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        self.q_norm = RMSNorm((self.heads, self.head_dim), eps=norm_eps)
        self.k_norm = RMSNorm((self.heads, self.head_dim), eps=norm_eps)

    def project_context(self, conditions: Conditions) -> Tuple[torch.Tensor, ...]:
        head_shape = (self.heads, self.head_dim)
        projected: List[torch.Tensor] = []
        for name in CONDITION_NAMES:
            state = getattr(conditions, name)
            wk, wv = getattr(self, "wk_" + name), getattr(self, "wv_" + name)
            projected.append(self.k_norm(wk(state).unflatten(-1, head_shape)))
            projected.append(wv(state).unflatten(-1, head_shape))
        k_pre = self.k_norm(self.wk_latent(conditions.prefix).unflatten(-1, head_shape))
        v_pre = self.wv_latent(conditions.prefix).unflatten(-1, head_shape)
        return (*projected, half_rotary(k_pre, conditions.prefix_positions), v_pre)

    def forward(
        self,
        x: torch.Tensor,
        conditions: Conditions,
        mask: torch.Tensor,
        context_kv: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        positions = conditions.target_start[:, None] + torch.arange(n, device=x.device)[None]
        q = half_rotary(self.q_norm(self.wq(x).reshape(b, n, self.heads, self.head_dim)), positions)
        k = half_rotary(self.k_norm(self.wk(x).reshape(b, n, self.heads, self.head_dim)), positions)
        v = self.wv(x).reshape(b, n, self.heads, self.head_dim)
        if context_kv is None:
            context_kv = self.project_context(conditions)
        keys = [k]
        values = [v]
        for i in range(0, len(context_kv), 2):
            keys.append(context_kv[i])
            values.append(context_kv[i + 1])
        allowed = torch.cat(
            (
                mask,
                conditions.text_mask,
                conditions.speaker_mask,
                conditions.voice_mask,
                conditions.style_mask,
                conditions.prefix_mask,
            ),
            dim=1,
        )[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            torch.cat(keys, dim=1).transpose(1, 2),
            torch.cat(values, dim=1).transpose(1, 2),
            attn_mask=allowed,
        )
        y = y.transpose(1, 2).reshape(b, n, d) * torch.sigmoid(self.gate(x))
        return self.wo(y)


class DiffusionBlock(nn.Module):
    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        dim = int(cfg["model_dim"])
        mlp_hidden = int(dim * float(cfg["mlp_ratio"]))
        adaln_rank = max(1, min(int(cfg["adaln_rank"]), dim))
        norm_eps = float(cfg.get("norm_eps", 1e-5))
        self.attention = JointAttention(cfg)
        self.mlp = SwiGLU(dim, mlp_hidden)
        self.attention_adaln = LowRankAdaLN(dim, adaln_rank, eps=norm_eps)
        self.mlp_adaln = LowRankAdaLN(dim, adaln_rank, eps=norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cond_embed: torch.Tensor,
        conditions: Conditions,
        self_mask: torch.Tensor,
        context_kv: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        h, attn_gate = self.attention_adaln(x, cond_embed)
        x = x + attn_gate * self.attention(h, conditions, self_mask, context_kv)
        h, mlp_gate = self.mlp_adaln(x, cond_embed)
        x = x + mlp_gate * self.mlp(h)
        return x


class IrodoriTTSv5(nn.Module):
    """Self-contained Pure-PyTorch Irodori-TTS-v5-Small model."""

    def __init__(self, cfg: Dict[str, Any], text_encoder_cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        self.text_encoder_cfg = dict(text_encoder_cfg)
        norm_eps = float(cfg.get("norm_eps", 1e-5))
        backbone_dim = int(text_encoder_cfg["hidden_size"])
        proj_ratio = float(cfg.get("pretrained_projector_hidden_ratio", 2.0))

        self.pretrained_text_backbone = ModernBertEncoder(text_encoder_cfg)
        self.pretrained_caption_backbone = ModernBertEncoder(text_encoder_cfg)

        self.text_encoder = PretrainedConditionProjector(
            backbone_dim, int(cfg["text_dim"]), hidden_ratio=proj_ratio, norm_eps=norm_eps
        )
        self.text_norm = RMSNorm(int(cfg["text_dim"]), eps=norm_eps)

        self.caption_encoder = PretrainedConditionProjector(
            backbone_dim, int(cfg["caption_dim"]), hidden_ratio=proj_ratio, norm_eps=norm_eps
        )
        self.caption_norm = RMSNorm(int(cfg["caption_dim"]), eps=norm_eps)

        self.style_encoder = PretrainedConditionProjector(
            backbone_dim, int(cfg["caption_dim"]), hidden_ratio=proj_ratio, norm_eps=norm_eps
        )
        self.style_norm = RMSNorm(int(cfg["caption_dim"]), eps=norm_eps)

        self.speaker_encoder = LatentEncoder(
            in_dim=int(cfg["latent_dim"]) * int(cfg["speaker_patch_size"]),
            dim=int(cfg["speaker_dim"]),
            layers=int(cfg["speaker_layers"]),
            heads=int(cfg["speaker_heads"]),
            mlp_ratio=float(cfg["speaker_mlp_ratio"]),
            norm_eps=norm_eps,
        )
        self.speaker_norm = RMSNorm(int(cfg["speaker_dim"]), eps=norm_eps)

        self.prefix_encoder = LatentEncoder(
            in_dim=int(cfg["latent_dim"]) * int(cfg["prefix_patch_size"]),
            dim=int(cfg["prefix_dim"]),
            layers=int(cfg["prefix_layers"]),
            heads=int(cfg["prefix_heads"]),
            mlp_ratio=float(cfg["prefix_mlp_ratio"]),
            norm_eps=norm_eps,
        )
        self.prefix_norm = RMSNorm(int(cfg["prefix_dim"]), eps=norm_eps)

        self.duration_predictor: Optional[DurationPredictor] = None
        if cfg.get("use_duration_predictor", True):
            special = list(cfg.get("text_special_tokens") or [])
            base_v = int(cfg["text_vocab_size"])
            self.duration_predictor = DurationPredictor(
                text_dim=int(cfg["text_dim"]),
                hidden_dim=int(cfg["duration_hidden_dim"]),
                layers=int(cfg["duration_layers"]),
                speaker_dim=int(cfg["speaker_dim"]),
                caption_dim=int(cfg["caption_dim"]),
                norm_eps=norm_eps,
                scope_pairs=_scope_token_pairs(special, base_v),
                bracket_vocab_size=base_v + len(special),
            )

        t_dim = int(cfg["timestep_embed_dim"])
        m_dim = int(cfg["model_dim"])
        self.cond_module = nn.Sequential(
            nn.Linear(t_dim, m_dim, bias=False),
            nn.SiLU(),
            nn.Linear(m_dim, m_dim, bias=False),
            nn.SiLU(),
            nn.Linear(m_dim, m_dim * 3, bias=False),
        )
        self.in_proj = nn.Linear(int(cfg["latent_dim"]), m_dim)
        self.blocks = nn.ModuleList(DiffusionBlock(cfg) for _ in range(int(cfg["num_layers"])))
        self.out_norm = RMSNorm(m_dim, eps=norm_eps)
        self.out_proj = nn.Linear(m_dim, int(cfg["latent_dim"]))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return self.in_proj.weight.dtype

    def encode_text(self, text_ids: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        h = self.pretrained_text_backbone(text_ids, text_mask)
        return self.text_norm(self.text_encoder(h, text_mask))

    def encode_voice_caption(self, voice_ids: torch.Tensor, voice_mask: torch.Tensor) -> torch.Tensor:
        h = self.pretrained_caption_backbone(voice_ids, voice_mask)
        return self.caption_norm(self.caption_encoder(h, voice_mask))

    def encode_style_caption(self, style_ids: torch.Tensor, style_mask: torch.Tensor) -> torch.Tensor:
        h = self.pretrained_caption_backbone(style_ids, style_mask)
        return self.style_norm(self.style_encoder(h, style_mask))

    def encode_speaker(
        self, ref_latent: torch.Tensor, ref_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ps = int(self.cfg["speaker_patch_size"])
        patched, pmask = patch_sequence_with_mask(ref_latent, ref_mask.to(dtype=torch.bool), ps)
        h = self.speaker_norm(self.speaker_encoder(patched, pmask))
        return prepend_masked_mean_token(h, pmask)

    def encode_prefix(
        self, prefix_latent: torch.Tensor, prefix_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ps = int(self.cfg["prefix_patch_size"])
        pm = prefix_mask.to(dtype=torch.bool)
        target_start = pm.sum(dim=1).to(dtype=torch.long)
        patched, pmask = patch_sequence_with_mask(prefix_latent, pm, ps)
        h = self.prefix_norm(self.prefix_encoder(patched, pmask))
        n_p = patched.shape[1]
        positions = (torch.arange(n_p, device=prefix_latent.device, dtype=torch.long) * ps)[None, :].expand(
            prefix_latent.shape[0], -1
        )
        return h, pmask, positions, target_start

    def encode_conditions(
        self,
        *,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        ref_latent: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
        voice_ids: Optional[torch.Tensor] = None,
        voice_mask: Optional[torch.Tensor] = None,
        style_ids: Optional[torch.Tensor] = None,
        style_mask: Optional[torch.Tensor] = None,
        prefix_latent: Optional[torch.Tensor] = None,
        prefix_mask: Optional[torch.Tensor] = None,
    ) -> Conditions:
        b = text_ids.shape[0]
        dev = text_ids.device
        dt = self.dtype

        text_state = self.encode_text(text_ids, text_mask)
        tm = text_mask.to(dtype=torch.bool)

        if ref_latent is not None and ref_mask is not None and bool(ref_mask.any().item()):
            spk_state, spk_mask = self.encode_speaker(ref_latent.to(dtype=dt), ref_mask)
        else:
            spk_state = torch.zeros((b, 1, int(self.cfg["speaker_dim"])), device=dev, dtype=dt)
            spk_mask = torch.zeros((b, 1), device=dev, dtype=torch.bool)

        if voice_ids is not None and voice_mask is not None and bool(voice_mask.any().item()):
            voice_state = self.encode_voice_caption(voice_ids, voice_mask)
            vm = voice_mask.to(dtype=torch.bool)
        else:
            voice_state = torch.zeros((b, 1, int(self.cfg["caption_dim"])), device=dev, dtype=dt)
            vm = torch.zeros((b, 1), device=dev, dtype=torch.bool)

        if style_ids is not None and style_mask is not None and bool(style_mask.any().item()):
            style_state = self.encode_style_caption(style_ids, style_mask)
            sm = style_mask.to(dtype=torch.bool)
        else:
            style_state = torch.zeros((b, 1, int(self.cfg["caption_dim"])), device=dev, dtype=dt)
            sm = torch.zeros((b, 1), device=dev, dtype=torch.bool)

        if prefix_latent is not None and prefix_mask is not None and bool(prefix_mask.any().item()):
            pre_state, pre_mask, pre_pos, target_start = self.encode_prefix(prefix_latent.to(dtype=dt), prefix_mask)
        else:
            pre_state = torch.zeros((b, 1, int(self.cfg["prefix_dim"])), device=dev, dtype=dt)
            pre_mask = torch.zeros((b, 1), device=dev, dtype=torch.bool)
            pre_pos = torch.zeros((b, 1), device=dev, dtype=torch.long)
            target_start = torch.zeros((b,), device=dev, dtype=torch.long)

        return Conditions(
            text=text_state,
            text_mask=tm,
            speaker=spk_state,
            speaker_mask=spk_mask,
            voice=voice_state,
            voice_mask=vm,
            style=style_state,
            style_mask=sm,
            prefix=pre_state,
            prefix_mask=pre_mask,
            prefix_positions=pre_pos,
            target_start=target_start,
        )

    def predict_duration_frames(
        self, conditions: Conditions, text_ids: torch.Tensor
    ) -> torch.Tensor:
        if self.duration_predictor is None:
            raise RuntimeError("Model has no DurationPredictor")
        has_speaker = conditions.speaker_mask.any(dim=1)
        voice_vec = masked_mean(conditions.voice, conditions.voice_mask)
        style_vec = masked_mean(conditions.style, conditions.style_mask)
        log1p_f = self.duration_predictor(
            conditions.text,
            text_mask=conditions.text_mask,
            text_ids=text_ids,
            speaker_state=conditions.speaker,
            has_speaker=has_speaker,
            voice_vec=voice_vec,
            style_vec=style_vec,
        )
        return torch.expm1(log1p_f).clamp_min(1.0)

    def project_context(self, conditions: Conditions) -> List[Tuple[torch.Tensor, ...]]:
        return [blk.attention.project_context(conditions) for blk in self.blocks]

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        conditions: Conditions,
        latent_mask: torch.Tensor,
        context_kv: Optional[List[Tuple[torch.Tensor, ...]]] = None,
    ) -> torch.Tensor:
        t_emb = get_timestep_embedding(t, int(self.cfg["timestep_embed_dim"])).to(dtype=x_t.dtype)
        cond_embed = self.cond_module(t_emb).unsqueeze(1)
        x = self.in_proj(x_t)
        mask_bool = latent_mask.to(dtype=torch.bool)
        for i, blk in enumerate(self.blocks):
            kv = context_kv[i] if context_kv is not None else None
            x = blk(x, cond_embed, conditions, mask_bool, context_kv=kv)
        v = self.out_proj(self.out_norm(x))
        return v * mask_bool.unsqueeze(-1).to(dtype=v.dtype)

    @torch.inference_mode()
    def sample_rf(
        self,
        conditions: Conditions,
        latent_mask: torch.Tensor,
        *,
        guidance: Optional[CfgGuidance] = None,
        num_steps: int = 40,
        seed: int = 0,
        initial_noise: Optional[torch.Tensor] = None,
        untagged_text: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        t_schedule_mode: str = "linear",
        sway_coeff: float = -1.0,
    ) -> torch.Tensor:
        """Exact Euler RF sampler with independent CFG matching `irodori_tts/rf.py`."""
        g = CfgGuidance() if guidance is None else guidance
        dev = latent_mask.device
        dt = self.dtype
        b, n = latent_mask.shape
        d = int(self.cfg["latent_dim"])

        if initial_noise is not None:
            x_t = initial_noise.to(device=dev, dtype=torch.float32).clone()
        else:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            x_t = torch.randn((b, n, d), generator=gen, dtype=torch.float32).to(dev)

        # Time schedule from t=0.999 -> 0.0
        lin = torch.linspace(0.999, 0.0, num_steps + 1, device=dev, dtype=torch.float32)
        if t_schedule_mode == "sway":
            u = lin
            t_sched = u + float(sway_coeff) * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
            t_sched[0] = 0.999
            t_sched[-1] = 0.0
        else:
            t_sched = lin

        # Build dropped condition bundles & pre-project context KV caches
        bundles: Dict[str, Conditions] = {"cond": conditions}
        has_cond = {
            "text": bool(conditions.text_mask.any().item()),
            "speaker": bool(conditions.speaker_mask.any().item()),
            "voice": bool(conditions.voice_mask.any().item()),
            "style": bool(conditions.style_mask.any().item()),
        }
        scales = {
            "text": max(0.0, float(g.scale_text)),
            "speaker": max(0.0, float(g.scale_speaker)),
            "voice": max(0.0, float(g.scale_voice)),
            "style": max(0.0, float(g.scale_style)),
        }
        min_ts = {
            "text": float(g.min_t),
            "speaker": float(g.min_t),
            "voice": max(float(g.min_t), float(g.min_t_voice)),
            "style": max(float(g.min_t), float(g.min_t_style)),
        }
        for name in CONDITION_NAMES:
            if has_cond[name] and scales[name] > 0.0:
                bundles[name] = conditions.drop(name)

        use_tag = untagged_text is not None and bool(untagged_text[1].any().item()) and g.needs_tag_branch
        if use_tag and untagged_text is not None:
            bundles["tag"] = replace(conditions, text=untagged_text[0], text_mask=untagged_text[1])

        kv_cache = {name: self.project_context(cond_b) for name, cond_b in bundles.items()}

        for i in range(num_steps):
            t_cur = float(t_sched[i].item())
            t_next = float(t_sched[i + 1].item())
            tt = torch.full((b,), t_cur, device=dev, dtype=dt)
            x_in = x_t.to(dtype=dt)

            active: List[Tuple[str, float]] = []
            if t_cur <= float(g.max_t):
                for name in CONDITION_NAMES:
                    if name in bundles and t_cur >= min_ts[name]:
                        active.append((name, scales[name]))
                if use_tag and t_cur >= float(g.min_t):
                    tag_s = float(g.scale_tag) if t_cur >= g.tag_start else 0.0
                    # Split text guidance: text_scale * (untagged - null) + tag_s * (full - untagged)
                    # = text_scale * (full - null) + (tag_s - text_scale) * (full - untagged)
                    delta = tag_s - scales["text"]
                    if abs(delta) > 1e-6:
                        active.append(("tag", delta))

            v_cond = self.velocity(x_in, tt, bundles["cond"], latent_mask, context_kv=kv_cache["cond"]).float()
            v = v_cond
            for name, scale in active:
                v_drop = self.velocity(x_in, tt, bundles[name], latent_mask, context_kv=kv_cache[name]).float()
                v = v + scale * (v_cond - v_drop)
            x_t = x_t + v * (t_next - t_cur)

        return x_t * latent_mask.unsqueeze(-1).to(dtype=x_t.dtype)


# ---------------------------------------------------------------------------
# Loading & text/tag helpers
# ---------------------------------------------------------------------------


def strip_tags(text: str) -> str:
    """Remove free-form `[...]` and scoped `<tag>` / `</tag>` annotations for untagged branch."""
    out = _FREEFORM_TAG_RE.sub("", text)
    out = _SCOPED_TAG_RE.sub("", out)
    return re.sub(r"\s+", " ", out).strip()


def has_tags(text: str) -> bool:
    return bool(_FREEFORM_TAG_RE.search(text) or _SCOPED_TAG_RE.search(text))


def load_irodori_v5(
    model_dir_or_safetensors: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> IrodoriTTSv5:
    """Load `Aratako/Irodori-TTS-v5-Small/model.safetensors` into pure-PyTorch `IrodoriTTSv5`."""
    p = Path(model_dir_or_safetensors)
    sf_path = p / "model.safetensors" if p.is_dir() else p
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    cfg = json.loads(meta["config_json"])
    text_enc_cfg = json.loads(meta["text_encoder_config_json"])

    state = load_safetensors_file(str(sf_path), device="cpu")
    model = IrodoriTTSv5(cfg, text_enc_cfg)

    # Load ModernBERT text & caption backbones (splitting Wi -> w_act, w_gate)
    model.pretrained_text_backbone.load_from_irodori_state(state, "pretrained_text_backbone.backbone.")
    model.pretrained_caption_backbone.load_from_irodori_state(state, "pretrained_caption_backbone.backbone.")

    # Load all remaining tensors verbatim
    rem = {
        k: v
        for k, v in state.items()
        if not k.startswith(("pretrained_text_backbone.", "pretrained_caption_backbone."))
    }
    missing, unexpected = model.load_state_dict(rem, strict=False)
    real_missing = [
        k for k in missing if not k.startswith(("pretrained_text_backbone.", "pretrained_caption_backbone."))
    ]
    if real_missing or unexpected:
        raise RuntimeError(
            f"IrodoriTTSv5 load mismatch: missing={real_missing[:10]}, unexpected={unexpected[:10]}"
        )
    return model.to(device=device, dtype=dtype).eval()


def trim_tail(latent: torch.Tensor, *, min_frames: int = 8, std_thresh: float = 0.05, window: int = 8) -> torch.Tensor:
    """Trim trailing flat silence frames from `(T, D)` latent with safe margin."""
    t = latent.shape[0]
    if t <= min_frames + window:
        return latent
    diff = (latent[1:] - latent[:-1]).pow(2).mean(dim=-1).sqrt()
    last_active = t - 1
    while last_active > min_frames:
        lo = max(0, last_active - window)
        if float(diff[lo:last_active].max().item()) > std_thresh:
            break
        last_active -= 1
    return latent[: min(t, last_active + 10)]
