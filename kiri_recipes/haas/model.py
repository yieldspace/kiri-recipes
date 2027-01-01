"""Pure-PyTorch Haas-ja-v1.5 (FastConformer + ReDimNet2-B6 FiLM + KDA + TDT) Loader & Kiri Adapter.

Loads `Haas-ja-v1.5.nemo` directly with zero NeMo / flash-linear-attention dependency,
matching NeMo's ConformerEncoder + KDA PredictionNetwork + TDT Joint mathematically.
Exposes:
  - BranchSite: ReDimNet2-B6 Focus speaker encoder + FiLM (13.12M params -> zero-loss delete!)
  - NeuronSite (x48): Macaron feed_forward1 & feed_forward2 per encoder block (402.7M params!)
  - SubspaceSite (x168+): self_attn (q/k/v/out/pos), conv.pointwise_conv1/2, joint.enc/pred
"""

from __future__ import annotations

import io
import math
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from kiri.sites import BranchSite, CircuitSite, NeuronSite, SubspaceSite


@dataclass
class HaasStreamState:
    """Cache-aware lookahead streaming state for Haas FastConformer + KDA-TDT."""

    chunk_frames: int = 16
    left_context: int = 64
    right_context: int = 8
    mel_buffer: Optional[torch.Tensor] = None
    attn_k_cache: List[Optional[torch.Tensor]] = field(default_factory=list)
    attn_v_cache: List[Optional[torch.Tensor]] = field(default_factory=list)
    conv_cache: List[Optional[torch.Tensor]] = field(default_factory=list)
    pred_state: Any = None
    pred_proj: Optional[torch.Tensor] = None
    carry_skip: int = 0
    last_time: int = -1
    repeats: int = 0
    global_frame_offset: int = 0
    emitted_labels: List[int] = field(default_factory=list)
    mode: str = "intended"


class HaasPreprocessor(nn.Module):
    """Exact NeMo AudioToMelSpectrogramPreprocessor using saved window & mel filterbank."""

    def __init__(self, n_fft: int = 512, win_length: int = 400, hop_length: int = 160, n_mels: int = 128, preemph: float = 0.97) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.preemph = preemph
        self.register_buffer("window", torch.zeros(win_length))
        self.register_buffer("fb", torch.zeros(1, n_mels, n_fft // 2 + 1))

    @torch.no_grad()
    def forward(self, wavs: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Run STFT in FP32 for exact match with NeMo
        x = wavs.float()
        # Mask input audio padding BEFORE pre-emphasis
        max_s = x.shape[1]
        s_mask = (torch.arange(max_s, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)).float()
        x = x * s_mask
        if self.preemph > 0.0:
            x = torch.cat([x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]], dim=1)
            # Re-mask tail padding AFTER pre-emphasis so padded edge never leaks into STFT!
            x = x * s_mask
        win = self.window.float()
        stft = torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
            window=win, center=True, pad_mode="constant", return_complex=True,
        )
        # power spectrum
        mag2 = stft.real.pow(2) + stft.imag.pow(2)
        fb = self.fb.float().squeeze(0)  # (n_mels, F)
        mel = torch.matmul(fb, mag2)     # (B, n_mels, T)
        mel = torch.log(mel + (2.0 ** -24))

        # Exact NeMo / Haas official valid frame length: floor(L / hop_length) (NOT + 1!)
        out_len = torch.floor_divide(lengths, self.hop_length)
        max_t = mel.shape[2]
        out_len = out_len.clamp(1, max_t)
        mask = torch.arange(max_t, device=mel.device).unsqueeze(0) < out_len.unsqueeze(1)
        mask_f = mask.unsqueeze(1).float()
        cnt = out_len.float().view(-1, 1, 1)
        mean = (mel * mask_f).sum(dim=2, keepdim=True) / cnt
        var = (((mel - mean) * mask_f).pow(2).sum(dim=2, keepdim=True)) / (cnt - 1.0).clamp_min(1.0)
        std = var.sqrt() + 1e-5
        norm_mel = ((mel - mean) / std) * mask_f
        return norm_mel, out_len


class ConvSubsampling(nn.Module):
    """NeMo dw_striding 8x Conv2d subsampling."""

    def __init__(self, feat_in: int = 128, conv_channels: int = 256, d_model: int = 1024) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1, groups=conv_channels),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1, groups=conv_channels),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=1),
            nn.ReLU(),
        )
        # 128 -> 64 -> 32 -> 16
        f_out = feat_in
        for _ in range(3):
            f_out = (f_out + 2 * 1 - 3) // 2 + 1
        self.out = nn.Linear(conv_channels * f_out, d_model)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, F)
        h = self.conv(x.unsqueeze(1))
        b, c, t, f = h.shape
        h = h.transpose(1, 2).reshape(b, t, c * f)
        h = self.out(h)
        out_len = lengths
        for _ in range(3):
            out_len = torch.div(out_len + 2 * 1 - 3, 2, rounding_mode="floor") + 1
        return h, out_len.clamp(min=1, max=t)


class RelPositionalEncoding(nn.Module):
    """NeMo symmetric Transformer-XL relative positional encoding."""

    def __init__(self, d_model: int = 1024, max_len: int = 5000) -> None:
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.max_len = max_len
        self.register_buffer("pe", self._build_pe(max_len, d_model), persistent=False)

    @staticmethod
    def _build_pe(max_len: int, d_model: int) -> torch.Tensor:
        positions = torch.arange(max_len - 1, -max_len, -1, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(2 * max_len - 1, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        return pe.unsqueeze(0)

    def get_pos_emb(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return relative positional embeddings of length `2 * seq_len - 1` ordered `+(seq_len-1)..0..-(seq_len-1)`."""
        t = int(seq_len)
        if t > self.max_len:
            self.max_len = t + 512
            self.pe = self._build_pe(self.max_len, self.d_model).to(device)
        center = self.pe.shape[1] // 2
        return self.pe[:, center - t + 1 : center + t].to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_emb = self.get_pos_emb(x.shape[1], device=x.device, dtype=x.dtype)
        return x * self.xscale, pos_emb


class RelPosSelfAttention(nn.Module):
    """NeMo RelPositionMultiHeadAttention (untie_biases=True, use_bias=False)."""

    def __init__(self, d_model: int = 1024, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.linear_q = nn.Linear(d_model, d_model, bias=False)
        self.linear_k = nn.Linear(d_model, d_model, bias=False)
        self.linear_v = nn.Linear(d_model, d_model, bias=False)
        self.linear_out = nn.Linear(d_model, d_model, bias=False)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.d_k))

    @staticmethod
    def _rel_shift(x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, 2T-1)
        b, h, qlen, pos_len = x.shape
        x = F.pad(x, (1, 0))
        x = x.view(b, h, -1, qlen)
        x = x[:, :, 1:, :].view(b, h, qlen, pos_len)
        return x[:, :, :, : pos_len // 2 + 1]

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.h, self.d_k)
        k = self.linear_k(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, self.h, self.d_k).transpose(1, 2)

        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)

        ac = torch.matmul(q_u, k.transpose(-2, -1))
        bd = torch.matmul(q_v, p.transpose(-2, -1))
        bd = self._rel_shift(bd)
        scores = (ac + bd) / math.sqrt(self.d_k)

        if pad_mask is not None:
            # pad_mask: (B, T) True where padded
            scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e4)

        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), 0.0)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.linear_out(out)

    def forward_chunk(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        k_cache: Optional[torch.Tensor],
        v_cache: Optional[torch.Tensor],
        commit_frames: int,
        left_context: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Cache-aware relative-position self-attention for streaming lookahead chunks.

        Only the first `commit_frames` frames are appended to the KV cache so lookahead
        frames never pollute cached states across chunks.
        """
        b, t_cur, _ = x.shape
        q = self.linear_q(x).view(b, t_cur, self.h, self.d_k)
        k_new = self.linear_k(x).view(b, t_cur, self.h, self.d_k).transpose(1, 2)
        v_new = self.linear_v(x).view(b, t_cur, self.h, self.d_k).transpose(1, 2)

        has_cache = k_cache is not None and v_cache is not None and k_cache.shape[2] > 0
        if has_cache:
            k_c = k_cache.to(dtype=k_new.dtype)
            v_c = v_cache.to(dtype=v_new.dtype)
            k_full = torch.cat([k_c, k_new], dim=2)
            v_full = torch.cat([v_c, v_new], dim=2)
            l_cache = int(k_c.shape[2])
        else:
            k_c = None
            v_c = None
            k_full = k_new
            v_full = v_new
            l_cache = 0
        t_kv = l_cache + t_cur

        p = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, self.h, self.d_k).transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)

        ac = torch.matmul(q_u, k_full.transpose(-2, -1))
        bd_raw = torch.matmul(q_v, p.transpose(-2, -1))  # (B, H, T_cur, 2*T_kv - 1)

        # pos_emb is ordered descending +(T_kv-1) .. 0 .. -(T_kv-1), so rel_pos = (T_kv-1) - idx.
        # Query i (abs pos L_cache + i) attending to key j needs rel_pos = (L_cache + i) - j,
        # giving idx = (T_kv - 1) - (L_cache + i) + j = (T_cur - 1) - i + j.
        expected_pos_len = 2 * t_kv - 1
        if bd_raw.shape[-1] != expected_pos_len:
            raise ValueError(
                f"Expected pos_emb length {expected_pos_len} for T_kv={t_kv} (L_cache={l_cache}, T_cur={t_cur}), "
                f"got {bd_raw.shape[-1]}"
            )
        row_idx = torch.arange(t_cur, device=x.device).unsqueeze(1)
        col_idx = torch.arange(t_kv, device=x.device).unsqueeze(0)
        pos_idx = ((t_cur - 1) - row_idx + col_idx).unsqueeze(0).unsqueeze(0).expand(b, self.h, t_cur, t_kv)
        bd = torch.gather(bd_raw, dim=-1, index=pos_idx)

        scores = (ac + bd) / math.sqrt(self.d_k)
        attn = torch.softmax(scores.float(), dim=-1).to(v_full.dtype)
        out = torch.matmul(attn, v_full).transpose(1, 2).contiguous().view(b, t_cur, self.d_model)
        out = self.linear_out(out)

        commit = max(0, min(int(commit_frames), t_cur))
        if left_context > 0:
            k_part = k_new[:, :, :commit, :]
            v_part = v_new[:, :, :commit, :]
            k_commit = torch.cat([k_c, k_part], dim=2) if k_c is not None else k_part
            v_commit = torch.cat([v_c, v_part], dim=2) if v_c is not None else v_part
            if k_commit.shape[2] > 0:
                new_k_cache = k_commit[:, :, -left_context:, :].contiguous()
                new_v_cache = v_commit[:, :, -left_context:, :].contiguous()
            else:
                new_k_cache = None
                new_v_cache = None
        else:
            new_k_cache = None
            new_v_cache = None

        return out, new_k_cache, new_v_cache


class ConformerFeedForward(nn.Module):
    def __init__(self, d_model: int = 1024, expansion: int = 4) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model * expansion, bias=False)
        self.linear2 = nn.Linear(d_model * expansion, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.silu(self.linear1(x)))


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int = 1024, kernel_size: int = 9) -> None:
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1, bias=False)
        self.depthwise_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model, bias=False)
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D)
        h = x.transpose(1, 2)
        h = F.glu(self.pointwise_conv1(h), dim=1)
        if pad_mask is not None:
            h = h.masked_fill(pad_mask.unsqueeze(1), 0.0)
        h = self.depthwise_conv(h)
        h = self.batch_norm(h)
        h = F.silu(h)
        h = self.pointwise_conv2(h)
        return h.transpose(1, 2)

    def forward_chunk(
        self,
        x: torch.Tensor,
        conv_cache: Optional[torch.Tensor],
        commit_frames: int,
        is_final: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Cache-aware depthwise convolution chunk forward matching full-utterance padding at boundaries."""
        b, t_cur, _ = x.shape
        h_glu = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)  # (B, D, T_cur)
        c = h_glu.shape[1]

        dw = self.depthwise_conv
        k = int(dw.kernel_size[0])
        dil = int(dw.dilation[0])
        pad = ((k - 1) * dil) // 2

        prev: Optional[torch.Tensor] = None
        if pad > 0:
            if conv_cache is not None and conv_cache.shape[2] > 0:
                prev = conv_cache.to(dtype=h_glu.dtype)
                if prev.shape[2] < pad:
                    left = F.pad(prev, (pad - prev.shape[2], 0))
                else:
                    left = prev[:, :, -pad:]
            else:
                left = h_glu.new_zeros(b, c, pad)
            right = h_glu.new_zeros(b, c, pad)
            h_pad = torch.cat([left, h_glu, right], dim=2)
        else:
            h_pad = h_glu

        h = F.conv1d(
            h_pad,
            dw.weight,
            dw.bias,
            stride=dw.stride,
            padding=0,
            dilation=dw.dilation,
            groups=dw.groups,
        )
        h = self.batch_norm(h)
        h = F.silu(h)
        h = self.pointwise_conv2(h)

        commit = max(0, min(int(commit_frames), t_cur))
        if pad > 0:
            prefix = torch.cat([prev, h_glu[:, :, :commit]], dim=2) if prev is not None else h_glu[:, :, :commit]
            new_conv_cache = prefix[:, :, -pad:].contiguous() if prefix.shape[2] > 0 else None
        else:
            new_conv_cache = None

        _ = is_final
        return h.transpose(1, 2), new_conv_cache


class ConformerLayer(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 8, ff_exp: int = 4, kernel_size: int = 9) -> None:
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = ConformerFeedForward(d_model, ff_exp)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RelPosSelfAttention(d_model, n_heads)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvModule(d_model, kernel_size)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = ConformerFeedForward(d_model, ff_exp)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb, pad_mask=pad_mask)
        x = x + self.conv(self.norm_conv(x), pad_mask=pad_mask)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)

    def forward_chunk(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        k_cache: Optional[torch.Tensor],
        v_cache: Optional[torch.Tensor],
        conv_cache: Optional[torch.Tensor],
        commit_frames: int,
        left_context: int,
        is_final: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        attn_out, new_k, new_v = self.self_attn.forward_chunk(
            self.norm_self_att(x), pos_emb, k_cache, v_cache, commit_frames, left_context
        )
        x = x + attn_out
        conv_out, new_conv = self.conv.forward_chunk(
            self.norm_conv(x), conv_cache, commit_frames, is_final=is_final
        )
        x = x + conv_out
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x), new_k, new_v, new_conv


class HaasEncoder(nn.Module):
    def __init__(self, n_layers: int = 24, d_model: int = 1024, n_heads: int = 8, ff_exp: int = 4, kernel_size: int = 9) -> None:
        super().__init__()
        self.pre_encode = ConvSubsampling(128, 256, d_model)
        self.pos_enc = RelPositionalEncoding(d_model, max_len=5000)
        self.layers = nn.ModuleList([ConformerLayer(d_model, n_heads, ff_exp, kernel_size) for _ in range(n_layers)])

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # mel: (B, F, T) -> (B, T, F)
        x, out_len = self.pre_encode(mel.transpose(1, 2), lengths)
        x, pos_emb = self.pos_enc(x)
        t = x.shape[1]
        pad_mask = torch.arange(t, device=x.device).unsqueeze(0) >= out_len.unsqueeze(1)
        for layer in self.layers:
            x = layer(x, pos_emb, pad_mask=pad_mask)
        return x, out_len

    def forward_subsampled_chunk(
        self,
        x: torch.Tensor,
        state: HaasStreamState,
        commit_frames: int,
        is_final: bool = False,
    ) -> torch.Tensor:
        """Run one chunk of already-subsampled encoder inputs `(B, T_cur, D)` with cache updates."""
        n_layers = len(self.layers)
        if len(state.attn_k_cache) != n_layers:
            state.attn_k_cache = [None] * n_layers
            state.attn_v_cache = [None] * n_layers
            state.conv_cache = [None] * n_layers

        l_cache = 0
        for kc in state.attn_k_cache:
            if kc is not None and kc.shape[2] > 0:
                l_cache = int(kc.shape[2])
                break

        t_cur = int(x.shape[1])
        t_kv = l_cache + t_cur
        pos_emb = self.pos_enc.get_pos_emb(t_kv, device=x.device, dtype=x.dtype)
        x = x * self.pos_enc.xscale

        for i, layer in enumerate(self.layers):
            if hasattr(layer, "forward_chunk"):
                x, new_k, new_v, new_conv = layer.forward_chunk(
                    x,
                    pos_emb,
                    state.attn_k_cache[i],
                    state.attn_v_cache[i],
                    state.conv_cache[i],
                    commit_frames=commit_frames,
                    left_context=state.left_context,
                    is_final=is_final,
                )
                state.attn_k_cache[i] = new_k
                state.attn_v_cache[i] = new_v
                state.conv_cache[i] = new_conv
            else:
                out = layer(x)
                x = out[0] if isinstance(out, tuple) else out

        commit = max(0, min(int(commit_frames), t_cur))
        return x[:, :commit, :]

    def forward_chunk(
        self,
        mel_window: torch.Tensor,
        state: HaasStreamState,
        commit_frames: int,
        is_final: bool = False,
    ) -> torch.Tensor:
        """Run one mel window `(B, F, T_mel)` through `pre_encode` and cache-aware Conformer layers."""
        lengths = torch.full((mel_window.shape[0],), mel_window.shape[2], dtype=torch.long, device=mel_window.device)
        x, _ = self.pre_encode(mel_window.transpose(1, 2), lengths)
        return self.forward_subsampled_chunk(x, state, commit_frames=commit_frames, is_final=is_final)


class KDAShortConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, 1, kernel_size))

    def step(self, x: torch.Tensor, cache: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cache = torch.cat([cache[:, 1:], x.unsqueeze(1)], dim=1)
        y = (cache * self.weight[:, 0, :]).sum(-1)
        return F.silu(y), cache


class KDALayer(nn.Module):
    def __init__(self, hidden: int = 640, num_heads: int = 5, head_dim: int = 64, conv_size: int = 4) -> None:
        super().__init__()
        self.hidden = hidden
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.key_dim = num_heads * head_dim
        self.value_dim = self.key_dim
        self.q_proj = nn.Linear(hidden, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.value_dim, bias=False)
        self.q_conv1d = KDAShortConv(self.key_dim, conv_size)
        self.k_conv1d = KDAShortConv(self.key_dim, conv_size)
        self.v_conv1d = KDAShortConv(self.value_dim, conv_size)
        self.f_proj = nn.Sequential(nn.Linear(hidden, head_dim, bias=False), nn.Linear(head_dim, self.key_dim, bias=False))
        self.b_proj = nn.Linear(hidden, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.key_dim))
        self.g_proj = nn.Sequential(nn.Linear(hidden, head_dim, bias=False), nn.Linear(head_dim, self.value_dim, bias=True))
        self.o_norm = nn.Module()
        self.o_norm.weight = nn.Parameter(torch.ones(head_dim))
        self.o_proj = nn.Linear(self.value_dim, hidden, bias=False)
        self.conv_size = conv_size

    def init_state(self, device: torch.device) -> Tuple[torch.Tensor, ...]:
        return (
            torch.zeros(self.key_dim, self.conv_size, device=device, dtype=torch.float32),
            torch.zeros(self.key_dim, self.conv_size, device=device, dtype=torch.float32),
            torch.zeros(self.value_dim, self.conv_size, device=device, dtype=torch.float32),
            torch.zeros(self.num_heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32),
        )

    def step(self, x: torch.Tensor, state: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        cq, ck, cv, mem = state
        xf = x.float()
        q, cq = self.q_conv1d.step(self.q_proj(x).float(), cq)
        k, ck = self.k_conv1d.step(self.k_proj(x).float(), ck)
        v, cv = self.v_conv1d.step(self.v_proj(x).float(), cv)
        q = q.view(self.num_heads, self.head_dim)
        k = k.view(self.num_heads, self.head_dim)
        v = v.view(self.num_heads, self.head_dim)

        g = self.f_proj(x).float().view(self.num_heads, self.head_dim) + self.dt_bias.float().view(self.num_heads, -1)
        g = -self.A_log.float().exp().unsqueeze(1) * F.softplus(g)
        beta = torch.sigmoid(self.b_proj(x).float())

        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (self.head_dim ** -0.5)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        mem = mem * g.exp().unsqueeze(-1)
        delta = (v - torch.einsum("hk,hkv->hv", k, mem)) * beta.unsqueeze(-1)
        mem = mem + k.unsqueeze(-1) * delta.unsqueeze(1)
        o = torch.einsum("hk,hkv->hv", q, mem)
        gate = self.g_proj(x).float().view(self.num_heads, self.head_dim)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5)
        o = o * self.o_norm.weight.float() * torch.sigmoid(gate)
        o_dt = self.o_proj.weight.dtype if (hasattr(self.o_proj, "weight") and self.o_proj.weight is not None) else x.dtype
        out = self.o_proj(o.reshape(-1).to(o_dt))
        return out, (cq, ck, cv, mem)


class HaasPredNet(nn.Module):
    def __init__(
        self,
        vocab_with_blank: int = 3073,
        hidden: int = 640,
        num_layers: int = 2,
        num_heads: int = 5,
        head_dim: int = 64,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_with_blank, hidden)
        self.layers = nn.ModuleList(
            [KDALayer(hidden=hidden, num_heads=num_heads, head_dim=head_dim) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden, eps=1e-5) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden, eps=1e-5)

    def init_state(self, device: torch.device) -> Tuple[Tuple[torch.Tensor, ...], ...]:
        return tuple(l.init_state(device) for l in self.layers)

    def step(self, x: torch.Tensor, state: Tuple[Tuple[torch.Tensor, ...], ...]) -> Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, ...], ...]]:
        new_st = []
        for layer, norm, st in zip(self.layers, self.norms, state):
            out, st = layer.step(norm(x), st)
            x = x + out
            new_st.append(st)
        return self.final_norm(x), tuple(new_st)


class HaasJoint(nn.Module):
    def __init__(self, enc_dim: int = 1024, pred_dim: int = 640, joint_dim: int = 640, out_dim: int = 3078) -> None:
        super().__init__()
        self.enc = nn.Linear(enc_dim, joint_dim)
        self.pred = nn.Linear(pred_dim, joint_dim)
        self.joint_net = nn.Sequential(nn.ReLU(), nn.Identity(), nn.Linear(joint_dim, out_dim))

    def forward(self, enc_h: torch.Tensor, pred_g: torch.Tensor) -> torch.Tensor:
        return self.joint_net(self.enc(enc_h) + self.pred(pred_g))


class HaasJaModel(nn.Module):
    """Standalone pure-PyTorch Haas-ja-v1.5 with optional Focus BranchSite placeholder."""

    def __init__(
        self,
        vocab_size: int = 3072,
        n_durations: int = 5,
        mode_tags: int = 1,
        *,
        n_layers: int = 24,
        d_model: int = 1024,
        n_heads: int = 8,
        ff_exp: int = 4,
        kernel_size: int = 9,
        pred_hidden: int = 640,
        pred_layers: int = 2,
        pred_num_heads: int = 5,
        pred_head_dim: int = 64,
        joint_dim: int = 640,
    ) -> None:
        super().__init__()
        self._arch_kwargs: Dict[str, Any] = {
            "vocab_size": int(vocab_size),
            "n_durations": int(n_durations),
            "mode_tags": int(mode_tags),
            "n_layers": int(n_layers),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "ff_exp": int(ff_exp),
            "kernel_size": int(kernel_size),
            "pred_hidden": int(pred_hidden),
            "pred_layers": int(pred_layers),
            "pred_num_heads": int(pred_num_heads),
            "pred_head_dim": int(pred_head_dim),
            "joint_dim": int(joint_dim),
        }
        self.vocab_size = int(vocab_size)
        self.blank_id = int(vocab_size)
        self.durations = list(range(int(n_durations)))
        self.max_symbols = 10
        self.preprocessor = HaasPreprocessor()
        self.encoder = HaasEncoder(
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            ff_exp=ff_exp,
            kernel_size=kernel_size,
        )
        self.prednet = HaasPredNet(
            vocab_with_blank=int(vocab_size) + 1,
            hidden=pred_hidden,
            num_layers=pred_layers,
            num_heads=pred_num_heads,
            head_dim=pred_head_dim,
        )
        self.joint = HaasJoint(
            enc_dim=d_model,
            pred_dim=pred_hidden,
            joint_dim=joint_dim,
            out_dim=int(vocab_size) + 1 + int(n_durations),
        )
        self.mode_term = nn.Parameter(torch.zeros(mode_tags, pred_hidden))
        # Placeholder for ReDimNet2-B6 Focus speaker branch (13.12M) — tracked & deletable as BranchSite!
        self.focus_branch_param_count: int = 0
        self.focus_branch_folded: bool = False
        self.tokenizer: Optional[spm.SentencePieceProcessor] = None
        self._tokenizer_bytes: Optional[bytes] = None

    def architecture_kwargs(self) -> Dict[str, Any]:
        return dict(self._arch_kwargs)

    def get_tokenizer_bytes(self) -> Optional[bytes]:
        if self.tokenizer is not None and hasattr(self.tokenizer, "serialized_model_proto"):
            proto = self.tokenizer.serialized_model_proto()
            if proto:
                return bytes(proto)
        return self._tokenizer_bytes

    def set_tokenizer_bytes(self, proto_bytes: bytes) -> None:
        raw = bytes(proto_bytes)
        sp = spm.SentencePieceProcessor()
        sp.load_from_serialized_proto(raw)
        self.tokenizer = sp
        self._tokenizer_bytes = raw

    def encode_audio(self, wavs: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mel, mel_len = self.preprocessor(wavs, lengths)
        return self.encoder(mel.to(next(self.encoder.parameters()).dtype), mel_len)

    @torch.no_grad()
    def greedy_decode_one(self, enc_out: torch.Tensor, enc_len: int, mode: str = "intended") -> str:
        """Greedy TDT decoding of one utterance (enc_out: (T, d_model))."""
        dev = enc_out.device
        dt = enc_out.dtype
        # Pre-project ALL encoder frames in one fast matmul!
        enc_proj = self.joint.enc(enc_out[:enc_len])  # (T, joint_dim)
        pred_hidden = int(self.mode_term.shape[-1])
        mode_vec = (
            self.mode_term[0].to(dt)
            if (mode == "intended" and self.mode_term.shape[0] > 0)
            else torch.zeros(pred_hidden, device=dev, dtype=dt)
        )

        state = self.prednet.init_state(dev)

        def _emb_vec(idx: int) -> torch.Tensor:
            return (
                self.prednet.embed.lookup_one(idx, dt)
                if hasattr(self.prednet.embed, "lookup_one")
                else self.prednet.embed.weight[idx].to(dt)
            )

        # Start token = blank_id
        x0 = _emb_vec(self.blank_id) + mode_vec
        g, state = self.prednet.step(x0, state)
        pred_proj = self.joint.pred(g)

        num_labels = self.blank_id + 1
        t = 0
        last_time, repeats = -1, 0
        labels: List[int] = []

        while t < enc_len:
            label_time = t
            logits = self.joint.joint_net(enc_proj[t] + pred_proj)
            label = int(logits[:num_labels].argmax().item())
            dur = self.durations[int(logits[num_labels:].argmax().item())]
            if label == self.blank_id and dur == 0:
                dur = 1
            t += dur
            while label == self.blank_id and t < enc_len:
                label_time = t
                logits = self.joint.joint_net(enc_proj[t] + pred_proj)
                label = int(logits[:num_labels].argmax().item())
                dur = self.durations[int(logits[num_labels:].argmax().item())]
                if label == self.blank_id and dur == 0:
                    dur = 1
                t += dur
            if label == self.blank_id:
                continue
            labels.append(label)
            repeats = repeats + 1 if last_time == label_time else 1
            last_time = label_time
            xn = _emb_vec(label) + mode_vec
            g, state = self.prednet.step(xn, state)
            pred_proj = self.joint.pred(g)
            if t < enc_len and repeats >= self.max_symbols and last_time == t:
                t += 1

        if self.tokenizer is not None:
            return self.tokenizer.decode(labels)
        return " ".join(str(i) for i in labels)

    def init_stream_state(
        self,
        device: torch.device | str,
        dtype: torch.dtype,
        chunk_frames: int = 16,
        left_context: int = 64,
        right_context: int = 8,
        mode: str = "intended",
    ) -> HaasStreamState:
        """Initialize a cache-aware streaming state for Conformer + TDT/KDA live decoding."""
        _ = (device, dtype)
        n_layers = len(self.encoder.layers)
        return HaasStreamState(
            chunk_frames=int(chunk_frames),
            left_context=int(left_context),
            right_context=int(right_context),
            mel_buffer=None,
            attn_k_cache=[None] * n_layers,
            attn_v_cache=[None] * n_layers,
            conv_cache=[None] * n_layers,
            pred_state=None,
            pred_proj=None,
            carry_skip=0,
            last_time=-1,
            repeats=0,
            global_frame_offset=0,
            emitted_labels=[],
            mode=mode,
        )

    @torch.no_grad()
    def decode_frames_incremental(self, enc_frames: torch.Tensor, state: HaasStreamState) -> str:
        """Incrementally run TDT+KDA greedy decoding on committed encoder frames `(T, d_model)`.

        Returns the newly decoded text delta while keeping `state.emitted_labels` as source of truth.
        """
        t_len = int(enc_frames.shape[0])
        if t_len <= 0:
            return ""
        dev = enc_frames.device
        dt = enc_frames.dtype
        enc_proj = self.joint.enc(enc_frames)
        pred_hidden = int(self.mode_term.shape[-1])
        mode_vec = (
            self.mode_term[0].to(device=dev, dtype=dt)
            if (state.mode == "intended" and self.mode_term.shape[0] > 0)
            else torch.zeros(pred_hidden, device=dev, dtype=dt)
        )

        def _emb_vec(idx: int) -> torch.Tensor:
            return (
                self.prednet.embed.lookup_one(idx, dt)
                if hasattr(self.prednet.embed, "lookup_one")
                else self.prednet.embed.weight[idx].to(device=dev, dtype=dt)
            )

        if state.pred_state is None or state.pred_proj is None:
            p_state = self.prednet.init_state(dev)
            x0 = _emb_vec(self.blank_id) + mode_vec
            g, p_state = self.prednet.step(x0, p_state)
            state.pred_state = p_state
            state.pred_proj = self.joint.pred(g)

        prev_len = len(state.emitted_labels)
        prev_text = (
            self.tokenizer.decode(state.emitted_labels)
            if (self.tokenizer is not None and prev_len > 0)
            else ""
        )

        num_labels = self.blank_id + 1
        t = int(state.carry_skip)
        g_off = int(state.global_frame_offset)
        last_time = int(state.last_time)
        repeats = int(state.repeats)
        p_state = state.pred_state
        pred_proj = state.pred_proj

        while t < t_len:
            label_time = g_off + t
            logits = self.joint.joint_net(enc_proj[t] + pred_proj)
            label = int(logits[:num_labels].argmax().item())
            dur = self.durations[int(logits[num_labels:].argmax().item())]
            if label == self.blank_id and dur == 0:
                dur = 1
            t += dur
            while label == self.blank_id and t < t_len:
                label_time = g_off + t
                logits = self.joint.joint_net(enc_proj[t] + pred_proj)
                label = int(logits[:num_labels].argmax().item())
                dur = self.durations[int(logits[num_labels:].argmax().item())]
                if label == self.blank_id and dur == 0:
                    dur = 1
                t += dur
            if label == self.blank_id:
                continue
            state.emitted_labels.append(label)
            repeats = repeats + 1 if last_time == label_time else 1
            last_time = label_time
            xn = _emb_vec(label) + mode_vec
            g, p_state = self.prednet.step(xn, p_state)
            pred_proj = self.joint.pred(g)
            if t < t_len and repeats >= self.max_symbols and last_time == (g_off + t):
                t += 1

        state.pred_state = p_state
        state.pred_proj = pred_proj
        state.carry_skip = max(0, t - t_len)
        state.last_time = last_time
        state.repeats = repeats
        state.global_frame_offset = g_off + t_len

        if len(state.emitted_labels) == prev_len:
            return ""
        if self.tokenizer is not None:
            full_text = self.tokenizer.decode(state.emitted_labels)
            return full_text[len(prev_text):] if full_text.startswith(prev_text) else full_text
        return " ".join(str(i) for i in state.emitted_labels[prev_len:])

    @torch.no_grad()
    def transcribe_streaming(
        self,
        wav: torch.Tensor,
        chunk_frames: int = 16,
        left_context: int = 64,
        right_context: int = 8,
        mode: str = "intended",
    ) -> Tuple[str, Dict[str, float]]:
        """Stream a 16 kHz utterance (1D or `(1, N)`) through halo-aligned ConvSubsampling + cache-aware Conformer + TDT/KDA."""
        if wav.ndim == 1:
            wav_2d = wav.unsqueeze(0)
        elif wav.ndim == 2 and wav.shape[0] == 1:
            wav_2d = wav
        else:
            raise ValueError(f"Expected 1D or (1, samples) waveform, got shape {tuple(wav.shape)}")

        dev = wav_2d.device
        enc_dt = next((p.dtype for p in self.encoder.parameters() if p.is_floating_point()), torch.bfloat16)
        n_samples = int(wav_2d.shape[1])
        audio_sec = n_samples / 16000.0
        lengths = torch.tensor([n_samples], dtype=torch.long, device=dev)

        is_cuda = wav_2d.is_cuda
        if is_cuda:
            torch.cuda.synchronize(dev)
        t_total_0 = time.perf_counter()

        mel, mel_len = self.preprocessor(wav_2d, lengths)
        t_mel = int(mel_len[0].item())
        mel_valid = mel[:, :, :t_mel].to(device=dev, dtype=enc_dt)

        # Exact 3x stride-2 (8x) downsampling frame count matching ConvSubsampling
        total_enc_len = t_mel
        for _ in range(3):
            total_enc_len = (total_enc_len + 2 * 1 - 3) // 2 + 1
        total_enc_len = max(1, total_enc_len)

        state = self.init_stream_state(
            device=dev,
            dtype=enc_dt,
            chunk_frames=chunk_frames,
            left_context=left_context,
            right_context=right_context,
            mode=mode,
        )

        # Stride-8 aligned 2-frame encoder halo (16 mel frames = 160 ms) completely covers
        # the 3x Conv2d(k=3, s=2, p=1) receptive field [8t-7, 8t+7] for bit-accurate subsampling.
        chunk_ms: List[float] = []
        halo_enc = 2
        step = max(1, int(chunk_frames))
        rc = max(0, int(right_context))
        start_enc = 0

        while start_enc < total_enc_len:
            if is_cuda:
                torch.cuda.synchronize(dev)
            tc0 = time.perf_counter()

            commit = min(step, total_enc_len - start_enc)
            end_enc = min(total_enc_len, start_enc + step + rc)
            is_final = (start_enc + commit) >= total_enc_len

            pad_enc_left = min(start_enc, halo_enc)
            mel_start = 8 * (start_enc - pad_enc_left)
            if end_enc >= total_enc_len:
                mel_end = t_mel
            else:
                mel_end = min(t_mel, 8 * (end_enc + halo_enc))

            mel_slice = mel_valid[:, :, mel_start:mel_end]
            slice_len = torch.tensor([mel_slice.shape[2]], dtype=torch.long, device=dev)
            x_sub, _ = self.encoder.pre_encode(mel_slice.transpose(1, 2), slice_len)
            win_len = end_enc - start_enc
            x_win = x_sub[:, pad_enc_left : pad_enc_left + win_len, :]

            enc_committed = self.encoder.forward_subsampled_chunk(
                x_win, state, commit_frames=commit, is_final=is_final
            )
            self.decode_frames_incremental(enc_committed[0], state)

            if is_cuda:
                torch.cuda.synchronize(dev)
            chunk_ms.append((time.perf_counter() - tc0) * 1000.0)
            start_enc += commit

        if is_cuda:
            torch.cuda.synchronize(dev)
        total_ms = (time.perf_counter() - t_total_0) * 1000.0

        transcript = (
            self.tokenizer.decode(state.emitted_labels)
            if self.tokenizer is not None
            else " ".join(str(i) for i in state.emitted_labels)
        )
        mean_ms = float(np.mean(chunk_ms)) if chunk_ms else 0.0
        p95_ms = float(np.percentile(chunk_ms, 95)) if chunk_ms else 0.0
        rtfx = audio_sec / max(total_ms / 1000.0, 1e-6)
        stats: Dict[str, float] = {
            "num_chunks": float(len(chunk_ms)),
            "audio_sec": round(audio_sec, 4),
            "total_ms": round(total_ms, 3),
            "mean_chunk_ms": round(mean_ms, 3),
            "p95_chunk_ms": round(p95_ms, 3),
            "rtfx": round(rtfx, 2),
            "chunk_frames": float(step),
            "left_context": float(left_context),
            "right_context": float(rc),
        }
        return transcript, stats


def load_haas_from_nemo(nemo_path: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> HaasJaModel:
    """Load Haas-ja-v1.5.nemo into pure-PyTorch HaasJaModel in < 2s."""
    nemo_path = Path(nemo_path)
    with tarfile.open(nemo_path) as tar:
        members = {m.name.removeprefix("./"): m for m in tar.getmembers()}
        cfg = yaml.safe_load(tar.extractfile(members["model_config.yaml"]).read().decode("utf-8"))
        tok_name = str(cfg["tokenizer"]["model_path"]).removeprefix("nemo:")
        tok_bytes = tar.extractfile(members[tok_name]).read()
        ckpt_name = [k for k in members if k.endswith(".ckpt")][0]
        sd = torch.load(io.BytesIO(tar.extractfile(members[ckpt_name]).read()), map_location="cpu", weights_only=True)

    sp = spm.SentencePieceProcessor()
    sp.load_from_serialized_proto(tok_bytes)
    vocab_size = int(cfg["decoder"]["vocab_size"])
    n_dur = int(cfg["joint"]["num_extra_outputs"])

    model = HaasJaModel(vocab_size=vocab_size, n_durations=n_dur)
    model.tokenizer = sp
    model._tokenizer_bytes = tok_bytes

    # Count ReDimNet2-B6 Focus speaker branch params (for BranchSite accounting)
    focus_p = sum(v.numel() for k, v in sd.items() if k.startswith("speaker_embedder.") or k.startswith("speaker_modulation."))
    model.focus_branch_param_count = int(focus_p)

    # Map NeMo state dict keys -> HaasJaModel keys
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("speaker_embedder.") or k.startswith("speaker_modulation."):
            continue
        if k == "mode_tags.prednet_term":
            mapped["mode_term"] = v
        elif k.startswith("decoder.prediction.dec_rnn."):
            mapped["prednet." + k.removeprefix("decoder.prediction.dec_rnn.")] = v
        elif k.startswith("preprocessor.featurizer."):
            mapped["preprocessor." + k.removeprefix("preprocessor.featurizer.")] = v
        elif k == "decoder.prediction.embed.weight":
            mapped["prednet.embed.weight"] = v
        else:
            mapped[k] = v

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Haas weight load mismatch! missing={missing[:10]}, unexpected={unexpected[:10]}")

    return model.to(device=device, dtype=dtype).eval()


def extract_haas_sites(
    model: HaasJaModel,
    include_subspaces: bool = True,
    include_conv_pw: bool = True,
    include_branch: bool = True,
    include_joint: bool = True,
    min_neuron_ratio: float = 0.08,
    min_subspace_ratio: float = 0.12,
) -> List[CircuitSite]:
    """Extract ordered typed CircuitSites from HaasJaModel."""
    sites: List[CircuitSite] = []

    if include_branch and model.focus_branch_param_count > 0 and not model.focus_branch_folded:
        def _fold_focus(m: HaasJaModel) -> None:
            m.focus_branch_folded = True
            m.focus_branch_param_count = 0

        sites.append(
            BranchSite(
                name="branch.focus_redimnet2_film",
                stage=-1,
                group="focus_branch",
                module_paths=["speaker_embedder", "speaker_modulation"],
                param_count=model.focus_branch_param_count,
                fold_fn=_fold_focus,
            )
        )

    for i, layer in enumerate(model.encoder.layers):
        # 1. Macaron FFN1 (0.5x residual)
        ff1 = getattr(layer, "feed_forward1", None)
        if ff1 is not None and hasattr(ff1, "linear1") and hasattr(ff1, "linear2"):
            sites.append(
                NeuronSite(
                    name=f"enc.{i}.ff1",
                    stage=i,
                    group="macaron_ff1",
                    up_module=ff1.linear1,
                    down_module=ff1.linear2,
                    up_path=f"encoder.layers.{i}.feed_forward1.linear1",
                    down_path=f"encoder.layers.{i}.feed_forward1.linear2",
                    output_scale=0.5,
                    min_keep_ratio=min_neuron_ratio,
                )
            )
        # 2. RelPos MHSA projections (DW-C-SVD)
        attn = getattr(layer, "self_attn", None)
        if include_subspaces and attn is not None:
            for p_name in ("linear_q", "linear_k", "linear_v", "linear_out", "linear_pos"):
                mod = getattr(attn, p_name, None)
                if isinstance(mod, nn.Linear):
                    sites.append(
                        SubspaceSite(
                            name=f"enc.{i}.attn.{p_name}",
                            stage=i,
                            group="enc_attn",
                            module=mod,
                            path=f"encoder.layers.{i}.self_attn.{p_name}",
                            min_keep_ratio=min_subspace_ratio,
                        )
                    )
        # 3. Conformer Conv pointwise projections (DW-C-SVD)
        conv = getattr(layer, "conv", None)
        if include_conv_pw and conv is not None:
            for p_name in ("pointwise_conv1", "pointwise_conv2"):
                mod = getattr(conv, p_name, None)
                if isinstance(mod, (nn.Conv1d, nn.Linear)):
                    sites.append(
                        SubspaceSite(
                            name=f"enc.{i}.conv.{p_name}",
                            stage=i,
                            group="enc_conv_pw",
                            module=mod,
                            path=f"encoder.layers.{i}.conv.{p_name}",
                            is_conv1d=isinstance(mod, nn.Conv1d),
                            min_keep_ratio=min_subspace_ratio,
                        )
                    )
        # 4. Macaron FFN2 (0.5x residual)
        ff2 = getattr(layer, "feed_forward2", None)
        if ff2 is not None and hasattr(ff2, "linear1") and hasattr(ff2, "linear2"):
            sites.append(
                NeuronSite(
                    name=f"enc.{i}.ff2",
                    stage=i,
                    group="macaron_ff2",
                    up_module=ff2.linear1,
                    down_module=ff2.linear2,
                    up_path=f"encoder.layers.{i}.feed_forward2.linear1",
                    down_path=f"encoder.layers.{i}.feed_forward2.linear2",
                    output_scale=0.5,
                    min_keep_ratio=min_neuron_ratio,
                )
            )

    if include_joint:
        sites.append(
            SubspaceSite(
                name="joint.enc",
                stage=len(model.encoder.layers),
                group="joint",
                module=model.joint.enc,
                path="joint.enc",
                min_keep_ratio=0.25,
            )
        )

    return sites


def _compute_haas_subsampled_lengths(model: HaasJaModel, lengths: torch.Tensor) -> torch.Tensor:
    hop = int(getattr(getattr(model, "preprocessor", None), "hop_length", 160))
    out_len = torch.floor_divide(lengths, hop)
    for _ in range(3):
        out_len = torch.div(out_len + 2 * 1 - 3, 2, rounding_mode="floor") + 1
    return out_len.clamp_min(1)


def make_haas_profile(
    use_graph: bool = False,
    include_subspaces: bool = True,
    include_conv_pw: bool = True,
    include_branch: bool = True,
    include_joint: bool = True,
    min_neuron_ratio: float = 0.08,
    min_subspace_ratio: float = 0.12,
):
    """Build a `ModelProfile` specializing KIRI's unified pipeline for Haas FastConformer-TDT."""
    from kiri.profiles import ModelProfile

    def _run_fn(model: nn.Module, batch):
        if isinstance(batch, dict):
            return model.encode_audio(batch["wavs"], batch["lengths"])
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            return model.encode_audio(batch[0], batch[1])
        return model(batch)

    def _task_loss_fn(model: nn.Module, batch, out) -> torch.Tensor:
        if isinstance(out, tuple) and len(out) == 2:
            enc_h, enc_len = out
        else:
            return out.float().pow(2).sum()

        # Frame-level TDT pseudo-label CE loss (summed for utterance-invariant Fisher scaling)
        if hasattr(model, "joint") and hasattr(model.joint, "enc") and hasattr(model.joint, "joint_net"):
            b_sz, t_max, _ = enc_h.shape
            mask = torch.arange(t_max, device=enc_h.device).unsqueeze(0) < enc_len.unsqueeze(1)
            valid_h = enc_h[mask]
            if valid_h.numel() == 0:
                return enc_h.float().sum() * 0.0
            logits = model.joint.joint_net(model.joint.enc(valid_h))
            num_labels = int(getattr(model, "blank_id", logits.shape[-1] - 1)) + 1
            label_logits = logits[:, :num_labels].float()
            if isinstance(batch, dict) and "pseudo_labels" in batch:
                targets = batch["pseudo_labels"].to(device=label_logits.device, dtype=torch.long)
                return F.cross_entropy(label_logits, targets[: label_logits.shape[0]], reduction="sum")
            with torch.no_grad():
                pseudo = label_logits.argmax(dim=-1)
            return F.cross_entropy(label_logits, pseudo, reduction="sum")
        return enc_h.float().pow(2).sum()

    def _active_lengths_fn(model: nn.Module, batch, _sites: Sequence[CircuitSite]):
        lengths = None
        if isinstance(batch, dict):
            lengths = batch.get("lengths")
        elif isinstance(batch, (tuple, list)) and len(batch) >= 2 and isinstance(batch[1], torch.Tensor):
            lengths = batch[1]
        if lengths is None:
            return None
        return _compute_haas_subsampled_lengths(model, lengths)  # type: ignore[arg-type]

    def _batch_utterances_fn(batch) -> int:
        if isinstance(batch, dict) and isinstance(batch.get("wavs"), torch.Tensor):
            return int(batch["wavs"].shape[0])
        if isinstance(batch, (tuple, list)) and batch and isinstance(batch[0], torch.Tensor):
            return int(batch[0].shape[0])
        return 1

    def _discover_sites_fn(model: nn.Module, _batches):
        s = extract_haas_sites(
            model,  # type: ignore[arg-type]
            include_subspaces=include_subspaces,
            include_conv_pw=include_conv_pw,
            include_branch=include_branch,
            include_joint=include_joint,
            min_neuron_ratio=min_neuron_ratio,
            min_subspace_ratio=min_subspace_ratio,
        )
        return s, []

    return ModelProfile(
        name="haas",
        arch_backend="haas",
        run_fn=_run_fn,
        task_loss_fn=_task_loss_fn,
        active_lengths_fn=_active_lengths_fn,
        batch_utterances_fn=_batch_utterances_fn,
        discover_sites_fn=(None if use_graph else _discover_sites_fn),
        activation_for_site_fn=lambda _s: "swish",
    )


def make_haas_bilingual_profile(
    use_graph: bool = False,
    include_subspaces: bool = True,
    include_conv_pw: bool = True,
    include_branch: bool = True,
    include_joint: bool = True,
    min_neuron_ratio: float = 0.08,
    min_subspace_ratio: float = 0.12,
    preserve_languages: Tuple[str, ...] = ("ja", "en"),
    contrast_beta: float = 0.0,
):
    """Build a bilingual JA+EN `ModelProfile` that disables contrastive suppression and keeps full vocab."""
    base = make_haas_profile(
        use_graph=use_graph,
        include_subspaces=include_subspaces,
        include_conv_pw=include_conv_pw,
        include_branch=include_branch,
        include_joint=include_joint,
        min_neuron_ratio=min_neuron_ratio,
        min_subspace_ratio=min_subspace_ratio,
    )

    def _full_vocab_fn(model: nn.Module) -> List[int]:
        v_sz = int(getattr(model, "vocab_size", 3072))
        return list(range(v_sz))

    prof = base.with_overrides(
        name="haas_bilingual",
        mandatory_vocab_fn=_full_vocab_fn,
    )
    prof.preserve_languages = tuple(preserve_languages)
    prof.contrast_beta = float(contrast_beta)
    return prof


def get_haas_prenorm_groups(
    model: HaasJaModel,
) -> List[Tuple[nn.Module, List[Tuple[str, nn.Module, str]]]]:
    """Return safe single-PreNorm consumer groups for Haas Conformer encoder layers.

    Never includes `layer.norm_out` because residual connections cross it.
    """
    groups: List[Tuple[nn.Module, List[Tuple[str, nn.Module, str]]]] = []
    for i, layer in enumerate(model.encoder.layers):
        if not (hasattr(layer, "norm_feed_forward1") and hasattr(layer, "feed_forward1") and hasattr(layer, "self_attn")):
            continue
        groups.append(
            (
                layer.norm_feed_forward1,
                [(f"enc.{i}.ff1", layer.feed_forward1.linear1, "cov_in")],
            )
        )
        groups.append(
            (
                layer.norm_self_att,
                [
                    (f"enc.{i}.attn.linear_q", layer.self_attn.linear_q, "cov_ss"),
                    (f"enc.{i}.attn.linear_k", layer.self_attn.linear_k, "cov_ss"),
                    (f"enc.{i}.attn.linear_v", layer.self_attn.linear_v, "cov_ss"),
                ],
            )
        )
        groups.append(
            (
                layer.norm_conv,
                [(f"enc.{i}.conv.pointwise_conv1", layer.conv.pointwise_conv1, "cov_ss")],
            )
        )
        groups.append(
            (
                layer.norm_feed_forward2,
                [(f"enc.{i}.ff2", layer.feed_forward2.linear1, "cov_in")],
            )
        )
    return groups


def haas_real_transcript_pullback_loss(
    model: HaasJaModel,
    enc_h: torch.Tensor,
    enc_len: torch.Tensor,
    ref_texts: Sequence[str],
    mode: str = "intended",
) -> torch.Tensor:
    """Compute transcript-conditioned TDT pseudo-target CE pullback loss (labels + 0.25 * duration)."""
    dev = enc_h.device
    dt = enc_h.dtype
    batch_size = int(enc_h.shape[0])
    num_labels = int(getattr(model, "blank_id", model.vocab_size)) + 1

    def _emb_vec(idx: int) -> torch.Tensor:
        return (
            model.prednet.embed.lookup_one(idx, dt)
            if hasattr(model.prednet.embed, "lookup_one")
            else model.prednet.embed.weight[idx].to(dt)
        )

    pred_projs: List[torch.Tensor] = []
    with torch.no_grad():
        pred_hidden = int(model.mode_term.shape[-1])
        mode_vec = (
            model.mode_term[0].to(dev, dt)
            if (mode == "intended" and model.mode_term.shape[0] > 0)
            else torch.zeros(pred_hidden, device=dev, dtype=dt)
        )
        for b in range(batch_size):
            state = model.prednet.init_state(dev)
            g, state = model.prednet.step(_emb_vec(model.blank_id) + mode_vec, state)
            p_states = [model.joint.pred(g)]
            if model.tokenizer is not None and b < len(ref_texts) and ref_texts[b]:
                tok_ids = model.tokenizer.encode(ref_texts[b])[:48]
                for tid in tok_ids:
                    g, state = model.prednet.step(_emb_vec(int(tid)) + mode_vec, state)
                    p_states.append(model.joint.pred(g))
            pred_projs.append(torch.stack(p_states, dim=0).mean(dim=0))

    total_loss: Optional[torch.Tensor] = None
    for b in range(batch_size):
        t_b = int(enc_len[b].item())
        if t_b <= 0:
            continue
        enc_proj_b = model.joint.enc(enc_h[b, :t_b])
        logits = model.joint.joint_net(enc_proj_b + pred_projs[b].unsqueeze(0))
        label_logits = logits[:, :num_labels].float()
        dur_logits = logits[:, num_labels:].float()
        with torch.no_grad():
            label_tgt = label_logits.argmax(dim=-1)
            dur_tgt = dur_logits.argmax(dim=-1) if dur_logits.shape[-1] > 0 else None
        loss_b = F.cross_entropy(label_logits, label_tgt, reduction="sum")
        if dur_tgt is not None:
            loss_b = loss_b + 0.25 * F.cross_entropy(dur_logits, dur_tgt, reduction="sum")
        total_loss = loss_b if total_loss is None else (total_loss + loss_b)

    if total_loss is None:
        return enc_h.float().sum() * 0.0
    return total_loss


def get_haas_dark_matter_specs(
    model: HaasJaModel,
    linear_mode: str = "w8",
    embed_mode: str = "int8",
) -> List[Tuple[str, str]]:
    """Return `(dotted_path, mode_str)` specs for Haas auxiliary ('dark matter') modules."""
    specs: List[Tuple[str, str]] = [
        ("encoder.pre_encode.out", linear_mode),
        ("joint.enc", linear_mode),
        ("joint.pred", linear_mode),
        ("joint.joint_net.2", linear_mode),
        ("prednet.embed", embed_mode),
    ]
    for sub_name, mod in model.prednet.layers.named_modules():
        if isinstance(mod, nn.Linear):
            if mod.in_features < 64 or mod.out_features < 64:
                continue
            specs.append((f"prednet.layers.{sub_name}", linear_mode))
    return specs
