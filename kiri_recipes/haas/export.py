"""Multi-Function Graph IR v2 Exporter for `HaasJaModel` (FastConformer + KDA + TDT).

Exports FP32/FP16 and KIRI-optimized (`SeedVQLinear`, `LRQLinear`, `QuantizedLinear`,
`SharedBasisLinear`, `AffineBypassFFN`, `LICMCachedLinear`, `SubBlockBypass`) Haas
models into a single `kiri_graph.json` (v2) + single deduplicated `model.safetensors`
bundle compatible with Python `BundleSession` and Browser WebGPU/WASM `KiriBundleSession`.

Supported modes:
  - `mode="offline"` (`pipeline.type = "tdt_greedy"`):
      `encoder` (webgpu) + `prednet_step` (cpu) + `joint_step` (cpu)
  - `mode="streaming"` (`pipeline.type = "streaming_cached"` + inner `tdt_greedy`):
      `pre_encode` (webgpu) + `encoder_chunk` (webgpu) + `prednet_step` (cpu) + `joint_step` (cpu)
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.kit import (
    ConstTensor,
    TraceableResidualBypass,
    bundle_runtime_summary,
    choose_safe_trace_len,
    extract_anchor_1,
    import_kiri_runtime,
    is_residual_bypass_block,
    is_sub_block_bypass,
    make_sub_block_const,
    normalize_activation_dtype,
)
from kiri_recipes.haas.model import (
    ConformerConvModule,
    ConformerLayer,
    HaasJaModel,
    KDALayer,
    RelPosSelfAttention,
    RelPositionalEncoding,
)


def compute_haas_enc_len(mel_frames: int) -> int:
    """Compute exact 3x stride-2 ConvSubsampling output frames for a mel length."""
    t = int(mel_frames)
    for _ in range(3):
        t = (t + 2 * 1 - 3) // 2 + 1
    return max(1, t)


def make_haas_pos_emb(t_enc: int, d_model: int) -> np.ndarray:
    """Build exact NeMo symmetric relative positional embeddings `[1, 2*t_enc - 1, d_model]`."""
    t = int(t_enc)
    positions = torch.arange(t - 1, -t, -1, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, int(d_model), 2, dtype=torch.float32) * (-math.log(10000.0) / float(d_model))
    )
    pe = torch.zeros(2 * t - 1, int(d_model), dtype=torch.float32)
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe.unsqueeze(0).contiguous().numpy()


def _prepare_cpu_f32_module(model: HaasJaModel) -> HaasJaModel:
    """Return a detached CPU FP32-cast copy for tracing without mutating the caller's model.

    Floating dense parameters/buffers (LayerNorm, BatchNorm, nn.Linear, nn.Conv, nn.Embedding,
    mode_term, KDA params) are cast to FP32 on CPU so tracing runs cleanly in eager PyTorch
    while preserving quantized integer/packed codes & FP16 scales in KIRI layers untouched.
    """
    m = copy.deepcopy(model).cpu().eval()
    for mod in m.modules():
        cls_name = mod.__class__.__name__
        if cls_name in (
            "SeedVQLinear",
            "E8VQLinear",
            "SeedVQConv1d",
            "QuantizedLinear",
            "QuantizedConv1d",
            "QuantizedEmbedding",
        ):
            # Keep quantized codes/qweights & scales intact; cast float bias if present
            b = getattr(mod, "bias", None)
            if isinstance(b, nn.Parameter) and b.is_floating_point() and b.dtype != torch.float32:
                b.data = b.data.float()
            continue
        for _pname, p in mod.named_parameters(recurse=False):
            if p is not None and p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.float()
        for _bname, buf in mod.named_buffers(recurse=False):
            if buf is not None and buf.is_floating_point() and buf.dtype != torch.float32:
                buf.data = buf.data.float()
    return m


# ---------------------------------------------------------------------------
# Traceable Offline & Streaming Encoder Wrappers
# ---------------------------------------------------------------------------


class _TraceableRelPosAttentionOffline(nn.Module):
    """Traceable offline `RelPosSelfAttention` using `kiri_runtime.RelShift`."""

    def __init__(self, attn: RelPosSelfAttention) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.d_model = int(attn.d_model)
        self.h = int(attn.h)
        self.d_k = int(attn.d_k)
        self.inv_sqrt_dk = 1.0 / math.sqrt(float(self.d_k))
        self.linear_q = attn.linear_q
        self.linear_k = attn.linear_k
        self.linear_v = attn.linear_v
        self.linear_out = attn.linear_out
        self.linear_pos = attn.linear_pos
        self.bias_u = ConstTensor(attn.pos_bias_u.detach().float().reshape(1, 1, self.h, self.d_k))
        self.bias_v = ConstTensor(attn.pos_bias_v.detach().float().reshape(1, 1, self.h, self.d_k))
        self.rel_shift = kr.RelShift()

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, anchor_1: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).reshape(b, t, self.h, self.d_k)
        k = self.linear_k(x).reshape(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).reshape(b, t, self.h, self.d_k).transpose(1, 2)
        p_len = pos_emb.shape[1]
        p = self.linear_pos(pos_emb).reshape(1, p_len, self.h, self.d_k).transpose(1, 2)

        q_u = (q + self.bias_u(anchor_1)).transpose(1, 2)
        q_v = (q + self.bias_v(anchor_1)).transpose(1, 2)

        ac = torch.matmul(q_u, k.transpose(-2, -1))
        bd = torch.matmul(q_v, p.transpose(-2, -1))
        bd = self.rel_shift(bd)
        scores = (ac + bd) * self.inv_sqrt_dk
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.d_model)
        return self.linear_out(out)


class _TraceableConformerConvOffline(nn.Module):
    """Traceable offline `ConformerConvModule` with last-axis GLU + BN-foldable depthwise Conv1d."""

    def __init__(self, conv: ConformerConvModule) -> None:
        super().__init__()
        self.pointwise_conv1 = conv.pointwise_conv1
        self.depthwise_conv = conv.depthwise_conv
        self.batch_norm = conv.batch_norm
        self.pointwise_conv2 = conv.pointwise_conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pointwise_conv1(x.transpose(1, 2))
        h = F.glu(h.transpose(1, 2), dim=-1).transpose(1, 2)
        h = self.depthwise_conv(h)
        h = self.batch_norm(h)
        h = F.silu(h)
        h = self.pointwise_conv2(h)
        return h.transpose(1, 2)


class _TraceableConformerLayerOffline(nn.Module):
    """Traceable offline `ConformerLayer` handling `AffineBypassFFN`, `SubBlockBypass`, and quantized ops."""

    def __init__(self, layer: ConformerLayer) -> None:
        super().__init__()
        self.norm_feed_forward1 = layer.norm_feed_forward1
        self.ff1_bypass = is_sub_block_bypass(layer.feed_forward1)
        self.ff1_const = make_sub_block_const(layer.feed_forward1, scale=0.5) if self.ff1_bypass else None
        self.feed_forward1 = None if self.ff1_bypass else layer.feed_forward1

        self.norm_self_att = layer.norm_self_att
        self.attn_bypass = is_sub_block_bypass(layer.self_attn)
        self.attn_const = make_sub_block_const(layer.self_attn, scale=1.0) if self.attn_bypass else None
        self.self_attn = None if self.attn_bypass else _TraceableRelPosAttentionOffline(layer.self_attn)

        self.norm_conv = layer.norm_conv
        self.conv_bypass = is_sub_block_bypass(layer.conv)
        self.conv_const = make_sub_block_const(layer.conv, scale=1.0) if self.conv_bypass else None
        self.conv = None if self.conv_bypass else _TraceableConformerConvOffline(layer.conv)

        self.norm_feed_forward2 = layer.norm_feed_forward2
        self.ff2_bypass = is_sub_block_bypass(layer.feed_forward2)
        self.ff2_const = make_sub_block_const(layer.feed_forward2, scale=0.5) if self.ff2_bypass else None
        self.feed_forward2 = None if self.ff2_bypass else layer.feed_forward2

        self.norm_out = layer.norm_out

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, anchor_1: torch.Tensor) -> torch.Tensor:
        if not self.ff1_bypass and self.feed_forward1 is not None:
            x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        elif self.ff1_const is not None:
            x = x + self.ff1_const(anchor_1)

        if not self.attn_bypass and self.self_attn is not None:
            x = x + self.self_attn(self.norm_self_att(x), pos_emb, anchor_1)
        elif self.attn_const is not None:
            x = x + self.attn_const(anchor_1)

        if not self.conv_bypass and self.conv is not None:
            x = x + self.conv(self.norm_conv(x))
        elif self.conv_const is not None:
            x = x + self.conv_const(anchor_1)

        if not self.ff2_bypass and self.feed_forward2 is not None:
            x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        elif self.ff2_const is not None:
            x = x + self.ff2_const(anchor_1)

        return self.norm_out(x)


class HaasOfflineEncoderWrapper(nn.Module):
    """Traceable offline Haas encoder fusing `joint.enc` at tail.

    Inputs: `(mel: [1, 128, T_mel], pos_emb: [1, P, d_model])`
    Output: `enc_proj: [1, T_enc, joint_dim]`
    """

    def __init__(self, model: HaasJaModel) -> None:
        super().__init__()
        self.pre_encode_conv = model.encoder.pre_encode.conv
        self.pre_encode_out = model.encoder.pre_encode.out
        self.xscale = float(model.encoder.pos_enc.xscale)
        layers: List[nn.Module] = []
        self._is_bypass_layer: List[bool] = []
        for layer in model.encoder.layers:
            if is_residual_bypass_block(layer):
                layers.append(TraceableResidualBypass(layer))
                self._is_bypass_layer.append(True)
            else:
                layers.append(_TraceableConformerLayerOffline(layer))
                self._is_bypass_layer.append(False)
        self.layers = nn.ModuleList(layers)
        self.joint_enc = model.joint.enc

    def forward(self, mel: torch.Tensor, pos_emb: torch.Tensor) -> torch.Tensor:
        anchor_1 = extract_anchor_1(mel)
        h = self.pre_encode_conv(mel.transpose(1, 2).unsqueeze(1))
        b, c, t, f = h.shape
        x = self.pre_encode_out(h.transpose(1, 2).reshape(b, t, c * f))
        x = x * self.xscale
        for layer, is_bp in zip(self.layers, self._is_bypass_layer):
            if is_bp:
                x = layer(x, anchor_1)
            else:
                x = layer(x, pos_emb, anchor_1)
        return self.joint_enc(x)


class HaasPreEncodeWrapper(nn.Module):
    """Traceable streaming `pre_encode` front-end (`mel_slice: [1, 128, L_mel] -> x_sub: [1, T_sub, d_model]`)."""

    def __init__(self, model: HaasJaModel) -> None:
        super().__init__()
        self.pre_encode_conv = model.encoder.pre_encode.conv
        self.pre_encode_out = model.encoder.pre_encode.out

    def forward(self, mel_slice: torch.Tensor) -> torch.Tensor:
        h = self.pre_encode_conv(mel_slice.transpose(1, 2).unsqueeze(1))
        b, c, t, f = h.shape
        return self.pre_encode_out(h.transpose(1, 2).reshape(b, t, c * f))


class _TraceableRelPosAttentionChunk(nn.Module):
    """Traceable cache-aware streaming `RelPosSelfAttention` with exact relative shift & empty-slot mask."""

    def __init__(
        self,
        attn: RelPosSelfAttention,
        *,
        chunk_frames: int,
        left_context: int,
        right_context: int,
    ) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.d_model = int(attn.d_model)
        self.h = int(attn.h)
        self.d_k = int(attn.d_k)
        self.inv_sqrt_dk = 1.0 / math.sqrt(float(self.d_k))
        self.chunk_frames = int(chunk_frames)
        self.left_context = int(left_context)
        self.t_cur = int(chunk_frames) + int(right_context)
        self.t_kv = int(left_context) + self.t_cur
        self.linear_q = attn.linear_q
        self.linear_k = attn.linear_k
        self.linear_v = attn.linear_v
        self.linear_out = attn.linear_out
        self.linear_pos = attn.linear_pos
        self.bias_u = ConstTensor(attn.pos_bias_u.detach().float().reshape(1, 1, self.h, self.d_k))
        self.bias_v = ConstTensor(attn.pos_bias_v.detach().float().reshape(1, 1, self.h, self.d_k))
        # Exact equivalence to gather(bd_raw, pos_idx=(T_cur-1)-i+j):
        # slice bd_raw[..., :T_cur + T_kv - 1] then RelShift(out_len=T_kv)!
        self.rel_pos_slice = self.t_cur + self.t_kv - 1
        self.rel_shift = kr.RelShift(out_len=self.t_kv)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_add_mask: torch.Tensor,
        anchor_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = 1
        t_cur = self.t_cur
        q = self.linear_q(x).reshape(b, t_cur, self.h, self.d_k)
        k_new = self.linear_k(x).reshape(b, t_cur, self.h, self.d_k).transpose(1, 2)
        v_new = self.linear_v(x).reshape(b, t_cur, self.h, self.d_k).transpose(1, 2)

        k_full = torch.cat([k_cache, k_new], dim=2)
        v_full = torch.cat([v_cache, v_new], dim=2)

        p = self.linear_pos(pos_emb).reshape(1, 2 * self.t_kv - 1, self.h, self.d_k).transpose(1, 2)
        q_u = (q + self.bias_u(anchor_1)).transpose(1, 2)
        q_v = (q + self.bias_v(anchor_1)).transpose(1, 2)

        ac = torch.matmul(q_u, k_full.transpose(-2, -1))
        bd_raw = torch.matmul(q_v, p.transpose(-2, -1))
        bd = self.rel_shift(bd_raw[:, :, :, : self.rel_pos_slice])

        scores = (ac + bd) * self.inv_sqrt_dk + attn_add_mask
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_full).transpose(1, 2).reshape(b, t_cur, self.d_model)
        out = self.linear_out(out)

        commit = self.chunk_frames
        k_commit = torch.cat([k_cache, k_new[:, :, :commit, :]], dim=2)
        v_commit = torch.cat([v_cache, v_new[:, :, :commit, :]], dim=2)
        new_k = k_commit[:, :, commit : commit + self.left_context, :]
        new_v = v_commit[:, :, commit : commit + self.left_context, :]
        return out, new_k, new_v


class _TraceableConformerConvChunk(nn.Module):
    """Traceable cache-aware streaming `ConformerConvModule` with BN-foldable depthwise Conv1d."""

    def __init__(self, conv: ConformerConvModule, *, chunk_frames: int) -> None:
        super().__init__()
        self.chunk_frames = int(chunk_frames)
        self.pointwise_conv1 = conv.pointwise_conv1
        dw = conv.depthwise_conv
        k = int(dw.kernel_size[0])
        dil = int(dw.dilation[0])
        self.pad = ((k - 1) * dil) // 2
        self.d_model = int(dw.in_channels)
        # Clone depthwise conv with padding=0 so explicit [left_cache, h_glu, right_zeros] matches
        # ConformerConvModule.forward_chunk bit-for-bit AND remains BN-foldable!
        self.depthwise_conv = nn.Conv1d(
            int(dw.in_channels),
            int(dw.out_channels),
            kernel_size=k,
            stride=int(dw.stride[0]),
            padding=0,
            dilation=dil,
            groups=int(dw.groups),
            bias=(dw.bias is not None),
        )
        with torch.no_grad():
            self.depthwise_conv.weight.copy_(dw.weight.detach().float())
            if dw.bias is not None and self.depthwise_conv.bias is not None:
                self.depthwise_conv.bias.copy_(dw.bias.detach().float())
        self.batch_norm = conv.batch_norm
        self.pointwise_conv2 = conv.pointwise_conv2
        self.right_zeros = (
            ConstTensor(torch.zeros(1, self.d_model, self.pad, dtype=torch.float32))
            if self.pad > 0
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: torch.Tensor,
        anchor_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_pw = self.pointwise_conv1(x.transpose(1, 2))
        h_glu = F.glu(h_pw.transpose(1, 2), dim=-1).transpose(1, 2)  # [1, D, T_cur]

        if self.pad > 0 and self.right_zeros is not None:
            h_pad = torch.cat([conv_cache, h_glu, self.right_zeros(anchor_1)], dim=2)
        else:
            h_pad = h_glu

        h = self.depthwise_conv(h_pad)
        h = self.batch_norm(h)
        h = F.silu(h)
        h = self.pointwise_conv2(h)

        commit = self.chunk_frames
        if self.pad > 0:
            prefix = torch.cat([conv_cache, h_glu[:, :, :commit]], dim=2)
            new_cache = prefix[:, :, commit : commit + self.pad]
        else:
            new_cache = conv_cache
        return h.transpose(1, 2), new_cache


class _TraceableConformerLayerChunk(nn.Module):
    """Traceable streaming `ConformerLayer` handling `AffineBypassFFN` & `SubBlockBypass`."""

    def __init__(
        self,
        layer: ConformerLayer,
        *,
        chunk_frames: int,
        left_context: int,
        right_context: int,
    ) -> None:
        super().__init__()
        self.norm_feed_forward1 = layer.norm_feed_forward1
        self.ff1_bypass = is_sub_block_bypass(layer.feed_forward1)
        self.ff1_const = make_sub_block_const(layer.feed_forward1, scale=0.5) if self.ff1_bypass else None
        self.feed_forward1 = None if self.ff1_bypass else layer.feed_forward1

        self.norm_self_att = layer.norm_self_att
        self.attn_bypass = is_sub_block_bypass(layer.self_attn)
        self.attn_const = make_sub_block_const(layer.self_attn, scale=1.0) if self.attn_bypass else None
        self.self_attn = (
            None
            if self.attn_bypass
            else _TraceableRelPosAttentionChunk(
                layer.self_attn,
                chunk_frames=chunk_frames,
                left_context=left_context,
                right_context=right_context,
            )
        )

        self.norm_conv = layer.norm_conv
        self.conv_bypass = is_sub_block_bypass(layer.conv)
        self.conv_const = make_sub_block_const(layer.conv, scale=1.0) if self.conv_bypass else None
        self.conv = (
            None
            if self.conv_bypass
            else _TraceableConformerConvChunk(layer.conv, chunk_frames=chunk_frames)
        )

        self.norm_feed_forward2 = layer.norm_feed_forward2
        self.ff2_bypass = is_sub_block_bypass(layer.feed_forward2)
        self.ff2_const = make_sub_block_const(layer.feed_forward2, scale=0.5) if self.ff2_bypass else None
        self.feed_forward2 = None if self.ff2_bypass else layer.feed_forward2

        self.norm_out = layer.norm_out

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        k_cache: Optional[torch.Tensor],
        v_cache: Optional[torch.Tensor],
        conv_cache: Optional[torch.Tensor],
        attn_add_mask: torch.Tensor,
        anchor_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.ff1_bypass and self.feed_forward1 is not None:
            x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        elif self.ff1_const is not None:
            x = x + self.ff1_const(anchor_1)

        new_k: Optional[torch.Tensor] = None
        new_v: Optional[torch.Tensor] = None
        if not self.attn_bypass and self.self_attn is not None:
            assert k_cache is not None and v_cache is not None
            attn_out, new_k, new_v = self.self_attn(
                self.norm_self_att(x), pos_emb, k_cache, v_cache, attn_add_mask, anchor_1
            )
            x = x + attn_out
        elif self.attn_const is not None:
            x = x + self.attn_const(anchor_1)

        new_conv: Optional[torch.Tensor] = None
        if not self.conv_bypass and self.conv is not None:
            assert conv_cache is not None
            conv_out, new_conv = self.conv(self.norm_conv(x), conv_cache, anchor_1)
            x = x + conv_out
        elif self.conv_const is not None:
            x = x + self.conv_const(anchor_1)

        if not self.ff2_bypass and self.feed_forward2 is not None:
            x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        elif self.ff2_const is not None:
            x = x + self.ff2_const(anchor_1)

        return self.norm_out(x), new_k, new_v, new_conv


class HaasEncoderChunkWrapper(nn.Module):
    """Traceable streaming Haas Conformer chunk encoder fusing `joint.enc` at tail.

    Bakes constant `pos_emb[1, 2*T_kv - 1, d_model]` and uses `cache_valid` mask so
    early chunks before `left_context` fills match PyTorch `forward_subsampled_chunk`
    exact frame-for-frame!
    """

    def __init__(
        self,
        model: HaasJaModel,
        *,
        chunk_frames: int = 16,
        left_context: int = 64,
        right_context: int = 8,
    ) -> None:
        super().__init__()
        self.chunk_frames = int(chunk_frames)
        self.left_context = int(left_context)
        self.right_context = int(right_context)
        self.t_cur = self.chunk_frames + self.right_context
        self.t_kv = self.left_context + self.t_cur
        self.d_model = int(model.encoder.pos_enc.d_model)
        self.xscale = float(model.encoder.pos_enc.xscale)

        pe_np = make_haas_pos_emb(self.t_kv, self.d_model)
        self.pos_emb_const = ConstTensor(torch.from_numpy(pe_np))
        self.ones_t_cur = ConstTensor(torch.ones(1, 1, 1, self.t_cur, dtype=torch.float32))
        self.ones_commit = ConstTensor(torch.ones(1, 1, 1, self.chunk_frames, dtype=torch.float32))
        self.const_one = ConstTensor(torch.ones(1, dtype=torch.float32))

        layers: List[nn.Module] = []
        self._is_bypass_layer: List[bool] = []
        self.attn_layer_ids: List[int] = []
        self.attn_layer_shapes: List[Tuple[int, int]] = []  # (n_heads, head_dim)
        self.conv_layer_ids: List[int] = []
        self.conv_layer_pads: List[int] = []

        for idx, layer in enumerate(model.encoder.layers):
            if is_residual_bypass_block(layer):
                layers.append(TraceableResidualBypass(layer))
                self._is_bypass_layer.append(True)
            else:
                wrapped = _TraceableConformerLayerChunk(
                    layer,
                    chunk_frames=self.chunk_frames,
                    left_context=self.left_context,
                    right_context=self.right_context,
                )
                layers.append(wrapped)
                self._is_bypass_layer.append(False)
                if not wrapped.attn_bypass and wrapped.self_attn is not None:
                    self.attn_layer_ids.append(idx)
                    self.attn_layer_shapes.append((wrapped.self_attn.h, wrapped.self_attn.d_k))
                if not wrapped.conv_bypass and wrapped.conv is not None and wrapped.conv.pad > 0:
                    self.conv_layer_ids.append(idx)
                    self.conv_layer_pads.append(wrapped.conv.pad)

        self.layers = nn.ModuleList(layers)
        self.joint_enc = model.joint.enc

    def build_io_spec(self) -> Tuple[List[str], List[str], List[torch.Tensor], List[List[str]]]:
        """Return `(input_names, output_names, example_inputs, state_pairs)`."""
        in_names: List[str] = ["x_win"]
        out_names: List[str] = ["enc_proj"]
        ex_inputs: List[torch.Tensor] = [torch.randn(1, self.t_cur, self.d_model, dtype=torch.float32)]
        state_pairs: List[List[str]] = []

        if self.left_context > 0:
            in_names.append("cache_valid")
            out_names.append("new_cache_valid")
            ex_inputs.append(torch.zeros(1, 1, 1, self.left_context, dtype=torch.float32))
            state_pairs.append(["cache_valid", "new_cache_valid"])

            for idx, (h, dk) in zip(self.attn_layer_ids, self.attn_layer_shapes):
                in_names.append(f"k_cache_{idx}")
                out_names.append(f"new_k_{idx}")
                ex_inputs.append(torch.zeros(1, h, self.left_context, dk, dtype=torch.float32))
                state_pairs.append([f"k_cache_{idx}", f"new_k_{idx}"])
            for idx, (h, dk) in zip(self.attn_layer_ids, self.attn_layer_shapes):
                in_names.append(f"v_cache_{idx}")
                out_names.append(f"new_v_{idx}")
                ex_inputs.append(torch.zeros(1, h, self.left_context, dk, dtype=torch.float32))
                state_pairs.append([f"v_cache_{idx}", f"new_v_{idx}"])

        for idx, pad in zip(self.conv_layer_ids, self.conv_layer_pads):
            in_names.append(f"conv_cache_{idx}")
            out_names.append(f"new_conv_{idx}")
            ex_inputs.append(torch.zeros(1, self.d_model, pad, dtype=torch.float32))
            state_pairs.append([f"conv_cache_{idx}", f"new_conv_{idx}"])

        return in_names, out_names, ex_inputs, state_pairs

    def forward(self, x_win: torch.Tensor, *cache_args: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        anchor_1 = extract_anchor_1(x_win)
        cursor = 0
        n_attn = len(self.attn_layer_ids)
        n_conv = len(self.conv_layer_ids)

        if self.left_context > 0:
            cache_valid = cache_args[cursor]
            cursor += 1
            k_caches_list = list(cache_args[cursor : cursor + n_attn])
            cursor += n_attn
            v_caches_list = list(cache_args[cursor : cursor + n_attn])
            cursor += n_attn
            valid_kv = torch.cat([cache_valid, self.ones_t_cur(anchor_1)], dim=-1)
            attn_add_mask = (valid_kv - self.const_one(anchor_1)) * 1e4
            next_valid_cat = torch.cat([cache_valid, self.ones_commit(anchor_1)], dim=-1)
            new_cache_valid = next_valid_cat[:, :, :, self.chunk_frames : self.chunk_frames + self.left_context]
        else:
            cache_valid = None
            new_cache_valid = None
            k_caches_list = []
            v_caches_list = []
            attn_add_mask = self.ones_t_cur(anchor_1) * 0.0

        conv_caches_list = list(cache_args[cursor : cursor + n_conv])
        k_by_idx = dict(zip(self.attn_layer_ids, k_caches_list))
        v_by_idx = dict(zip(self.attn_layer_ids, v_caches_list))
        conv_by_idx = dict(zip(self.conv_layer_ids, conv_caches_list))

        pos_emb = self.pos_emb_const(anchor_1)
        x = x_win * self.xscale

        new_k_by_idx: Dict[int, torch.Tensor] = {}
        new_v_by_idx: Dict[int, torch.Tensor] = {}
        new_conv_by_idx: Dict[int, torch.Tensor] = {}

        for idx, (layer, is_bp) in enumerate(zip(self.layers, self._is_bypass_layer)):
            if is_bp:
                x = layer(x, anchor_1)
            else:
                x, nk, nv, nc = layer(
                    x,
                    pos_emb,
                    k_by_idx.get(idx),
                    v_by_idx.get(idx),
                    conv_by_idx.get(idx),
                    attn_add_mask,
                    anchor_1,
                )
                if nk is not None and idx in k_by_idx:
                    new_k_by_idx[idx] = nk
                if nv is not None and idx in v_by_idx:
                    new_v_by_idx[idx] = nv
                if nc is not None and idx in conv_by_idx:
                    new_conv_by_idx[idx] = nc

        enc_committed = self.joint_enc(x[:, : self.chunk_frames, :])

        outputs: List[torch.Tensor] = [enc_committed]
        if self.left_context > 0 and new_cache_valid is not None:
            outputs.append(new_cache_valid)
            outputs.extend(new_k_by_idx[i] for i in self.attn_layer_ids)
            outputs.extend(new_v_by_idx[i] for i in self.attn_layer_ids)
        outputs.extend(new_conv_by_idx[i] for i in self.conv_layer_ids)
        return tuple(outputs)


# ---------------------------------------------------------------------------
# Traceable KDA PredNet & Joint Wrappers
# ---------------------------------------------------------------------------


class _TraceableKDALayer(nn.Module):
    """Traceable KDA recurrence using stable softplus, batched matmul, and `1 / sqrt(...)`."""

    def __init__(self, layer: KDALayer) -> None:
        super().__init__()
        self.num_heads = int(layer.num_heads)
        self.head_dim = int(layer.head_dim)
        self.key_dim = int(layer.key_dim)
        self.value_dim = int(layer.value_dim)
        self.conv_size = int(layer.conv_size)
        self.q_scale = float(self.head_dim ** -0.5)

        self.q_proj = layer.q_proj
        self.k_proj = layer.k_proj
        self.v_proj = layer.v_proj
        self.q_conv_w = ConstTensor(layer.q_conv1d.weight.detach().float()[:, 0, :])
        self.k_conv_w = ConstTensor(layer.k_conv1d.weight.detach().float()[:, 0, :])
        self.v_conv_w = ConstTensor(layer.v_conv1d.weight.detach().float()[:, 0, :])

        self.f_proj = layer.f_proj
        self.b_proj = layer.b_proj
        self.g_proj = layer.g_proj
        self.o_proj = layer.o_proj

        self.dt_bias = ConstTensor(layer.dt_bias.detach().float().reshape(self.num_heads, self.head_dim))
        self.neg_exp_a = ConstTensor((-layer.A_log.detach().float().exp()).unsqueeze(1))
        self.o_norm_w = ConstTensor(layer.o_norm.weight.detach().float().reshape(1, self.head_dim))

        self.const_one = ConstTensor(torch.tensor([1.0], dtype=torch.float32))
        self.eps_1e12 = ConstTensor(torch.tensor([1e-12], dtype=torch.float32))
        self.eps_1e6 = ConstTensor(torch.tensor([1e-6], dtype=torch.float32))
        self.eps_1e5 = ConstTensor(torch.tensor([1e-5], dtype=torch.float32))

    def _short_conv(
        self,
        x_proj: torch.Tensor,
        cache: torch.Tensor,
        w_const: ConstTensor,
        anchor_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        new_cache = torch.cat([cache[:, 1:], x_proj.unsqueeze(1)], dim=1)
        y = F.silu((new_cache * w_const(anchor_1)).sum(dim=-1))
        return y, new_cache

    def forward(
        self,
        x: torch.Tensor,
        cq: torch.Tensor,
        ck: torch.Tensor,
        cv: torch.Tensor,
        mem: torch.Tensor,
        anchor_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.num_heads
        d = self.head_dim

        q, new_cq = self._short_conv(self.q_proj(x), cq, self.q_conv_w, anchor_1)
        k, new_ck = self._short_conv(self.k_proj(x), ck, self.k_conv_w, anchor_1)
        v, new_cv = self._short_conv(self.v_proj(x), cv, self.v_conv_w, anchor_1)

        q = q.reshape(h, d)
        k = k.reshape(h, d)
        v = v.reshape(h, d)

        one = self.const_one(anchor_1)
        g_raw = self.f_proj(x).reshape(h, d) + self.dt_bias(anchor_1)
        softplus_g = F.relu(g_raw) + torch.log(
            one + torch.exp(-torch.sqrt(g_raw * g_raw + self.eps_1e12(anchor_1)))
        )
        g = self.neg_exp_a(anchor_1) * softplus_g
        beta = torch.sigmoid(self.b_proj(x))

        eps6 = self.eps_1e6(anchor_1)
        q = (q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + eps6)) * self.q_scale
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + eps6)

        mem = mem * torch.exp(g).unsqueeze(-1)
        k_mem = torch.matmul(k.unsqueeze(1), mem).squeeze(1)
        delta = (v - k_mem) * beta.unsqueeze(-1)
        new_mem = mem + k.unsqueeze(-1) * delta.unsqueeze(1)

        o = torch.matmul(q.unsqueeze(1), new_mem).squeeze(1)
        gate = self.g_proj(x).reshape(h, d)
        inv_rms = one / torch.sqrt((o * o).mean(dim=-1, keepdim=True) + self.eps_1e5(anchor_1))
        o = o * inv_rms * self.o_norm_w(anchor_1) * torch.sigmoid(gate)
        out = self.o_proj(o.reshape(self.value_dim))
        return out, new_cq, new_ck, new_cv, new_mem


class HaasPredNetStepWrapper(nn.Module):
    """Traceable single-step Haas KDA PredNet fusing `embed + mode_term[0]` and `joint.pred`."""

    def __init__(self, model: HaasJaModel, *, mode: str = "intended") -> None:
        super().__init__()
        self.embed = model.prednet.embed
        self.pred_hidden = int(model.mode_term.shape[-1])
        self.num_layers = len(model.prednet.layers)
        self.use_mode_term = (mode == "intended") and (int(model.mode_term.shape[0]) > 0)
        self.mode_term_const = (
            ConstTensor(model.mode_term[0].detach().float().reshape(self.pred_hidden))
            if self.use_mode_term
            else None
        )
        self.layers = nn.ModuleList([_TraceableKDALayer(l) for l in model.prednet.layers])
        self.norms = nn.ModuleList(list(model.prednet.norms))
        self.final_norm = model.prednet.final_norm
        self.joint_pred = model.joint.pred

    def build_io_spec(self, blank_id: int) -> Tuple[List[str], List[str], List[torch.Tensor], List[List[str]]]:
        in_names: List[str] = ["token"]
        out_names: List[str] = ["pred_proj"]
        ex_inputs: List[torch.Tensor] = [torch.tensor([int(blank_id)], dtype=torch.int64)]
        state_pairs: List[List[str]] = []

        for idx, layer in enumerate(self.layers):
            in_names.extend([f"cq{idx}", f"ck{idx}", f"cv{idx}", f"mem{idx}"])
            out_names.extend([f"new_cq{idx}", f"new_ck{idx}", f"new_cv{idx}", f"new_mem{idx}"])
            ex_inputs.extend(
                [
                    torch.zeros(layer.key_dim, layer.conv_size, dtype=torch.float32),
                    torch.zeros(layer.key_dim, layer.conv_size, dtype=torch.float32),
                    torch.zeros(layer.value_dim, layer.conv_size, dtype=torch.float32),
                    torch.zeros(layer.num_heads, layer.head_dim, layer.head_dim, dtype=torch.float32),
                ]
            )
            state_pairs.extend(
                [
                    [f"cq{idx}", f"new_cq{idx}"],
                    [f"ck{idx}", f"new_ck{idx}"],
                    [f"cv{idx}", f"new_cv{idx}"],
                    [f"mem{idx}", f"new_mem{idx}"],
                ]
            )
        return in_names, out_names, ex_inputs, state_pairs

    def forward(self, token: torch.Tensor, *state_args: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = self.embed(token).reshape(self.pred_hidden)
        anchor_1 = extract_anchor_1(state_args[0] if state_args else x)
        if self.mode_term_const is not None:
            x = x + self.mode_term_const(anchor_1)

        new_states: List[torch.Tensor] = []
        for idx, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            cq, ck, cv, mem = state_args[4 * idx : 4 * idx + 4]
            out, new_cq, new_ck, new_cv, new_mem = layer(norm(x), cq, ck, cv, mem, anchor_1)
            x = x + out
            new_states.extend([new_cq, new_ck, new_cv, new_mem])

        g = self.final_norm(x)
        pred_proj = self.joint_pred(g)
        return (pred_proj, *new_states)


class HaasJointStepWrapper(nn.Module):
    """Traceable single-frame TDT Joint head (`(enc_proj, pred_proj) -> logits`)."""

    def __init__(self, model: HaasJaModel) -> None:
        super().__init__()
        self.joint_net = model.joint.joint_net

    def forward(self, enc_proj: torch.Tensor, pred_proj: torch.Tensor) -> torch.Tensor:
        return self.joint_net(enc_proj + pred_proj)


# ---------------------------------------------------------------------------
# Public Export & Verification API
# ---------------------------------------------------------------------------


def _extract_haas_tokenizer_extra_files(model: HaasJaModel) -> Dict[str, str]:
    tok = getattr(model, "tokenizer", None)
    if tok is None or not hasattr(tok, "get_piece_size"):
        return {}
    pieces = [str(tok.id_to_piece(i)) for i in range(int(tok.get_piece_size()))]
    payload = {
        "vocab_size": int(model.vocab_size),
        "blank_id": int(model.blank_id),
        "piece_size": len(pieces),
        "pieces": pieces,
    }
    return {"tokenizer_vocab.json": json.dumps(payload, ensure_ascii=False, indent=2) + "\n"}


def _extract_haas_mel_preprocessor_json(model: HaasJaModel) -> str:
    pp = model.preprocessor
    window = pp.window.detach().cpu().float().tolist()
    fb = pp.fb.detach().cpu().float()
    if fb.ndim == 3:
        fb = fb.squeeze(0)
    payload = {
        "sample_rate": 16000,
        "n_fft": int(pp.n_fft),
        "win_length": int(pp.win_length),
        "hop_length": int(pp.hop_length),
        "n_mels": int(pp.n_mels),
        "preemph": float(pp.preemph),
        "window": [round(float(x), 8) for x in window],
        "fb": [[round(float(x), 8) for x in row] for row in fb.tolist()],
    }
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _extract_haas_extra_files(model: HaasJaModel) -> Dict[str, str]:
    files = _extract_haas_tokenizer_extra_files(model)
    files["mel_preprocessor.json"] = _extract_haas_mel_preprocessor_json(model)
    return files


def build_haas_c_opt_pipeline(
    profile: str = "balanced_v2",
    *,
    target: str = "webgpu_m4",
    opt_level: str = "O3",
    goal: str = "balanced",
    fp16: bool = False,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Return clean C++23 `kiri opt` kwargs for an already-quantized Haas streaming bundle."""
    _ = profile  # Reserved for profile-specific C++23 tuning
    kw: Dict[str, Any] = {
        "opt_level": str(opt_level),
        "target": str(target),
        "goal": str(goal),
        "fp16": bool(fp16),
    }
    if threads is not None:
        kw["threads"] = int(threads)
    return kw


def export_haas_bundle(
    model: HaasJaModel,
    out_dir: Union[str, Path],
    *,
    mode: str = "streaming",
    activation_dtype: str = "f32",
    decode_mode: str = "intended",
    # Offline parameters
    max_mel_frames: int = 3000,
    # Streaming parameters
    chunk_frames: int = 16,
    left_context: int = 64,
    right_context: int = 8,
    max_mel_slice: Optional[int] = None,
    fold_bn: bool = True,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Export `HaasJaModel` to a Multi-Function Graph IR v2 bundle (`kiri_graph.json` + `model.safetensors`)."""
    kr = import_kiri_runtime()
    mode_norm = str(mode).lower().strip()
    if mode_norm not in ("offline", "streaming"):
        raise ValueError(f"Unsupported Haas export mode {mode!r}; expected 'offline' or 'streaming'")
    act_dt = normalize_activation_dtype(activation_dtype)

    cpu_model = _prepare_cpu_f32_module(model)
    d_model = int(cpu_model.encoder.pos_enc.d_model)
    n_mels = int(cpu_model.preprocessor.n_mels)
    joint_dim = int(cpu_model.joint.enc.out_features)
    n_layers = len(cpu_model.encoder.layers)
    n_heads = 0
    for lyr in cpu_model.encoder.layers:
        sa = getattr(lyr, "self_attn", None)
        if sa is not None and hasattr(sa, "h"):
            n_heads = int(sa.h)
            break

    pred_wrap = HaasPredNetStepWrapper(cpu_model, mode=decode_mode).eval()
    pred_in_names, pred_out_names, pred_ex_inputs, pred_state_pairs = pred_wrap.build_io_spec(
        cpu_model.blank_id
    )
    joint_wrap = HaasJointStepWrapper(cpu_model).eval()

    common_meta: Dict[str, Any] = {
        "arch": "haas",
        "mode": mode_norm,
        "decode_mode": str(decode_mode),
        "vocab_size": int(cpu_model.vocab_size),
        "blank_id": int(cpu_model.blank_id),
        "durations": [int(d) for d in cpu_model.durations],
        "max_symbols": int(cpu_model.max_symbols),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_heads": n_heads,
        "joint_dim": joint_dim,
        "pred_hidden": int(pred_wrap.pred_hidden),
        "pred_layers": int(pred_wrap.num_layers),
        "subsampling_factor": 8,
        "audio": {
            "sample_rate": 16000,
            "n_fft": int(cpu_model.preprocessor.n_fft),
            "win_length": int(cpu_model.preprocessor.win_length),
            "hop_length": int(cpu_model.preprocessor.hop_length),
            "n_mels": n_mels,
            "preemph": float(cpu_model.preprocessor.preemph),
        },
    }
    extra_files = _extract_haas_extra_files(model)

    pred_fn_spec: Dict[str, Any] = {
        "model": pred_wrap,
        "example_inputs": tuple(pred_ex_inputs),
        "input_names": pred_in_names,
        "output_names": pred_out_names,
        "activation_dtype": "f32",
        "fold_bn": False,
        "preferred_backend": "cpu",
    }
    joint_fn_spec: Dict[str, Any] = {
        "model": joint_wrap,
        "example_inputs": (
            torch.zeros(joint_dim, dtype=torch.float32),
            torch.zeros(joint_dim, dtype=torch.float32),
        ),
        "input_names": ["enc_proj", "pred_proj"],
        "output_names": ["logits"],
        "activation_dtype": "f32",
        "fold_bn": False,
        "preferred_backend": "cpu",
    }

    tdt_decoder_cfg: Dict[str, Any] = {
        "type": "tdt_greedy",
        "prednet_function": "prednet_step",
        "joint_function": "joint_step",
        "blank_id": int(cpu_model.blank_id),
        "durations": [int(d) for d in cpu_model.durations],
        "max_symbols": int(cpu_model.max_symbols),
        "encoder_output": "enc_proj",
        "pred_token_input": "token",
        "pred_output": "pred_proj",
        "joint_enc_input": "enc_proj",
        "joint_pred_input": "pred_proj",
        "joint_output": "logits",
        "pred_state_pairs": pred_state_pairs,
    }

    if mode_norm == "offline":
        enc_wrap = HaasOfflineEncoderWrapper(cpu_model).eval()
        d_k = (d_model // n_heads) if n_heads > 0 else d_model
        max_enc = compute_haas_enc_len(max_mel_frames)
        safe_t_enc = choose_safe_trace_len(
            11,
            avoid=(n_heads, d_k, d_model, n_mels, joint_dim),
            min_len=5,
            max_len=max_enc,
        )
        trace_mel = safe_t_enc * 8
        if trace_mel > max_mel_frames:
            trace_mel = max(16, int(max_mel_frames))
            safe_t_enc = compute_haas_enc_len(trace_mel)
        trace_p = 2 * safe_t_enc - 1
        max_p = 2 * max_enc - 1

        functions = {
            "encoder": {
                "model": enc_wrap,
                "example_inputs": (
                    torch.randn(1, n_mels, trace_mel, dtype=torch.float32),
                    torch.from_numpy(make_haas_pos_emb(safe_t_enc, d_model)),
                ),
                "input_names": ["mel", "pos_emb"],
                "output_names": ["enc_proj"],
                "dynamic_axes": {"mel": {2: "T_mel"}, "pos_emb": {1: "P"}},
                "max_dims": {"T_mel": int(max_mel_frames), "P": int(max_p)},
                "activation_dtype": act_dt,
                "fold_bn": bool(fold_bn),
                "preferred_backend": "webgpu",
            },
            "prednet_step": pred_fn_spec,
            "joint_step": joint_fn_spec,
        }
        pipeline = {
            **tdt_decoder_cfg,
            "encoder_function": "encoder",
        }
        common_meta["max_mel_frames"] = int(max_mel_frames)
        common_meta["max_enc_frames"] = int(max_enc)
        return kr.export_kiri_bundle(
            functions,
            out_dir,
            name=name or "haas_offline",
            default_function="encoder",
            pipeline=pipeline,
            metadata=common_meta,
            extra_files=extra_files or None,
        )

    # Streaming mode
    t_cur = int(chunk_frames) + int(right_context)
    t_kv = int(left_context) + t_cur
    halo_enc = 2
    eff_max_mel_slice = (
        int(max_mel_slice) if max_mel_slice is not None else max(64, 8 * (t_cur + 2 * halo_enc + 2))
    )
    safe_t_sub = choose_safe_trace_len(
        t_cur + 2 * halo_enc,
        avoid=(n_heads, (d_model // max(1, n_heads)), d_model, n_mels),
        min_len=5,
        max_len=compute_haas_enc_len(eff_max_mel_slice),
    )
    trace_mel_slice = min(eff_max_mel_slice, max(16, safe_t_sub * 8))

    pre_wrap = HaasPreEncodeWrapper(cpu_model).eval()
    chunk_wrap = HaasEncoderChunkWrapper(
        cpu_model,
        chunk_frames=int(chunk_frames),
        left_context=int(left_context),
        right_context=int(right_context),
    ).eval()
    ch_in_names, ch_out_names, ch_ex_inputs, ch_state_pairs = chunk_wrap.build_io_spec()

    functions = {
        "pre_encode": {
            "model": pre_wrap,
            "example_inputs": torch.randn(1, n_mels, trace_mel_slice, dtype=torch.float32),
            "input_names": ["mel_slice"],
            "output_names": ["x_sub"],
            "dynamic_axes": {"mel_slice": {2: "L_mel"}},
            "max_dims": {"L_mel": int(eff_max_mel_slice)},
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": "webgpu",
        },
        "encoder_chunk": {
            "model": chunk_wrap,
            "example_inputs": tuple(ch_ex_inputs),
            "input_names": ch_in_names,
            "output_names": ch_out_names,
            "activation_dtype": act_dt,
            "fold_bn": bool(fold_bn),
            "preferred_backend": "webgpu",
        },
        "prednet_step": pred_fn_spec,
        "joint_step": joint_fn_spec,
    }
    pipeline = {
        "type": "streaming_cached",
        "chunk_function": "encoder_chunk",
        "chunk_output": "enc_proj",
        "state_pairs": ch_state_pairs,
        "decoder": tdt_decoder_cfg,
    }
    common_meta["streaming"] = {
        "chunk_frames": int(chunk_frames),
        "left_context": int(left_context),
        "right_context": int(right_context),
        "t_cur": int(t_cur),
        "t_kv": int(t_kv),
        "halo_enc": int(halo_enc),
        "max_mel_slice": int(eff_max_mel_slice),
    }
    return kr.export_kiri_bundle(
        functions,
        out_dir,
        name=name or "haas_streaming",
        default_function="encoder_chunk",
        pipeline=pipeline,
        metadata=common_meta,
        extra_files=extra_files or None,
    )


@torch.no_grad()
def verify_haas_bundle(
    model: HaasJaModel,
    bundle_dir: Union[str, Path],
    *,
    mel_frames: int = 80,
    num_chunks: int = 3,
    seed: int = 1234,
    atol: float = 1e-3,
    device: str = "auto",
) -> Dict[str, Any]:
    """Verify an exported Haas v2 bundle against PyTorch `HaasJaModel` via `BundleSession`."""
    kr = import_kiri_runtime()
    cpu_model = _prepare_cpu_f32_module(model)
    d_model = int(cpu_model.encoder.pos_enc.d_model)
    n_mels = int(cpu_model.preprocessor.n_mels)

    gen = torch.Generator().manual_seed(int(seed))

    with kr.BundleSession.load(bundle_dir, device=device) as bs:
        meta = bs.metadata
        mode = str(meta.get("mode", "offline"))
        decode_mode = str(meta.get("decode_mode", "intended"))

        if mode == "offline":
            t_mel = min(int(mel_frames), int(meta.get("max_mel_frames", mel_frames)))
            mel = torch.randn(1, n_mels, t_mel, generator=gen, dtype=torch.float32)
            lengths = torch.tensor([t_mel], dtype=torch.long)

            enc_out, enc_len = cpu_model.encoder(mel, lengths)
            t_enc = int(enc_len[0].item())
            ref_enc_proj = cpu_model.joint.enc(enc_out[:, :t_enc, :]).numpy()
            ref_text = cpu_model.greedy_decode_one(enc_out[0], t_enc, mode=decode_mode)
            ref_tokens = (
                [int(x) for x in ref_text.split()]
                if cpu_model.tokenizer is None and ref_text
                else ([] if not ref_text else None)
            )

            pos_emb = make_haas_pos_emb(t_enc, d_model)
            res = bs.run_pipeline({"mel": mel.numpy(), "pos_emb": pos_emb})
            got_enc_proj = res["encoder_outputs"]["enc_proj"]
            max_diff = float(np.max(np.abs(got_enc_proj - ref_enc_proj)))
            got_tokens = list(res["tokens"])
            got_text = (
                cpu_model.tokenizer.decode(got_tokens)
                if cpu_model.tokenizer is not None
                else " ".join(str(t) for t in got_tokens)
            )
            exact_tokens = (got_text == ref_text) if ref_tokens is None else (got_tokens == ref_tokens)
            return {
                "mode": "offline",
                "enc_proj_max_diff": max_diff,
                "exact_tokens": bool(exact_tokens),
                "ref_tokens": ref_tokens if ref_tokens is not None else ref_text,
                "got_tokens": got_tokens,
                "within_atol": bool(max_diff < atol),
                **bundle_runtime_summary(bs),
            }

        # Streaming verification
        st_cfg = meta["streaming"]
        chunk_frames = int(st_cfg["chunk_frames"])
        left_context = int(st_cfg["left_context"])
        right_context = int(st_cfg["right_context"])
        t_cur = int(st_cfg["t_cur"])

        chunks_pt = [
            torch.randn(1, t_cur, d_model, generator=gen, dtype=torch.float32)
            for _ in range(int(num_chunks))
        ]
        pt_state = cpu_model.init_stream_state(
            device="cpu",
            dtype=torch.float32,
            chunk_frames=chunk_frames,
            left_context=left_context,
            right_context=right_context,
            mode=decode_mode,
        )
        ref_projs: List[np.ndarray] = []
        for idx, x_win in enumerate(chunks_pt):
            enc_c = cpu_model.encoder.forward_subsampled_chunk(
                x_win,
                pt_state,
                commit_frames=chunk_frames,
                is_final=(idx == len(chunks_pt) - 1),
            )
            ref_projs.append(cpu_model.joint.enc(enc_c).numpy())
            cpu_model.decode_frames_incremental(enc_c[0], pt_state)
        ref_tokens = list(pt_state.emitted_labels)

        bs.reset_state()
        got_projs: List[np.ndarray] = []
        got_tokens: List[int] = []
        for x_win in chunks_pt:
            step = bs.step_chunk({"x_win": x_win.numpy()})
            got_projs.append(step["outputs"]["enc_proj"])
            got_tokens.extend(step["tokens"])

        max_diff = max(
            float(np.max(np.abs(g - r))) for g, r in zip(got_projs, ref_projs)
        )

        # Verify bit-exact replay after reset_state()
        bs.reset_state()
        replay_projs: List[np.ndarray] = []
        replay_tokens: List[int] = []
        for x_win in chunks_pt:
            step = bs.step_chunk({"x_win": x_win.numpy()})
            replay_projs.append(step["outputs"]["enc_proj"])
            replay_tokens.extend(step["tokens"])
        bit_exact_replay = (replay_tokens == got_tokens) and all(
            np.array_equal(a, b) for a, b in zip(got_projs, replay_projs)
        )

        return {
            "mode": "streaming",
            "enc_proj_max_diff": max_diff,
            "exact_tokens": bool(got_tokens == ref_tokens),
            "bit_exact_replay": bool(bit_exact_replay),
            "ref_tokens": ref_tokens,
            "got_tokens": got_tokens,
            "within_atol": bool(max_diff < atol),
            **bundle_runtime_summary(bs),
        }


def _compute_mel_from_json(wav_1d: np.ndarray, mel_cfg: Dict[str, Any]) -> Tuple[np.ndarray, int]:
    """Compute exact NeMo AudioToMelSpectrogramPreprocessor features from `mel_preprocessor.json`."""
    n_fft = int(mel_cfg["n_fft"])
    win_length = int(mel_cfg["win_length"])
    hop_length = int(mel_cfg["hop_length"])
    preemph = float(mel_cfg["preemph"])
    win = torch.tensor(mel_cfg["window"], dtype=torch.float32)
    fb = torch.tensor(mel_cfg["fb"], dtype=torch.float32)

    x = torch.from_numpy(np.asarray(wav_1d, dtype=np.float32)).unsqueeze(0)
    if preemph > 0.0 and x.shape[1] > 0:
        x = torch.cat([x[:, :1], x[:, 1:] - preemph * x[:, :-1]], dim=1)
    stft = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=win,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    mag2 = stft.real.pow(2) + stft.imag.pow(2)
    mel = torch.matmul(fb, mag2)
    mel = torch.log(mel + (2.0 ** -24))
    out_len = max(1, min(int(mel.shape[2]), int(wav_1d.shape[0]) // hop_length))
    mel_v = mel[:, :, :out_len]
    mean = mel_v.mean(dim=2, keepdim=True)
    var = ((mel_v - mean).pow(2).sum(dim=2, keepdim=True)) / max(1.0, float(out_len - 1))
    std = var.sqrt() + 1e-5
    norm_mel = (mel_v - mean) / std
    return norm_mel.contiguous().numpy().astype(np.float32), out_len


def _decode_pieces_sp(token_ids: Sequence[int], tok_json: Dict[str, Any]) -> str:
    pieces = tok_json.get("pieces") or []
    out: List[str] = []
    for tid in token_ids:
        i = int(tid)
        if 0 <= i < len(pieces):
            out.append(pieces[i])
    return "".join(out).replace("\u2581", " ").strip()


@torch.no_grad()
def eval_haas_bundle_streaming(
    bundle_dir: Union[str, Path],
    rows: Sequence[Dict[str, Any]],
    *,
    model_for_mel: Optional[HaasJaModel] = None,
    device: str = "auto",
    decode_mode: str = "intended",
) -> Tuple[List[str], List[str], float, float, float]:
    """Run end-to-end streaming ASR evaluation on an exported Haas v2 bundle via `BundleSession`.

    Returns `(hyps, refs, audio_sec, wall_sec, mean_chunk_ms)`.
    """
    import time

    kr = import_kiri_runtime()
    bp = Path(bundle_dir)
    mel_cfg_path = bp / "mel_preprocessor.json"
    tok_path = bp / "tokenizer_vocab.json"
    mel_cfg = json.loads(mel_cfg_path.read_text(encoding="utf-8")) if mel_cfg_path.is_file() else None
    tok_json = json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.is_file() else None
    sp_tok = getattr(model_for_mel, "tokenizer", None) if model_for_mel is not None else None
    _ = decode_mode

    hyps: List[str] = []
    refs: List[str] = []
    chunk_ms: List[float] = []
    audio_sec = 0.0
    t_wall0 = time.perf_counter()

    with kr.BundleSession.load(bp, device=device) as bs:
        st_cfg = bs.metadata["streaming"]
        chunk_frames = int(st_cfg["chunk_frames"])
        right_context = int(st_cfg["right_context"])
        t_cur = int(st_cfg["t_cur"])
        halo_enc = int(st_cfg.get("halo_enc", 2))
        d_model = int(bs.metadata["d_model"])

        for row in rows:
            wav_np = np.asarray(row["wav"], dtype=np.float32).reshape(-1)
            audio_sec += len(wav_np) / 16000.0
            if model_for_mel is not None:
                pp_dev = next(model_for_mel.preprocessor.buffers()).device
                w_t = torch.from_numpy(wav_np).unsqueeze(0).to(pp_dev)
                l_t = torch.tensor([len(wav_np)], dtype=torch.long, device=pp_dev)
                mel_t, mel_len_t = model_for_mel.preprocessor(w_t, l_t)
                t_mel = int(mel_len_t[0].item())
                mel_valid = mel_t[:, :, :t_mel].detach().cpu().numpy().astype(np.float32)
            elif mel_cfg is not None:
                mel_valid, t_mel = _compute_mel_from_json(wav_np, mel_cfg)
            else:
                raise FileNotFoundError(f"Missing {mel_cfg_path} and no model_for_mel provided")

            total_enc_len = compute_haas_enc_len(t_mel)
            bs.reset_state()
            emitted: List[int] = []
            start_enc = 0
            while start_enc < total_enc_len:
                tc0 = time.perf_counter()
                commit = min(chunk_frames, total_enc_len - start_enc)
                end_enc = min(total_enc_len, start_enc + chunk_frames + right_context)
                pad_enc_left = min(start_enc, halo_enc)
                mel_start = 8 * (start_enc - pad_enc_left)
                mel_end = t_mel if end_enc >= total_enc_len else min(t_mel, 8 * (end_enc + halo_enc))
                mel_slice = np.ascontiguousarray(mel_valid[:, :, mel_start:mel_end], dtype=np.float32)

                x_sub = bs.call("pre_encode", {"mel_slice": mel_slice})["x_sub"]
                win_len = end_enc - start_enc
                x_slice = x_sub[:, pad_enc_left : pad_enc_left + win_len, :]
                if x_slice.shape[1] < t_cur:
                    x_win = np.zeros((1, t_cur, d_model), dtype=np.float32)
                    x_win[:, : x_slice.shape[1], :] = x_slice
                else:
                    x_win = np.ascontiguousarray(x_slice[:, :t_cur, :], dtype=np.float32)

                # Pass exact commit_frames so tail chunks never decode zero-padded frames
                pipe_cfg = dict(bs._doc["pipeline"])
                pipe_cfg["commit_frames"] = int(commit)
                step = bs.step_chunk({"x_win": x_win}, config=pipe_cfg)
                emitted.extend(int(t) for t in step["tokens"])
                chunk_ms.append((time.perf_counter() - tc0) * 1000.0)
                start_enc += commit

            if sp_tok is not None:
                hyp = sp_tok.decode(emitted)
            elif tok_json is not None:
                hyp = _decode_pieces_sp(emitted, tok_json)
            else:
                hyp = " ".join(str(t) for t in emitted)
            hyps.append(hyp)
            refs.append(str(row["text"]))

    wall_sec = time.perf_counter() - t_wall0
    mean_c_ms = float(np.mean(chunk_ms)) if chunk_ms else 0.0
    return hyps, refs, audio_sec, wall_sec, mean_c_ms


__all__ = [
    "HaasOfflineEncoderWrapper",
    "HaasPreEncodeWrapper",
    "HaasEncoderChunkWrapper",
    "HaasPredNetStepWrapper",
    "HaasJointStepWrapper",
    "compute_haas_enc_len",
    "make_haas_pos_emb",
    "build_haas_c_opt_pipeline",
    "export_haas_bundle",
    "verify_haas_bundle",
    "eval_haas_bundle_streaming",
]
