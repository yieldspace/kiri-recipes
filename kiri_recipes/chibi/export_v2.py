"""Multi-Function Graph IR v2 Exporter & Runtime Verifier for `ChibiASRv2`.

Exports `simulacra-inc/chibi-asr-v2` (Zipformer2 + Stateless Predictor + Joiner) to a
single Multi-Function Graph IR v2 bundle (`kiri_graph.json` + `model.safetensors`) with:
  - `encoder_chunk`: 320 ms streaming chunk Zipformer2 encoder (+ `joiner.encoder_proj`)
    with explicit compact per-stack attention & conv caches (`s{i}_attn_cache`, `s{i}_conv_cache`)
    and `convnext_left` state, enabling zero-allocation streaming inference across CPU / Metal /
    CUDA / WebGPU / WASM and full C++23 `kiri-opt` optimization.
  - `predictor`: batched stateless conv predictor (+ `joiner.decoder_proj`), dynamic batch `B`.
  - `joiner`: transducer joiner (`output_linear(tanh(enc_proj + dec_proj))`), dynamic batch `B`.

Also provides `verify_chibi_asr_v2_bundle()` and end-to-end streaming recognition directly
on a `BundleSession` (`recognize_streaming_bundle()`).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.kit import (
    ConstTensor,
    bundle_runtime_summary,
    extract_anchor_1,
    import_kiri_runtime,
    normalize_activation_dtype,
)
from kiri_recipes.chibi.asr_v2 import (
    ChibiASRv2,
    ChibiASRv2Config,
    Dictionary,
    DownsampledLayers,
    Hypothesis,
    SwooshConfig,
    decode_tokens,
    history,
    positions,
)


def _prepare_cpu_f32(model: nn.Module) -> nn.Module:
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
# Traceable Zipformer2 Primitives
# ---------------------------------------------------------------------------


class _TraceableSwoosh(nn.Module):
    """Exact traceable Swoosh activation using overflow-free softplus identity.

    softplus(u) = relu(u) + log(1 + exp(-abs(u))), abs(u) = relu(u) + relu(-u).
    """

    def __init__(self, c: SwooshConfig) -> None:
        super().__init__()
        self.shift = float(c.shift)
        self.slope = float(c.slope)
        self.offset = float(c.offset)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x + (-self.shift)
        pos = F.relu(u)
        abs_u = pos + F.relu(-u)
        sp = pos + torch.log(torch.exp(-abs_u) + 1.0)
        return (sp + (-self.slope) * x) + (-self.offset)


class _TraceableBiasNorm(nn.Module):
    def __init__(self, norm: nn.Module) -> None:
        super().__init__()
        self.register_buffer("neg_bias_buf", (-norm.bias.detach().float()).reshape(1, 1, -1).contiguous())
        self.scale = float(norm.log_scale.detach().float().exp().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diff = x + self.neg_bias_buf
        msq = (diff * diff).mean(dim=-1, keepdim=True)
        inv_rms = torch.pow(msq, -0.5) * self.scale
        return x * inv_rms


class _TraceableBypass(nn.Module):
    def __init__(self, bypass: nn.Module) -> None:
        super().__init__()
        self.register_buffer("scale_buf", bypass.bypass_scale.detach().float().reshape(1, 1, -1).contiguous())

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        return before + (after - before) * self.scale_buf


class _TraceableAttentionWeights(nn.Module):
    def __init__(self, mod: nn.Module, net: Any, stack: Any, chunk_t: int, left_len: int) -> None:
        super().__init__()
        self.heads = int(stack.heads)
        self.q_dim = int(stack.heads * net.query_head_dim)
        self.p_dim = int(stack.heads * net.pos_head_dim)
        self.q_dh = int(net.query_head_dim)
        self.p_dh = int(net.pos_head_dim)
        self.t = int(chunk_t)
        self.l = int(left_len)
        self.s = self.l + self.t
        self.in_proj = mod.in_proj
        l_off = self.s + self.t - 1
        with torch.no_grad():
            offsets = positions(int(net.pos_dim), -(self.s - 1), self.t - 1, torch.device("cpu"))
            pos_p = mod.linear_pos(offsets.to(mod.linear_pos.weight.dtype)).float()
            # Pre-projected & transposed [1, H, p_dh, L_off] (LICM-folded!)
            pos_p_t = pos_p.reshape(1, l_off, self.heads, self.p_dh).permute(0, 2, 3, 1).contiguous()
        self.register_buffer("pos_p_t_buf", pos_p_t)

    def forward(
        self,
        x: torch.Tensor,
        key_left: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [1, T, dim], key_left: [1, L, q_dim], attn_mask: [1, 1, 1, S]
        proj = self.in_proj(x)
        q = proj[:, :, : self.q_dim]
        k_cur = proj[:, :, self.q_dim : 2 * self.q_dim]
        by_pos = proj[:, :, 2 * self.q_dim :]

        k_all = torch.cat([key_left, k_cur], dim=1)  # [1, S, q_dim]
        new_key_left = k_all[:, self.s - self.l :, :]

        qh = q.reshape(1, self.t, self.heads, self.q_dh).transpose(1, 2)  # [1, H, T, q_dh]
        kh = k_all.reshape(1, self.s, self.heads, self.q_dh).transpose(1, 2)  # [1, H, S, q_dh]
        scores = torch.matmul(qh, kh.transpose(-2, -1))  # [1, H, T, S]

        l_off = self.s + self.t - 1
        zero_anchor = (x.reshape(-1)[:1] * 0.0).reshape(1, 1, 1, 1)
        pos_p_t = zero_anchor + self.pos_p_t_buf  # traced constant [1, H, p_dh, L_off]
        bph = by_pos.reshape(1, self.t, self.heads, self.p_dh).transpose(1, 2)  # [1, H, T, p_dh]
        by_off = torch.matmul(bph, pos_p_t)  # [1, H, T, L_off]

        # Exact gather-free relative shift: row i takes columns [T-1-i : T-1-i+S]
        if self.t > 1:
            shifted = (
                by_off.reshape(1, self.heads, self.t * l_off)[:, :, self.t - 1 : self.t - 1 + self.t * (l_off - 1)]
                .reshape(1, self.heads, self.t, l_off - 1)[:, :, :, : self.s]
            )
        else:
            shifted = by_off

        scores = scores + shifted + attn_mask
        weights = F.softmax(scores, dim=-1)  # [1, H, T, S]
        return weights, new_key_left


class _TraceableSelfAttention(nn.Module):
    def __init__(self, mod: nn.Module, heads: int, val_dh: int, chunk_t: int, left_len: int) -> None:
        super().__init__()
        self.heads = int(heads)
        self.val_dh = int(val_dh)
        self.t = int(chunk_t)
        self.l = int(left_len)
        self.s = self.l + self.t
        self.in_proj = mod.in_proj
        self.out_proj = mod.out_proj

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        val_left: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_cur = self.in_proj(x)  # [1, T, H*val_dh]
        v_all = torch.cat([val_left, v_cur], dim=1)  # [1, S, H*val_dh]
        new_val_left = v_all[:, self.s - self.l :, :]
        vh = v_all.reshape(1, self.s, self.heads, self.val_dh).transpose(1, 2)  # [1, H, S, val_dh]
        ctx = torch.matmul(weights, vh).transpose(1, 2).reshape(1, self.t, self.heads * self.val_dh)
        return self.out_proj(ctx), new_val_left


class _TraceableNonlinAttention(nn.Module):
    def __init__(self, mod: nn.Module, hidden: int, chunk_t: int, left_len: int) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.t = int(chunk_t)
        self.l = int(left_len)
        self.s = self.l + self.t
        self.in_proj = mod.in_proj
        self.out_proj = mod.out_proj

    def forward(
        self,
        x: torch.Tensor,
        weights_h0: torch.Tensor,
        nonlin_left: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        proj = self.in_proj(x)
        gate = proj[:, :, : self.hidden]
        val = proj[:, :, self.hidden : 2 * self.hidden]
        out_g = proj[:, :, 2 * self.hidden :]
        cur = val * torch.tanh(gate)
        all_v = torch.cat([nonlin_left, cur], dim=1)  # [1, S, hidden]
        new_left = all_v[:, self.s - self.l :, :]
        mixed = torch.matmul(weights_h0, all_v) * out_g  # [1, T, hidden]
        return self.out_proj(mixed), new_left


class _TraceableFeedForward(nn.Module):
    def __init__(self, mod: nn.Module, swoosh_l: SwooshConfig) -> None:
        super().__init__()
        self.in_proj = mod.in_proj
        self.activation = _TraceableSwoosh(swoosh_l)
        self.out_proj = mod.out_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.activation(self.in_proj(x)))


class _TraceableConvModule(nn.Module):
    def __init__(self, mod: nn.Module, dim: int, kernel: int, chunk_t: int, swoosh_r: SwooshConfig) -> None:
        super().__init__()
        self.dim = int(dim)
        self.kernel = int(kernel)
        self.before = self.kernel // 2
        self.t = int(chunk_t)
        self.in_proj = mod.in_proj
        self.causal_conv = mod.depthwise_conv.causal_conv
        self.chunkwise_conv = mod.depthwise_conv.chunkwise_conv
        self.activation = _TraceableSwoosh(swoosh_r)
        self.out_proj = mod.out_proj

        # Precompute fixed edge_scale(T) -> [1, dim, T]
        es = mod.depthwise_conv.edge_scale(self.t, torch.float32).detach().unsqueeze(0).contiguous()
        self.register_buffer("edge_scale_buf", es)

    def forward(
        self,
        x: torch.Tensor,
        conv_left: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [1, T, dim], conv_left: [1, before, dim]
        proj = self.in_proj(x)
        x_in = proj[:, :, : self.dim]
        gate = proj[:, :, self.dim :]
        xg = x_in * torch.sigmoid(gate)

        joined = torch.cat([conv_left, xg], dim=1)  # [1, before + T, dim]
        new_left = joined[:, self.before + self.t - self.before :, :]  # [1, before, dim]

        xc = joined.transpose(1, 2)  # [1, dim, before + T]
        c1 = self.causal_conv(xc)  # [1, dim, T]
        c2 = self.chunkwise_conv(xc[:, :, self.before :]) * self.edge_scale_buf
        y = (c1 + c2).transpose(1, 2)  # [1, T, dim]
        return self.out_proj(self.activation(y)), new_left


class _TraceableZipformerLayer(nn.Module):
    def __init__(self, layer: nn.Module, net: Any, stack: Any, chunk_t: int, left_len: int) -> None:
        super().__init__()
        self.q_dim = int(stack.heads * net.query_head_dim)
        self.nonlin_dim = int(stack.nonlin_attention)
        self.val_dim = int(stack.heads * net.value_head_dim)
        self.dim = int(stack.dim)
        self.before = int(stack.kernel) // 2

        self.self_attn_weights = _TraceableAttentionWeights(layer.self_attn_weights, net, stack, chunk_t, left_len)
        self.self_attn1 = _TraceableSelfAttention(layer.self_attn1, stack.heads, net.value_head_dim, chunk_t, left_len)
        self.self_attn2 = _TraceableSelfAttention(layer.self_attn2, stack.heads, net.value_head_dim, chunk_t, left_len)
        self.feed_forward1 = _TraceableFeedForward(layer.feed_forward1, net.swoosh_l)
        self.feed_forward2 = _TraceableFeedForward(layer.feed_forward2, net.swoosh_l)
        self.feed_forward3 = _TraceableFeedForward(layer.feed_forward3, net.swoosh_l)
        self.nonlin_attention = _TraceableNonlinAttention(layer.nonlin_attention, stack.nonlin_attention, chunk_t, left_len)
        self.conv_module1 = _TraceableConvModule(layer.conv_module1, stack.dim, stack.kernel, chunk_t, net.swoosh_r)
        self.conv_module2 = _TraceableConvModule(layer.conv_module2, stack.dim, stack.kernel, chunk_t, net.swoosh_r)
        self.norm = _TraceableBiasNorm(layer.norm)
        self.bypass = _TraceableBypass(layer.bypass)
        self.bypass_mid = _TraceableBypass(layer.bypass_mid)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        attn_cache: torch.Tensor,
        conv_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # attn_cache: [1, L, q_dim + nonlin_dim + 2*val_dim]
        # conv_cache: [1, 2*before, dim]
        c0 = self.q_dim
        c1 = c0 + self.nonlin_dim
        c2 = c1 + self.val_dim
        key_l = attn_cache[:, :, :c0]
        nl_l = attn_cache[:, :, c0:c1]
        v1_l = attn_cache[:, :, c1:c2]
        v2_l = attn_cache[:, :, c2:]
        conv1_l = conv_cache[:, : self.before, :]
        conv2_l = conv_cache[:, self.before :, :]

        before = x
        weights, new_key_l = self.self_attn_weights(x, key_l, attn_mask)
        weights_h0 = weights[:, 0:1, :, :].squeeze(1)  # [1, T, S]

        x = x + self.feed_forward1(x)
        nl_out, new_nl_l = self.nonlin_attention(x, weights_h0, nl_l)
        x = x + nl_out
        sa1_out, new_v1_l = self.self_attn1(x, weights, v1_l)
        x = x + sa1_out
        cv1_out, new_conv1_l = self.conv_module1(x, conv1_l)
        x = x + cv1_out
        x = x + self.feed_forward2(x)
        x = self.bypass_mid(before, x)
        sa2_out, new_v2_l = self.self_attn2(x, weights, v2_l)
        x = x + sa2_out
        cv2_out, new_conv2_l = self.conv_module2(x, conv2_l)
        x = x + cv2_out
        x = x + self.feed_forward3(x)
        out = self.bypass(before, self.norm(x))

        new_attn_cache = torch.cat([new_key_l, new_nl_l, new_v1_l, new_v2_l], dim=2)
        new_conv_cache = torch.cat([new_conv1_l, new_conv2_l], dim=1)
        return out, new_attn_cache, new_conv_cache


class _TraceableDownsample(nn.Module):
    def __init__(self, ds: nn.Module, in_t: int, dim: int) -> None:
        super().__init__()
        self.factor = int(ds.factor)
        if in_t % self.factor != 0:
            raise ValueError(f"Chunk length {in_t} must be divisible by downsample factor {self.factor}")
        self.out_t = int(in_t // self.factor)
        self.dim = int(dim)
        w = ds.bias.detach().float().softmax(0).reshape(1, 1, self.factor, 1).contiguous()
        self.register_buffer("w_buf", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x.reshape(1, self.out_t, self.factor, self.dim)
        return (xr * self.w_buf).sum(dim=2)


class _TraceableStack(nn.Module):
    def __init__(self, stack_mod: nn.Module, net: Any, stack_cfg: Any, chunk_50hz: int, left_50hz: int) -> None:
        super().__init__()
        self.factor = int(stack_cfg.downsample)
        self.chunk_50hz = int(chunk_50hz)
        self.dim = int(stack_cfg.dim)
        self.sub_t = self.chunk_50hz // self.factor
        self.sub_l = int(left_50hz) // self.factor
        self.n_layers = int(stack_cfg.layers)
        self.attn_cache_c = int(
            stack_cfg.heads * net.query_head_dim
            + stack_cfg.nonlin_attention
            + 2 * stack_cfg.heads * net.value_head_dim
        )
        self.conv_cache_t = 2 * (int(stack_cfg.kernel) // 2)

        if isinstance(stack_mod, DownsampledLayers):
            self.downsample = _TraceableDownsample(stack_mod.downsample, self.chunk_50hz, self.dim)
            raw_layers = stack_mod.encoder.layers
            self.out_combiner = _TraceableBypass(stack_mod.out_combiner)
        else:
            self.downsample = None
            raw_layers = stack_mod.layers
            self.out_combiner = None

        self.layers = nn.ModuleList(
            _TraceableZipformerLayer(layer, net, stack_cfg, self.sub_t, self.sub_l) for layer in raw_layers
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        stack_attn_cache: torch.Tensor,
        stack_conv_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # stack_attn_cache: [n_layers, sub_l, attn_cache_c]
        # stack_conv_cache: [n_layers, 2*before, dim]
        x_in = x
        if self.downsample is not None:
            h = self.downsample(x_in)
        else:
            h = x_in

        new_attn_list: List[torch.Tensor] = []
        new_conv_list: List[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            la = stack_attn_cache[idx : idx + 1]
            lc = stack_conv_cache[idx : idx + 1]
            h, na, nc = layer(h, attn_mask, la, lc)
            new_attn_list.append(na)
            new_conv_list.append(nc)

        new_attn = torch.cat(new_attn_list, dim=0)
        new_conv = torch.cat(new_conv_list, dim=0)

        if self.out_combiner is not None:
            # Upsample by repeating each frame `factor` times along time axis
            up = torch.cat([h.unsqueeze(2)] * self.factor, dim=2).reshape(1, self.chunk_50hz, self.dim)
            out = self.out_combiner(x_in, up)
        else:
            out = h
        return out, new_attn, new_conv


class ChibiASRv2EncoderChunkWrapper(nn.Module):
    """Traceable 320 ms streaming chunk encoder (+ `joiner.encoder_proj`)."""

    def __init__(self, model: ChibiASRv2) -> None:
        super().__init__()
        cfg = model.config
        net = cfg.network
        self.chunk_50hz = int(cfg.stream.chunk)
        self.left_50hz = int(cfg.stream.left)
        self.ahead_convnext = int(model.encoder_embed.convnext.ahead)
        self.channels = int(model.encoder_embed.channels)
        self.bands = int(model.encoder_embed.bands)
        self.dims = [int(s.dim) for s in net.stacks]

        # Preserve naming tokens so C++23 PGO key matching hits 100% of Linear layers
        self.embed_conv0 = model.encoder_embed.conv["0"]
        self.embed_conv4 = model.encoder_embed.conv["4"]
        self.embed_conv7 = model.encoder_embed.conv["7"]
        self.embed_act = _TraceableSwoosh(net.swoosh_r)
        self.convnext_dw = model.encoder_embed.convnext.depthwise_conv
        self.convnext_pw1 = model.encoder_embed.convnext.pointwise_conv1
        self.convnext_act = _TraceableSwoosh(net.swoosh_l)
        self.convnext_pw2 = model.encoder_embed.convnext.pointwise_conv2
        self.encoder_embed_out = model.encoder_embed.out
        self.encoder_embed_out_norm = _TraceableBiasNorm(model.encoder_embed.out_norm)

        self.encoder = nn.Module()
        self.encoder.encoders = nn.ModuleList(
            _TraceableStack(s_mod, net, s_cfg, self.chunk_50hz, self.left_50hz)
            for s_mod, s_cfg in zip(model.encoder.encoders, net.stacks)
        )
        self.downsample_output = _TraceableDownsample(
            model.encoder.downsample_output, self.chunk_50hz, int(net.stacks[-1].dim)
        )
        self.joiner_encoder_proj = model.joiner.encoder_proj

    def forward(
        self,
        feats: torch.Tensor,
        convnext_left: torch.Tensor,
        *stack_args: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        # feats: [1, 2*chunk + ahead, n_mels], convnext_left: [1, C, ahead_cn, bands]
        # stack_args: for each stack s: (attn_mask_s, attn_cache_s, conv_cache_s)
        x = feats.unsqueeze(1)  # [1, 1, T_mel, n_mels]
        x = self.embed_act(self.embed_conv0(x))
        x = self.embed_act(self.embed_conv4(x))
        x = self.embed_act(self.embed_conv7(x))  # [1, C, chunk_50hz + ahead_cn, bands]

        x_cur = x[:, :, : self.chunk_50hz, :]
        x_ahead = x[:, :, self.chunk_50hz :, :]
        cn_joined = torch.cat([convnext_left, x_cur], dim=2)
        new_cn_left = cn_joined[:, :, self.chunk_50hz :, :]
        cn_in = torch.cat([cn_joined, x_ahead], dim=2)
        y = self.convnext_dw(cn_in)
        y = self.convnext_pw2(self.convnext_act(self.convnext_pw1(y)))
        x_cn = x_cur + y  # [1, C, chunk_50hz, bands]

        # [1, C, T, F] -> [1, T, C*F]
        h = x_cn.transpose(1, 2).reshape(1, self.chunk_50hz, self.channels * self.bands)
        h = self.encoder_embed_out_norm(self.encoder_embed_out(h))

        new_caches: List[torch.Tensor] = []
        prev_dim = self.dims[0]
        for idx, (stack_mod, dim) in enumerate(zip(self.encoder.encoders, self.dims)):
            if dim > prev_dim:
                h = F.pad(h, (0, dim - prev_dim))
            elif dim < prev_dim:
                h = h[:, :, :dim]
            prev_dim = dim
            amask = stack_args[3 * idx]
            acache = stack_args[3 * idx + 1]
            ccache = stack_args[3 * idx + 2]
            h, na, nc = stack_mod(h, amask, acache, ccache)
            new_caches.append(na)
            new_caches.append(nc)

        enc_25hz = self.downsample_output(h)  # [1, T_out, D]
        enc_proj = self.joiner_encoder_proj(enc_25hz)  # [1, T_out, joiner_dim]
        return (enc_proj, new_cn_left, *new_caches)


class ChibiASRv2PredictorWrapper(nn.Module):
    """Traceable batched Predictor + `joiner.decoder_proj`."""

    def __init__(self, model: ChibiASRv2) -> None:
        super().__init__()
        self.decoder_embedding = model.decoder.embedding
        self.conv = model.decoder.conv
        self.joiner_decoder_proj = model.joiner.decoder_proj

    def forward(self, history_ids: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        # history_ids: [B, ctx] int64 (>= 0), history_mask: [B, ctx, 1] f32 (0 or 1)
        emb = self.decoder_embedding(history_ids) * history_mask
        y = F.relu(self.conv(emb.transpose(1, 2)))[:, :, 0:1].squeeze(2)
        return self.joiner_decoder_proj(y)


class ChibiASRv2JoinerWrapper(nn.Module):
    """Traceable Transducer Joiner (`output_linear(tanh(enc_proj + dec_proj))`)."""

    def __init__(self, model: ChibiASRv2) -> None:
        super().__init__()
        self.output_linear = model.joiner.output_linear

    def forward(self, enc_proj: torch.Tensor, dec_proj: torch.Tensor) -> torch.Tensor:
        # enc_proj: [1, joiner_dim], dec_proj: [B, joiner_dim]
        return self.output_linear(torch.tanh(enc_proj + dec_proj))


# ---------------------------------------------------------------------------
# Export & Verification
# ---------------------------------------------------------------------------


def _build_chunk_io_spec(model: ChibiASRv2) -> Tuple[List[str], List[str], List[torch.Tensor], List[List[str]]]:
    cfg = model.config
    net = cfg.network
    n_mels = int(cfg.audio.n_mels)
    chunk_mel = 2 * int(cfg.stream.chunk) + int(model.encoder_embed.ahead)
    cn_ahead = int(model.encoder_embed.convnext.ahead)
    cn_c = int(model.encoder_embed.channels)
    cn_b = int(model.encoder_embed.bands)

    in_names = ["feats", "convnext_left"]
    out_names = ["enc_proj", "new_convnext_left"]
    state_pairs = [["convnext_left", "new_convnext_left"]]
    examples: List[torch.Tensor] = [
        torch.randn(1, chunk_mel, n_mels, dtype=torch.float32),
        torch.zeros(1, cn_c, cn_ahead, cn_b, dtype=torch.float32),
    ]

    chunk_50hz = int(cfg.stream.chunk)
    left_50hz = int(cfg.stream.left)
    for idx, s in enumerate(net.stacks):
        sub_t = chunk_50hz // int(s.downsample)
        sub_l = left_50hz // int(s.downsample)
        attn_c = int(s.heads * net.query_head_dim + s.nonlin_attention + 2 * s.heads * net.value_head_dim)
        conv_t = 2 * (int(s.kernel) // 2)
        in_names.extend([f"s{idx}_attn_mask", f"s{idx}_attn_cache", f"s{idx}_conv_cache"])
        out_names.extend([f"new_s{idx}_attn_cache", f"new_s{idx}_conv_cache"])
        state_pairs.append([f"s{idx}_attn_cache", f"new_s{idx}_attn_cache"])
        state_pairs.append([f"s{idx}_conv_cache", f"new_s{idx}_conv_cache"])
        examples.extend(
            [
                torch.zeros(1, 1, 1, sub_l + sub_t, dtype=torch.float32),
                torch.zeros(int(s.layers), sub_l, attn_c, dtype=torch.float32),
                torch.zeros(int(s.layers), conv_t, int(s.dim), dtype=torch.float32),
            ]
        )
    return in_names, out_names, examples, state_pairs


def export_chibi_asr_v2_bundle(
    model: ChibiASRv2,
    out_dir: Union[str, Path],
    *,
    activation_dtype: str = "f32",
    max_beam: int = 16,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Export `ChibiASRv2` to a Multi-Function Graph IR v2 bundle (`encoder_chunk`, `predictor`, `joiner`)."""
    kr = import_kiri_runtime()
    act_dt = normalize_activation_dtype(activation_dtype)
    cpu_model = _prepare_cpu_f32(model)
    cfg = cpu_model.config
    net = cfg.network

    enc_wrap = ChibiASRv2EncoderChunkWrapper(cpu_model).eval()
    pred_wrap = ChibiASRv2PredictorWrapper(cpu_model).eval()
    join_wrap = ChibiASRv2JoinerWrapper(cpu_model).eval()

    in_names, out_names, enc_examples, state_pairs = _build_chunk_io_spec(cpu_model)
    ctx = int(net.predictor_context)
    jdim = int(net.joiner_dim)
    # Pick trace batch size distinct from ctx (2), jdim, vocab
    trace_b = 3 if int(max_beam) >= 3 else 1

    functions = {
        "encoder_chunk": {
            "model": enc_wrap,
            "example_inputs": tuple(enc_examples),
            "input_names": in_names,
            "output_names": out_names,
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": "cpu",
        },
        "predictor": {
            "model": pred_wrap,
            "example_inputs": (
                torch.zeros(trace_b, ctx, dtype=torch.int64),
                torch.ones(trace_b, ctx, 1, dtype=torch.float32),
            ),
            "input_names": ["history_ids", "history_mask"],
            "output_names": ["dec_proj"],
            "dynamic_axes": {"history_ids": {0: "B"}, "history_mask": {0: "B"}},
            "max_dims": {"B": int(max_beam)},
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": "cpu",
        },
        "joiner": {
            "model": join_wrap,
            "example_inputs": (
                torch.zeros(1, jdim, dtype=torch.float32),
                torch.zeros(trace_b, jdim, dtype=torch.float32),
            ),
            "input_names": ["enc_proj", "dec_proj"],
            "output_names": ["logits"],
            "dynamic_axes": {"dec_proj": {0: "B"}},
            "max_dims": {"B": int(max_beam)},
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": "cpu",
        },
    }
    pipeline = {
        "type": "streaming_transducer",
        "encoder_function": "encoder_chunk",
        "predictor_function": "predictor",
        "joiner_function": "joiner",
        "state_pairs": state_pairs,
    }
    metadata: Dict[str, Any] = {
        "arch": "chibi_asr_v2",
        "config": cfg.to_dict(),
        "frontend_mean": cpu_model.frontend.mean.detach().cpu().float().tolist(),
        "frontend_std": cpu_model.frontend.std.detach().cpu().float().tolist(),
        "silence_frame": cpu_model.silence_frame(torch.device("cpu")).detach().cpu().float().tolist(),
        "chunk_mel_frames": int(2 * cfg.stream.chunk + cpu_model.encoder_embed.ahead),
        "chunk_step_mel_frames": int(2 * cfg.stream.chunk),
        "max_beam": int(max_beam),
    }
    return kr.export_kiri_bundle(
        functions,
        out_dir,
        name=name or "chibi_asr_v2",
        default_function="encoder_chunk",
        pipeline=pipeline,
        metadata=metadata,
    )


def _init_bundle_stream_state(cfg: ChibiASRv2Config) -> Dict[str, np.ndarray]:
    net = cfg.network
    cn_ahead = int(net.convnext_kernel) // 2
    cn_c = int(net.embed_channels[-1])
    cn_b = ((int(cfg.audio.n_mels) - 1) // 2 - 1) // 2
    left_50hz = int(cfg.stream.left)

    st: Dict[str, np.ndarray] = {
        "convnext_left": np.zeros((1, cn_c, cn_ahead, cn_b), dtype=np.float32),
    }
    for idx, s in enumerate(net.stacks):
        sub_l = left_50hz // int(s.downsample)
        attn_c = int(s.heads * net.query_head_dim + s.nonlin_attention + 2 * s.heads * net.value_head_dim)
        conv_t = 2 * (int(s.kernel) // 2)
        st[f"s{idx}_attn_cache"] = np.zeros((int(s.layers), sub_l, attn_c), dtype=np.float32)
        st[f"s{idx}_conv_cache"] = np.zeros((int(s.layers), conv_t, int(s.dim)), dtype=np.float32)
    return st


def _build_step_attn_masks(cfg: ChibiASRv2Config, chunks_done: int) -> Dict[str, np.ndarray]:
    net = cfg.network
    chunk_50hz = int(cfg.stream.chunk)
    left_50hz = int(cfg.stream.left)
    masks: Dict[str, np.ndarray] = {}
    for idx, s in enumerate(net.stacks):
        sub_t = chunk_50hz // int(s.downsample)
        sub_l = left_50hz // int(s.downsample)
        valid_left = min(sub_l, int(chunks_done) * sub_t)
        m = np.zeros((1, 1, 1, sub_l + sub_t), dtype=np.float32)
        if valid_left < sub_l:
            m[:, :, :, : sub_l - valid_left] = -1e9
        masks[f"s{idx}_attn_mask"] = m
    return masks


def recognize_streaming_bundle(
    bs: Any,
    samples: np.ndarray,
    *,
    frontend: Optional[nn.Module] = None,
    beam: Optional[int] = None,
    blank_penalty: Optional[float] = None,
    words: Sequence[str] = (),
    word_score: Optional[float] = None,
    fillers: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run end-to-end 320 ms streaming recognition directly on a `kiri_runtime.BundleSession`."""
    meta = bs.metadata
    cfg = ChibiASRv2Config.from_dict(meta["config"])

    wav = np.asarray(samples, dtype=np.float32).reshape(-1)
    if frontend is not None:
        with torch.no_grad():
            feats_np = (
                frontend(torch.from_numpy(wav)).cpu().numpy()
                if frontend.frames_of(len(wav)) > 0
                else np.zeros((0, cfg.audio.n_mels), dtype=np.float32)
            )
        silence = np.asarray(meta["silence_frame"], dtype=np.float32).reshape(1, cfg.audio.n_mels)
    else:
        from kiri_recipes.chibi.asr_v2 import Frontend

        fe = Frontend(cfg.audio)
        fe.mean.copy_(torch.tensor(meta["frontend_mean"], dtype=torch.float32))
        fe.std.copy_(torch.tensor(meta["frontend_std"], dtype=torch.float32))
        with torch.no_grad():
            feats_np = (
                fe(torch.from_numpy(wav)).cpu().numpy()
                if fe.frames_of(len(wav)) > 0
                else np.zeros((0, cfg.audio.n_mels), dtype=np.float32)
            )
            silence = fe(torch.zeros(cfg.audio.window, dtype=torch.float32)).cpu().numpy()

    chunk = int(meta["chunk_step_mel_frames"])
    total_chunk = int(meta["chunk_mel_frames"])
    ahead = total_chunk - chunk
    tail = int(cfg.decoding.tail)

    eff_beam = cfg.decoding.beam if beam is None else int(beam)
    chosen = next((s for s in cfg.decoding.searches if s.beam == eff_beam), None)
    if blank_penalty is None:
        blank_penalty = float(chosen.blank_penalty.stream) if chosen is not None else 0.75
    dictionary = None
    if words:
        ws = float(chosen.word_score) if (word_score is None and chosen and chosen.word_score is not None) else float(word_score or 1.5)
        dictionary = Dictionary(words, cfg.tokens, ws)

    ctx = int(cfg.network.predictor_context)
    state = _init_bundle_stream_state(cfg)
    chunks_done = 0

    # Prepare padded feature stream (audio + tail silence + last chunk padding)
    n_rem = len(feats_np)
    total_chunks = max(1, math.ceil((n_rem + tail) / chunk))
    need_frames = total_chunks * chunk + ahead
    if need_frames > n_rem:
        pad = np.repeat(silence, need_frames - n_rem, axis=0)
        buf = np.concatenate([feats_np, pad], axis=0)
    else:
        buf = feats_np

    hyps: List[Hypothesis] = [Hypothesis([], 0.0, 0)]
    pred_cache: Dict[Tuple[int, ...], np.ndarray] = {}

    def _predict_batch(histories: List[List[int]]) -> np.ndarray:
        missing_keys: List[Tuple[int, ...]] = []
        for h in histories:
            k = tuple(h)
            if k not in pred_cache and k not in missing_keys:
                missing_keys.append(k)
        if missing_keys:
            ids = np.array([[max(0, v) for v in k] for k in missing_keys], dtype=np.int64)
            msk = np.array([[[1.0 if v >= 0 else 0.0] for v in k] for k in missing_keys], dtype=np.float32)
            out = bs.call("predictor", {"history_ids": ids, "history_mask": msk})["dec_proj"]
            for i, k in enumerate(missing_keys):
                pred_cache[k] = np.ascontiguousarray(out[i : i + 1], dtype=np.float32)
        return np.concatenate([pred_cache[tuple(h)] for h in histories], axis=0)

    n_stacks = len(cfg.network.stacks)
    pos = 0
    while pos + total_chunk <= len(buf):
        chunk_feats = np.ascontiguousarray(buf[pos : pos + total_chunk][None, :, :], dtype=np.float32)
        pos += chunk
        inp = {"feats": chunk_feats, **state, **_build_step_attn_masks(cfg, chunks_done)}
        out = bs.call("encoder_chunk", inp)
        chunks_done += 1

        state["convnext_left"] = out["new_convnext_left"]
        for s_idx in range(n_stacks):
            state[f"s{s_idx}_attn_cache"] = out[f"new_s{s_idx}_attn_cache"]
            state[f"s{s_idx}_conv_cache"] = out[f"new_s{s_idx}_conv_cache"]

        enc_proj = out["enc_proj"][0]  # [T_out, joiner_dim]
        for t in range(enc_proj.shape[0]):
            frame = np.ascontiguousarray(enc_proj[t : t + 1], dtype=np.float32)
            if eff_beam == 1:
                h0 = hyps[0]
                dec_p = _predict_batch([history(h0.tokens, ctx)])
                lg = bs.call("joiner", {"enc_proj": frame, "dec_proj": dec_p})["logits"][0].astype(np.float64)
                lg[0] -= blank_penalty
                tok = int(np.argmax(lg))
                if tok != 0:
                    h0.tokens.append(tok)
            else:
                hists = [history(h.tokens, ctx) for h in hyps]
                dec_p = _predict_batch(hists)
                lg = bs.call("joiner", {"enc_proj": frame, "dec_proj": dec_p})["logits"].astype(np.float64)
                lg[:, 0] -= blank_penalty
                # log_softmax
                mx = np.max(lg, axis=-1, keepdims=True)
                lse = mx + np.log(np.sum(np.exp(lg - mx), axis=-1, keepdims=True))
                log_p = lg - lse
                base_scores = np.array([h.score for h in hyps], dtype=np.float64)[:, None]
                scores = log_p + base_scores
                if dictionary is not None:
                    scores = scores + dictionary.bonuses([h.word for h in hyps], torch.device("cpu")).numpy()
                flat = scores.reshape(-1)
                k_top = min(eff_beam, flat.size)
                top_idx = np.argpartition(flat, -k_top)[-k_top:]
                top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
                vocab = scores.shape[1]
                merged: Dict[Tuple[int, ...], Hypothesis] = {}
                for idx_i in top_idx.tolist():
                    src, tok = divmod(idx_i, vocab)
                    sc = float(flat[idx_i])
                    h = hyps[src]
                    toks = h.tokens if tok == 0 else h.tokens + [tok]
                    key = tuple(toks)
                    same = merged.get(key)
                    if same is not None:
                        a = same.score
                        same.score = max(a, sc) + math.log1p(math.exp(-abs(a - sc)))
                    else:
                        w = 0 if dictionary is None else dictionary.step(h.word, tok)
                        merged[key] = Hypothesis(toks, sc, w)
                hyps = list(merged.values())

    def _score_hyp(h: Hypothesis) -> float:
        unfinished = 0.0 if dictionary is None else dictionary.final(h.word)
        return (h.score + unfinished) / (len(h.tokens) + ctx)

    best_tokens = list(max(hyps, key=_score_hyp).tokens)
    return {
        "text": decode_tokens(cfg, best_tokens, fillers),
        "tokens": best_tokens,
        "chunks": chunks_done,
    }


@torch.no_grad()
def verify_chibi_asr_v2_bundle(
    model: ChibiASRv2,
    bundle_dir: Union[str, Path],
    *,
    num_chunks: int = 3,
    seed: int = 1234,
    atol: float = 1e-3,
    device: str = "auto",
) -> Dict[str, Any]:
    """Verify exported `ChibiASRv2` v2 bundle against PyTorch across multi-chunk streaming, predictor & joiner."""
    kr = import_kiri_runtime()
    cpu_model = _prepare_cpu_f32(model)
    cfg = cpu_model.config
    n_mels = int(cfg.audio.n_mels)
    chunk_step = 2 * int(cfg.stream.chunk)
    ahead = int(cpu_model.encoder_embed.ahead)
    total_mel = int(num_chunks) * chunk_step + ahead
    gen = torch.Generator().manual_seed(int(seed))
    feats_all = torch.randn(total_mel, n_mels, generator=gen, dtype=torch.float32)

    with kr.BundleSession.load(bundle_dir, device=device) as bs:
        # 1. Multi-chunk streaming encoder parity (tests cache carry-over & left-context mask)
        pt_state = cpu_model.start(cfg.stream.left)
        bs_state = _init_bundle_stream_state(cfg)
        n_stacks = len(cfg.network.stacks)
        max_enc_diff = 0.0
        last_enc_proj_np = None

        for c_idx in range(int(num_chunks)):
            f_chunk = feats_all[c_idx * chunk_step : c_idx * chunk_step + chunk_step + ahead]
            pt_enc = cpu_model.encode(f_chunk, pt_state)
            pt_proj = cpu_model.joiner.encoder_proj(pt_enc.out).unsqueeze(0).numpy()

            inp = {
                "feats": np.ascontiguousarray(f_chunk.unsqueeze(0).numpy(), dtype=np.float32),
                **bs_state,
                **_build_step_attn_masks(cfg, c_idx),
            }
            bs_out = bs.call("encoder_chunk", inp)
            bs_proj = bs_out["enc_proj"]
            diff = float(np.max(np.abs(bs_proj - pt_proj)))
            if not np.isfinite(diff) or diff > max_enc_diff:
                max_enc_diff = diff
            last_enc_proj_np = bs_proj[0, 0:1]

            bs_state["convnext_left"] = bs_out["new_convnext_left"]
            for s_idx in range(n_stacks):
                bs_state[f"s{s_idx}_attn_cache"] = bs_out[f"new_s{s_idx}_attn_cache"]
                bs_state[f"s{s_idx}_conv_cache"] = bs_out[f"new_s{s_idx}_conv_cache"]

        # 2. Predictor parity (including -1 mask handling)
        ctx = int(cfg.network.predictor_context)
        vocab = len(cfg.tokens)
        hist_raw = torch.tensor([[-1, 0], [0, min(5, vocab - 1)], [min(3, vocab - 1), min(7, vocab - 1)]], dtype=torch.long)
        pt_dec = cpu_model.joiner.decoder_proj(cpu_model.decoder(hist_raw)).numpy()
        bs_dec = bs.call(
            "predictor",
            {
                "history_ids": hist_raw.clamp(min=0).numpy().astype(np.int64),
                "history_mask": (hist_raw >= 0).float().unsqueeze(-1).numpy().astype(np.float32),
            },
        )["dec_proj"]
        pred_diff = float(np.max(np.abs(bs_dec - pt_dec)))

        # 3. Joiner parity
        assert last_enc_proj_np is not None
        pt_join = cpu_model.joiner(torch.from_numpy(last_enc_proj_np), torch.from_numpy(pt_dec)).numpy()
        bs_join = bs.call("joiner", {"enc_proj": last_enc_proj_np, "dec_proj": bs_dec})["logits"]
        join_diff = float(np.max(np.abs(bs_join - pt_join)))

        return {
            "encoder_chunk_max_diff": max_enc_diff,
            "predictor_max_diff": pred_diff,
            "joiner_max_diff": join_diff,
            "num_chunks_verified": int(num_chunks),
            "within_atol": bool(
                np.isfinite(max_enc_diff)
                and np.isfinite(pred_diff)
                and np.isfinite(join_diff)
                and max_enc_diff < atol
                and pred_diff < atol
                and join_diff < atol
            ),
            **bundle_runtime_summary(bs),
        }


__all__ = [
    "ChibiASRv2EncoderChunkWrapper",
    "ChibiASRv2PredictorWrapper",
    "ChibiASRv2JoinerWrapper",
    "export_chibi_asr_v2_bundle",
    "verify_chibi_asr_v2_bundle",
    "recognize_streaming_bundle",
]
