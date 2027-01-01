"""Standalone KIRI checkpoint loader & Multi-Function Graph IR v2 bundle exporter for Irodori-TTS-v5-Small + Semantic-DACVAE.

Exports ALL 10 inference functions into a SINGLE zero-PyTorch `kiri_graph.json` + `model.safetensors` bundle
(with automatic weight deduplication so `voice_encode` and `style_encode` store the 25-layer Caption ModernBERT ONCE!):
  1. `text_encode`         : ModernBERT Text Backbone + Projector + RMSNorm (`e8_embedding` + `e8_linear`)
  2. `voice_encode`        : ModernBERT Caption Backbone + Voice Projector + RMSNorm
  3. `style_encode`        : Shared ModernBERT Caption Backbone + Style Projector + RMSNorm
  4. `speaker_encode`      : 8-layer LatentEncoder + RMSNorm
  5. `prefix_encode`       : 8-layer LatentEncoder + RMSNorm
  6. `duration_states`     : 3-layer Condition-Modulated DurationPredictor -> (token_logits, scope_alpha, unit_h)
  7. `dit_project_context` : Pre-projects all 5 conditions' K/V across all 12 DiT layers (reused across Euler steps!)
  8. `dit_velocity_step`   : 12-layer RF-DiT velocity prediction with LowRankAdaLN, half-RoPE, JointAttention, SwiGLU
  9. `dac_encode`          : Clean Semantic-DACVAE Encoder (`e8_linear` + fused `snake1d`)
 10. `dac_decode`          : Clean Semantic-DACVAE Decoder (`EquivUpsample1d` `e8_linear` + fused `snake1d` + `tanh`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from safetensors.torch import load_file as load_safetensors_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.quant import QuantizedEmbedding
from kiri.seed_vq import SeedVQLinear, SeedVQSpec
from kiri.sites import set_module_by_path
from kiri.kit import import_kiri_runtime
from kiri_recipes.irodori.dacvae import SemanticDACVAE
from kiri_recipes.irodori.model import IrodoriTTSv5
from kiri_recipes.irodori.seed_vq_emb import SeedVQEmbedding


# ---------------------------------------------------------------------------
# Standalone KIRI Checkpoint Loader (ZERO teacher checkpoint required!)
# ---------------------------------------------------------------------------


def _materialize_quant_modules(root: nn.Module, q_meta: Dict[str, Any], state: Dict[str, torch.Tensor]) -> None:
    for path, info in q_meta.items():
        qtype = info["type"]
        if qtype == "SeedVQLinear":
            sp = info["spec"]
            spec = SeedVQSpec(**sp)
            codes = state[f"{path}.codes"]
            scales = state[f"{path}.scales"]
            scale_row = state.get(f"{path}.scale_row", None)
            bias = state.get(f"{path}.bias", None) if info.get("has_bias", False) else None
            mod = SeedVQLinear(
                in_features=int(info["in_features"]),
                out_features=int(info["out_features"]),
                spec=spec,
                codes=codes,
                scales=scales,
                scale_row=scale_row,
                bias=bias,
            )
            set_module_by_path(root, path, mod)
        elif qtype == "SeedVQEmbedding":
            sp = info["spec"]
            spec = SeedVQSpec(**sp)
            mod = SeedVQEmbedding(
                num_embeddings=int(info["num_embeddings"]),
                embedding_dim=int(info["embedding_dim"]),
                spec=spec,
                codes=state[f"{path}.codes"],
                scales=state[f"{path}.scales"],
                scale_row=state.get(f"{path}.scale_row", None),
                padding_idx=info.get("padding_idx", None),
            )
            set_module_by_path(root, path, mod)
        elif qtype == "QuantizedEmbedding":
            bits = int(info["bits"])
            if bits == 4:
                mod = QuantizedEmbedding(
                    int(info["num_embeddings"]),
                    int(info["embedding_dim"]),
                    padding_idx=info.get("padding_idx", None),
                    qweight_packed=state[f"{path}.qweight_packed"],
                    scales=state[f"{path}.scales"],
                    bits=4,
                    group_size=int(info["group_size"]),
                )
            else:
                mod = QuantizedEmbedding(
                    int(info["num_embeddings"]),
                    int(info["embedding_dim"]),
                    padding_idx=info.get("padding_idx", None),
                    qweight=state[f"{path}.qweight"],
                    scales=state[f"{path}.scales"],
                    bits=8,
                    group_size=int(info["group_size"]),
                )
            set_module_by_path(root, path, mod)


def load_irodori_kiri_checkpoint(
    ckpt_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[IrodoriTTSv5, SemanticDACVAE, Dict[str, Any]]:
    """Load standalone compressed KIRI Irodori-TTS-v5 + Semantic-DACVAE checkpoint."""
    p = Path(ckpt_dir)
    manifest = json.loads((p / "kiri_manifest.json").read_text(encoding="utf-8"))

    # Build TTS skeleton
    tts = IrodoriTTSv5(manifest["model_config"], manifest["text_encoder_config"])
    drop_t = set(int(i) for i in manifest.get("text_bb_drop_layers", []))
    if drop_t:
        tts.pretrained_text_backbone.layers = nn.ModuleList(
            [l for i, l in enumerate(tts.pretrained_text_backbone.layers) if i not in drop_t]
        )
        tts.pretrained_text_backbone.num_hidden_layers = len(tts.pretrained_text_backbone.layers)
    drop_c = set(int(i) for i in manifest.get("caption_bb_drop_layers", []))
    if drop_c:
        tts.pretrained_caption_backbone.layers = nn.ModuleList(
            [l for i, l in enumerate(tts.pretrained_caption_backbone.layers) if i not in drop_c]
        )
        tts.pretrained_caption_backbone.num_hidden_layers = len(tts.pretrained_caption_backbone.layers)

    tts_sd = load_safetensors_file(str(p / "irodori_v5_kiri.safetensors"), device="cpu")
    _materialize_quant_modules(tts, manifest["tts_quant_modules"], tts_sd)
    # Upcast tiny FP16 dense weights back to FP32 for clean inference / tracing
    tts_rem = {}
    q_prefixes = tuple(k + "." for k in manifest["tts_quant_modules"].keys())
    for k, v in tts_sd.items():
        if not k.startswith(q_prefixes):
            tts_rem[k] = v.float() if v.dtype == torch.float16 else v
    tts.load_state_dict(tts_rem, strict=False)

    # Build DACVAE skeleton
    dac = SemanticDACVAE(**manifest["dacvae_config"])
    min_p = int(manifest.get("dacvae_linear_convs_min_params", 200_000))
    dac.convert_large_convs_to_linear(min_params=min_p)
    dac_sd = load_safetensors_file(str(p / "dacvae_kiri.safetensors"), device="cpu")
    _materialize_quant_modules(dac, manifest["dac_quant_modules"], dac_sd)
    dac_q_prefixes = tuple(k + "." for k in manifest["dac_quant_modules"].keys())
    dac_rem = {}
    for k, v in dac_sd.items():
        if not k.startswith(dac_q_prefixes):
            dac_rem[k] = v.float() if v.dtype == torch.float16 else v
    dac.load_state_dict(dac_rem, strict=False)

    return tts.to(device).eval(), dac.to(device).eval(), manifest


# ---------------------------------------------------------------------------
# Traceable Graph IR v2 Wrappers
# ---------------------------------------------------------------------------


class _UnitRMSNorm(nn.Module):
    """Weightless (unit-scale) RMSNorm leaf recognized natively by `kiri_runtime` exporter."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), None, self.eps)


class _RMSNorm1d(nn.Module):
    """1D RMSNorm leaf recognized natively by `kiri_runtime` exporter."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.detach().float())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (int(self.weight.shape[0]),), self.weight, self.eps)


class _TraceablePerHeadNorm(nn.Module):
    """Wrapper whose class name does NOT match `*RMSNorm*` so 2D `(H, Dh)` scales are traced!"""

    def __init__(self, weight_2d: torch.Tensor, eps: float = 1e-5) -> None:
        super().__init__()
        w = weight_2d.detach().float()
        self._unit = _UnitRMSNorm(int(w.shape[-1]), eps)
        self.register_buffer("_scale_4d", w.view(1, 1, int(w.shape[0]), int(w.shape[1])))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._unit(x) * self._scale_4d


def _TraceableRMSNorm(orig: nn.Module) -> nn.Module:
    w = orig.weight.detach().float()
    eps = float(orig.eps)
    if w.ndim == 1:
        return _RMSNorm1d(w, eps)
    return _TraceablePerHeadNorm(w, eps)


class _TraceableModernBertLayer(nn.Module):
    def __init__(self, orig: nn.Module, max_seq_len: int) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.attn_norm = orig.attn_norm
        self.Wqkv = orig.attn.Wqkv
        self.Wo = orig.attn.Wo
        self.num_heads = int(orig.attn.num_heads)
        self.head_dim = int(orig.attn.head_dim)
        self.is_global = bool(orig.attn.is_global)
        self.rope = kr.RoPE(
            head_dim=self.head_dim,
            max_seq_len=max_seq_len,
            base=float(orig.attn.rope.theta),
            interleaved=False,
            seq_dim=-2,
        )
        self.mlp_norm = orig.mlp_norm
        self.w_act = orig.mlp.w_act
        self.w_gate = orig.mlp.w_gate
        self.mlp_wo = orig.mlp.Wo

    def forward(self, x: torch.Tensor, full_bias: torch.Tensor, slide_bias: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        qkv = self.Wqkv(h).reshape(1, -1, 3, self.num_heads * self.head_dim)
        q = self.rope(qkv[:, :, 0:1, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.rope(qkv[:, :, 1:2, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2))
        v = qkv[:, :, 2:3, :].reshape(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        bias = full_bias if self.is_global else slide_bias
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = y.transpose(1, 2).reshape(1, -1, self.num_heads * self.head_dim)
        x = x + self.Wo(y)
        mh = self.mlp_norm(x)
        x = x + self.mlp_wo(F.gelu(self.w_act(mh)) * self.w_gate(mh))
        return x


class _TraceableModernBertBackbone(nn.Module):
    def __init__(self, bb: nn.Module, max_seq_len: int) -> None:
        super().__init__()
        self.tok_embeddings = bb.tok_embeddings
        self.emb_norm = bb.emb_norm
        self.layers = nn.ModuleList([_TraceableModernBertLayer(l, max_seq_len) for l in bb.layers])
        self.final_norm = bb.final_norm

    def forward(self, ids: torch.Tensor, full_bias: torch.Tensor, slide_bias: torch.Tensor) -> torch.Tensor:
        h = self.emb_norm(self.tok_embeddings(ids))
        for layer in self.layers:
            h = layer(h, full_bias, slide_bias)
        return self.final_norm(h)


class _TraceableTextOrCaptionEncoder(nn.Module):
    def __init__(self, backbone_wrap: _TraceableModernBertBackbone, proj: nn.Module, out_norm: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone_wrap
        self.projector = proj.projector
        self.residual_norm = _TraceableRMSNorm(proj.residual_norm)
        self.residual_up = proj.residual_up
        self.residual_down = proj.residual_down
        self.out_norm = _TraceableRMSNorm(out_norm)

    def forward(self, ids: torch.Tensor, full_bias: torch.Tensor, slide_bias: torch.Tensor) -> torch.Tensor:
        h = self.backbone(ids, full_bias, slide_bias)
        p = self.projector(h) + self.residual_down(F.silu(self.residual_up(self.residual_norm(h))))
        return self.out_norm(p)


class _TraceableLatentBlock(nn.Module):
    def __init__(self, orig: nn.Module, max_patches: int) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.attention_norm = _TraceableRMSNorm(orig.attention_norm)
        att = orig.attention
        self.heads = int(att.heads)
        self.head_dim = int(att.head_dim)
        self.wq = att.wq
        self.wk = att.wk
        self.wv = att.wv
        self.wo = att.wo
        self.gate = att.gate
        self.q_norm = _TraceableRMSNorm(att.q_norm)
        self.k_norm = _TraceableRMSNorm(att.k_norm)
        self.rope = kr.RoPE(
            head_dim=self.head_dim,
            max_seq_len=max_patches,
            base=10000.0,
            interleaved=True,
            seq_dim=-2,
        )
        self.mlp_norm = _TraceableRMSNorm(orig.mlp_norm)
        self.w1 = orig.mlp.w1
        self.w2 = orig.mlp.w2
        self.w3 = orig.mlp.w3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attention_norm(x)
        q = self.rope(self.q_norm(self.wq(h).reshape(1, -1, self.heads, self.head_dim)).transpose(1, 2))
        k = self.rope(self.k_norm(self.wk(h).reshape(1, -1, self.heads, self.head_dim)).transpose(1, 2))
        v = self.wv(h).reshape(1, -1, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).reshape(1, -1, self.heads * self.head_dim) * torch.sigmoid(self.gate(h))
        x = x + self.wo(y)
        mh = self.mlp_norm(x)
        x = x + self.w2(F.silu(self.w1(mh)) * self.w3(mh))
        return x


class _TraceableLatentEncoder(nn.Module):
    def __init__(self, enc: nn.Module, out_norm: nn.Module, max_patches: int) -> None:
        super().__init__()
        self.in_proj = enc.in_proj
        self.blocks = nn.ModuleList([_TraceableLatentBlock(b, max_patches) for b in enc.blocks])
        self.out_norm = _TraceableRMSNorm(out_norm)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(patches)
        for blk in self.blocks:
            x = blk(x)
        return self.out_norm(x)


class _TraceableDurationBlock(nn.Module):
    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        self.norm = _TraceableRMSNorm(orig.norm)
        self.w1 = orig.mlp.w1
        self.w2 = orig.mlp.w2
        self.w3 = orig.mlp.w3
        self.modulation = orig.modulation
        self.voice_modulation = orig.voice_modulation
        self.style_modulation = orig.style_modulation

    def forward(
        self, x: torch.Tensor, spk_v: torch.Tensor, voice_v: torch.Tensor, style_v: torch.Tensor
    ) -> torch.Tensor:
        h = self.norm(x)
        mod = (
            self.modulation(F.silu(spk_v))
            + self.voice_modulation(F.silu(voice_v))
            + self.style_modulation(F.silu(style_v))
        )
        d = h.shape[-1]
        shift = mod[:, :d].reshape(1, 1, d)
        scale = mod[:, d : 2 * d].reshape(1, 1, d)
        gate = mod[:, 2 * d :].reshape(1, 1, d)
        h = h * (scale + 1.0) + shift
        return x + torch.tanh(gate) * self.w2(F.silu(self.w1(h)) * self.w3(h))


class _TraceableDurationStates(nn.Module):
    def __init__(self, dp: nn.Module) -> None:
        super().__init__()
        self.token_input_proj = dp.token_input_proj
        self.blocks = nn.ModuleList([_TraceableDurationBlock(b) for b in dp.token_blocks])
        self.token_out_norm = _TraceableRMSNorm(dp.token_out_norm)
        self.token_out_proj = dp.token_out_proj
        self.scope_rate_norm = _TraceableRMSNorm(dp.scope_rate_norm)
        self.scope_rate_out_proj = dp.scope_rate_out_proj
        self.unit_out_norm = _TraceableRMSNorm(dp.unit_out_norm)
        self.unit_out_proj = dp.unit_out_proj

    def forward(
        self,
        text_state: torch.Tensor,
        speaker_vec: torch.Tensor,
        voice_vec: torch.Tensor,
        style_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.token_input_proj(text_state)
        for blk in self.blocks:
            h = blk(h, speaker_vec, voice_vec, style_vec)
        tok_logits = self.token_out_proj(self.token_out_norm(h))
        scope_alpha = self.scope_rate_out_proj(self.scope_rate_norm(h))
        return tok_logits, scope_alpha, h


class _TraceableLowRankAdaLN(nn.Module):
    def __init__(self, orig: nn.Module, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(orig.eps)
        self.shift_down = orig.shift_down
        self.scale_down = orig.scale_down
        self.gate_down = orig.gate_down
        self.shift_up = orig.shift_up
        self.scale_up = orig.scale_up
        self.gate_up = orig.gate_up
        self.rms_norm = _UnitRMSNorm(self.dim, self.eps)

    def forward(self, x: torch.Tensor, cond_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = self.dim
        s0 = cond_embed[:, :, :d]
        sc0 = cond_embed[:, :, d : 2 * d]
        g0 = cond_embed[:, :, 2 * d :]
        shift = self.shift_up(self.shift_down(F.silu(s0))) + s0
        scale = self.scale_up(self.scale_down(F.silu(sc0))) + sc0
        gate = torch.tanh(self.gate_up(self.gate_down(F.silu(g0))) + g0)
        h = self.rms_norm(x)
        return h * (scale + 1.0) + shift, gate


class _TraceableDiTContextProj(nn.Module):
    """Pre-projects text/speaker/voice/style/prefix into `(12, 20, S_ctx, 64)` K and V tensors."""

    def __init__(self, model: IrodoriTTSv5, max_prefix_frames: int = 1600) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.num_layers = len(model.blocks)
        self.heads = int(model.cfg["num_heads"])
        self.half_heads = self.heads // 2
        self.head_dim = int(model.cfg["model_dim"]) // self.heads
        self.prefix_patch_size = int(model.cfg["prefix_patch_size"])
        self.attns = nn.ModuleList([b.attention for b in model.blocks])
        self.k_norms = nn.ModuleList([_TraceableRMSNorm(b.attention.k_norm) for b in model.blocks])

    def _apply_prefix_rope(self, x: torch.Tensor, prefix_cos: torch.Tensor, prefix_sin: torch.Tensor) -> torch.Tensor:
        # x: (1, half_heads, Sp, Dh); prefix_cos/sin: (1, 1, Sp, Dh/2, 1)
        xp = x.reshape(1, self.half_heads, -1, self.head_dim // 2, 2)
        a = xp[:, :, :, :, 0:1]
        b = xp[:, :, :, :, 1:2]
        out_a = a * prefix_cos - b * prefix_sin
        out_b = a * prefix_sin + b * prefix_cos
        return torch.cat([out_a, out_b], dim=-1).reshape(1, self.half_heads, -1, self.head_dim)

    def forward(
        self,
        text: torch.Tensor,
        speaker: torch.Tensor,
        voice: torch.Tensor,
        style: torch.Tensor,
        prefix: torch.Tensor,
        prefix_cos: torch.Tensor,
        prefix_sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ks, vs = [], []
        for i in range(self.num_layers):
            att = self.attns[i]
            kn = self.k_norms[i]
            h, dh = self.heads, self.head_dim
            k_t = kn(att.wk_text(text).reshape(1, -1, h, dh)).transpose(1, 2)
            v_t = att.wv_text(text).reshape(1, -1, h, dh).transpose(1, 2)
            k_sp = kn(att.wk_speaker(speaker).reshape(1, -1, h, dh)).transpose(1, 2)
            v_sp = att.wv_speaker(speaker).reshape(1, -1, h, dh).transpose(1, 2)
            k_vo = kn(att.wk_voice(voice).reshape(1, -1, h, dh)).transpose(1, 2)
            v_vo = att.wv_voice(voice).reshape(1, -1, h, dh).transpose(1, 2)
            k_st = kn(att.wk_style(style).reshape(1, -1, h, dh)).transpose(1, 2)
            v_st = att.wv_style(style).reshape(1, -1, h, dh).transpose(1, 2)

            k_pr_raw = kn(att.wk_latent(prefix).reshape(1, -1, h, dh)).transpose(1, 2)
            k_pr_a = self._apply_prefix_rope(k_pr_raw[:, : self.half_heads, :, :], prefix_cos, prefix_sin)
            k_pr_b = k_pr_raw[:, self.half_heads :, :, :]
            k_pr = torch.cat([k_pr_a, k_pr_b], dim=1)
            v_pr = att.wv_latent(prefix).reshape(1, -1, h, dh).transpose(1, 2)

            ks.append(torch.cat([k_t, k_sp, k_vo, k_st, k_pr], dim=2))
            vs.append(torch.cat([v_t, v_sp, v_vo, v_st, v_pr], dim=2))
        # kiri-runtime CompiledOp::MAX_IO is 8, so chunk 12-layer concat into 6 + 6 -> 2
        if len(ks) > 8:
            k_cat = torch.cat([torch.cat(ks[:6], dim=0), torch.cat(ks[6:], dim=0)], dim=0)
            v_cat = torch.cat([torch.cat(vs[:6], dim=0), torch.cat(vs[6:], dim=0)], dim=0)
            return k_cat, v_cat
        return torch.cat(ks, dim=0), torch.cat(vs, dim=0)


class _TraceableDiTBlock(nn.Module):
    def __init__(self, orig: nn.Module, dim: int, heads: int, max_frames: int) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.dim = int(dim)
        self.heads = int(heads)
        self.half_heads = self.heads // 2
        self.head_dim = self.dim // self.heads
        self.attention_adaln = _TraceableLowRankAdaLN(orig.attention_adaln, dim)
        self.mlp_adaln = _TraceableLowRankAdaLN(orig.mlp_adaln, dim)
        att = orig.attention
        self.wq = att.wq
        self.wk = att.wk
        self.wv = att.wv
        self.gate = att.gate
        self.wo = att.wo
        self.q_norm = _TraceableRMSNorm(att.q_norm)
        self.k_norm = _TraceableRMSNorm(att.k_norm)
        self.rope = kr.RoPE(
            head_dim=self.head_dim,
            max_seq_len=max_frames,
            base=10000.0,
            interleaved=True,
            seq_dim=-2,
        )
        self.w1 = orig.mlp.w1
        self.w2 = orig.mlp.w2
        self.w3 = orig.mlp.w3

    def forward(
        self,
        x: torch.Tensor,
        cond_embed: torch.Tensor,
        pos_offset: torch.Tensor,
        attn_bias: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
    ) -> torch.Tensor:
        h, attn_gate = self.attention_adaln(x, cond_embed)
        q_raw = self.q_norm(self.wq(h).reshape(1, -1, self.heads, self.head_dim)).transpose(1, 2)
        k_raw = self.k_norm(self.wk(h).reshape(1, -1, self.heads, self.head_dim)).transpose(1, 2)
        v_self = self.wv(h).reshape(1, -1, self.heads, self.head_dim).transpose(1, 2)

        # half_rotary: rotate first half of heads, pass second half unchanged
        q = torch.cat([self.rope(q_raw[:, : self.half_heads, :, :], pos_offset=pos_offset), q_raw[:, self.half_heads :, :, :]], dim=1)
        k_self = torch.cat([self.rope(k_raw[:, : self.half_heads, :, :], pos_offset=pos_offset), k_raw[:, self.half_heads :, :, :]], dim=1)

        k_all = torch.cat([k_self, k_ctx], dim=2)
        v_all = torch.cat([v_self, v_ctx], dim=2)
        y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_bias)
        y = y.transpose(1, 2).reshape(1, -1, self.dim) * torch.sigmoid(self.gate(h))
        x = x + attn_gate * self.wo(y)

        mh, mlp_gate = self.mlp_adaln(x, cond_embed)
        x = x + mlp_gate * self.w2(F.silu(self.w1(mh)) * self.w3(mh))
        return x


class _TraceableDiTVelocityStep(nn.Module):
    def __init__(self, model: IrodoriTTSv5, max_frames: int = 1600) -> None:
        super().__init__()
        dim = int(model.cfg["model_dim"])
        heads = int(model.cfg["num_heads"])
        self.cond_module = model.cond_module
        self.in_proj = model.in_proj
        self.blocks = nn.ModuleList([_TraceableDiTBlock(b, dim, heads, max_frames) for b in model.blocks])
        self.out_norm = _TraceableRMSNorm(model.out_norm)
        self.out_proj = model.out_proj

    def forward(
        self,
        x_t: torch.Tensor,
        t_emb: torch.Tensor,
        pos_offset: torch.Tensor,
        attn_bias: torch.Tensor,
        k_ctx_all: torch.Tensor,
        v_ctx_all: torch.Tensor,
    ) -> torch.Tensor:
        cond_embed = self.cond_module(t_emb).reshape(1, 1, -1)
        x = self.in_proj(x_t)
        for i, blk in enumerate(self.blocks):
            kc = k_ctx_all[i : i + 1, :, :, :]
            vc = v_ctx_all[i : i + 1, :, :, :]
            x = blk(x, cond_embed, pos_offset, attn_bias, kc, vc)
        return self.out_proj(self.out_norm(x))


class _TraceableDACVAEEncode(nn.Module):
    def __init__(self, dac: SemanticDACVAE) -> None:
        super().__init__()
        self.enc_in = dac.enc_in
        self.enc_stages = dac.enc_stages
        self.enc_out_act = dac.enc_out_act
        self.enc_out = dac.enc_out
        self.enc_mean_proj = dac.enc_mean_proj

    def forward(self, wav_padded: torch.Tensor) -> torch.Tensor:
        x = self.enc_in(wav_padded)
        for st in self.enc_stages:
            x = st(x)
        x = self.enc_out(self.enc_out_act(x))
        return self.enc_mean_proj(x).transpose(1, 2)


class _TraceableDACVAEDecode(nn.Module):
    def __init__(self, dac: SemanticDACVAE) -> None:
        super().__init__()
        self.dec_in_proj = dac.dec_in_proj
        self.dec_in = dac.dec_in
        self.dec_stages = dac.dec_stages
        self.dec_out_act = dac.dec_out_act
        self.dec_out = dac.dec_out

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        x = self.dec_in_proj(latent.transpose(1, 2))
        x = self.dec_in(x)
        for st in self.dec_stages:
            x = st(x)
        x = self.dec_out(self.dec_out_act(x))
        return torch.tanh(x)


# ---------------------------------------------------------------------------
# Unified Multi-Function Bundle Exporter & Verifier
# ---------------------------------------------------------------------------


def _prep_cpu_for_tracing(mod: nn.Module) -> nn.Module:
    mod = mod.to("cpu").eval()
    # Keep fused C++20 kernels enabled for 50x faster CPU tracing & verification!
    for m in mod.modules():
        if hasattr(m, "use_fused_kernels"):
            m.use_fused_kernels = True
    for p in mod.parameters():
        if p.is_floating_point() and p.dtype == torch.float16:
            p.data = p.data.float()
    return mod


def export_irodori_bundle(
    tts: IrodoriTTSv5,
    dac: SemanticDACVAE,
    out_dir: str | Path,
    *,
    tokenizer_json_path: Optional[str | Path] = None,
    max_text_len: int = 256,
    max_cap_len: int = 128,
    max_ref_patches: int = 256,
    max_frames: int = 600,
    max_dac_frames: int = 150,
    activation_dtype: str = "f32",
    preferred_backend: str = "cpu",
) -> Dict[str, Any]:
    """Export Irodori-TTS-v5 + Semantic-DACVAE into a single v2 `kiri_graph.json` + `model.safetensors` bundle."""
    kr = import_kiri_runtime()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tts = _prep_cpu_for_tracing(tts)
    dac = _prep_cpu_for_tracing(dac)

    # Shared Caption ModernBERT wrapper so `voice_encode` and `style_encode` deduplicate weights in safetensors!
    text_bb_w = _TraceableModernBertBackbone(tts.pretrained_text_backbone, max_text_len)
    cap_bb_w = _TraceableModernBertBackbone(tts.pretrained_caption_backbone, max_cap_len)

    fn_text = _TraceableTextOrCaptionEncoder(text_bb_w, tts.text_encoder, tts.text_norm).eval()
    fn_voice = _TraceableTextOrCaptionEncoder(cap_bb_w, tts.caption_encoder, tts.caption_norm).eval()
    fn_style = _TraceableTextOrCaptionEncoder(cap_bb_w, tts.style_encoder, tts.style_norm).eval()
    fn_spk = _TraceableLatentEncoder(tts.speaker_encoder, tts.speaker_norm, max_ref_patches).eval()
    fn_pre = _TraceableLatentEncoder(tts.prefix_encoder, tts.prefix_norm, max_ref_patches).eval()
    fn_dur = _TraceableDurationStates(tts.duration_predictor).eval()
    fn_ctx = _TraceableDiTContextProj(tts, max_prefix_frames=max_ref_patches * int(tts.cfg["prefix_patch_size"])).eval()
    fn_vel = _TraceableDiTVelocityStep(tts, max_frames=max_frames + max_ref_patches * 4).eval()
    fn_dac_enc = _TraceableDACVAEEncode(dac).eval()
    fn_dac_dec = _TraceableDACVAEDecode(dac).eval()

    # Example inputs (small shapes with full symbolic dynamic axes!)
    ex_t_ids = torch.tensor([[1, 10, 20, 30]], dtype=torch.long)
    ex_t_bias = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    ex_c_ids = torch.tensor([[1, 15, 25]], dtype=torch.long)
    ex_c_bias = torch.zeros((1, 1, 3, 3), dtype=torch.float32)

    ex_patch = torch.zeros((1, 4, int(tts.cfg["latent_dim"]) * int(tts.cfg["speaker_patch_size"])), dtype=torch.float32)
    ex_t_state = torch.zeros((1, 4, int(tts.cfg["text_dim"])), dtype=torch.float32)
    ex_spk_vec = torch.zeros((1, int(tts.cfg["speaker_dim"])), dtype=torch.float32)
    ex_cap_vec = torch.zeros((1, int(tts.cfg["caption_dim"])), dtype=torch.float32)

    ex_spk_state = torch.zeros((1, 5, int(tts.cfg["speaker_dim"])), dtype=torch.float32)
    ex_vo_state = torch.zeros((1, 3, int(tts.cfg["caption_dim"])), dtype=torch.float32)
    ex_st_state = torch.zeros((1, 3, int(tts.cfg["caption_dim"])), dtype=torch.float32)
    ex_pr_state = torch.zeros((1, 4, int(tts.cfg["prefix_dim"])), dtype=torch.float32)

    n_layers = len(tts.blocks)
    heads = int(tts.cfg["num_heads"])
    head_dim = int(tts.cfg["model_dim"]) // heads
    ex_pr_cos = torch.ones((1, 1, 4, head_dim // 2, 1), dtype=torch.float32)
    ex_pr_sin = torch.zeros((1, 1, 4, head_dim // 2, 1), dtype=torch.float32)

    ex_xt = torch.zeros((1, 8, int(tts.cfg["latent_dim"])), dtype=torch.float32)
    ex_temb = torch.zeros((1, int(tts.cfg["timestep_embed_dim"])), dtype=torch.float32)
    ex_pos = torch.tensor([0], dtype=torch.long)
    ex_k_ctx = torch.zeros((n_layers, heads, 19, head_dim), dtype=torch.float32)
    ex_v_ctx = torch.zeros((n_layers, heads, 19, head_dim), dtype=torch.float32)
    ex_dit_bias = torch.zeros((1, 1, 8, 8 + 19), dtype=torch.float32)

    ex_wav = torch.zeros((1, 1, dac.hop_length * 4), dtype=torch.float32)
    ex_lat = torch.zeros((1, 4, int(tts.cfg["latent_dim"])), dtype=torch.float32)

    max_ctx = max_text_len + max_ref_patches + 1 + max_cap_len * 2 + max_ref_patches

    functions = {
        "text_encode": {
            "model": fn_text,
            "example_inputs": (ex_t_ids, ex_t_bias, ex_t_bias),
            "input_names": ["text_ids", "full_bias", "slide_bias"],
            "output_names": ["text_state"],
            "dynamic_axes": {"text_ids": {1: "S"}, "full_bias": {2: "S", 3: "S"}, "slide_bias": {2: "S", 3: "S"}},
            "max_dims": {"S": max_text_len},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "voice_encode": {
            "model": fn_voice,
            "example_inputs": (ex_c_ids, ex_c_bias, ex_c_bias),
            "input_names": ["voice_ids", "full_bias", "slide_bias"],
            "output_names": ["voice_state"],
            "dynamic_axes": {"voice_ids": {1: "S"}, "full_bias": {2: "S", 3: "S"}, "slide_bias": {2: "S", 3: "S"}},
            "max_dims": {"S": max_cap_len},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "style_encode": {
            "model": fn_style,
            "example_inputs": (ex_c_ids, ex_c_bias, ex_c_bias),
            "input_names": ["style_ids", "full_bias", "slide_bias"],
            "output_names": ["style_state"],
            "dynamic_axes": {"style_ids": {1: "S"}, "full_bias": {2: "S", 3: "S"}, "slide_bias": {2: "S", 3: "S"}},
            "max_dims": {"S": max_cap_len},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "speaker_encode": {
            "model": fn_spk,
            "example_inputs": (ex_patch,),
            "input_names": ["ref_patches"],
            "output_names": ["speaker_state"],
            "dynamic_axes": {"ref_patches": {1: "P"}},
            "max_dims": {"P": max_ref_patches},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "prefix_encode": {
            "model": fn_pre,
            "example_inputs": (ex_patch,),
            "input_names": ["prefix_patches"],
            "output_names": ["prefix_state"],
            "dynamic_axes": {"prefix_patches": {1: "P"}},
            "max_dims": {"P": max_ref_patches},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "duration_states": {
            "model": fn_dur,
            "example_inputs": (ex_t_state, ex_spk_vec, ex_cap_vec, ex_cap_vec),
            "input_names": ["text_state", "speaker_vec", "voice_vec", "style_vec"],
            "output_names": ["token_logits", "scope_alpha", "unit_h"],
            "dynamic_axes": {"text_state": {1: "S"}},
            "max_dims": {"S": max_text_len},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "dit_project_context": {
            "model": fn_ctx,
            "example_inputs": (ex_t_state, ex_spk_state, ex_vo_state, ex_st_state, ex_pr_state, ex_pr_cos, ex_pr_sin),
            "input_names": ["text", "speaker", "voice", "style", "prefix", "prefix_cos", "prefix_sin"],
            "output_names": ["k_ctx", "v_ctx"],
            "dynamic_axes": {
                "text": {1: "St"},
                "speaker": {1: "Ss"},
                "voice": {1: "Sv"},
                "style": {1: "Sy"},
                "prefix": {1: "Sp"},
                "prefix_cos": {2: "Sp"},
                "prefix_sin": {2: "Sp"},
            },
            "max_dims": {
                "St": max_text_len,
                "Ss": max_ref_patches + 1,
                "Sv": max_cap_len,
                "Sy": max_cap_len,
                "Sp": max_ref_patches,
            },
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "dit_velocity_step": {
            "model": fn_vel,
            "example_inputs": (ex_xt, ex_temb, ex_pos, ex_dit_bias, ex_k_ctx, ex_v_ctx),
            "input_names": ["x_t", "t_emb", "pos_offset", "attn_bias", "k_ctx", "v_ctx"],
            "output_names": ["velocity"],
            "dynamic_axes": {
                "x_t": {1: "T"},
                "attn_bias": {2: "T", 3: "Ktot"},
                "k_ctx": {2: "Sctx"},
                "v_ctx": {2: "Sctx"},
            },
            "max_dims": {"T": max_frames, "Sctx": max_ctx, "Ktot": max_frames + max_ctx},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "dac_encode": {
            "model": fn_dac_enc,
            "example_inputs": (ex_wav,),
            "input_names": ["wav_padded"],
            "output_names": ["latent"],
            "dynamic_axes": {"wav_padded": {2: "L"}},
            "max_dims": {"L": int(dac.hop_length * max_dac_frames)},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
        "dac_decode": {
            "model": fn_dac_dec,
            "example_inputs": (ex_lat,),
            "input_names": ["latent"],
            "output_names": ["wav"],
            "dynamic_axes": {"latent": {1: "T"}},
            "max_dims": {"T": max_dac_frames},
            "activation_dtype": activation_dtype,
            "preferred_backend": preferred_backend,
        },
    }

    extra_files: Dict[str, bytes | str] = {}
    if tokenizer_json_path is not None:
        tp = Path(tokenizer_json_path)
        if tp.is_file():
            extra_files["tokenizer.json"] = tp.read_bytes()

    dp = tts.duration_predictor
    metadata = {
        "architecture": "irodori-tts-v5-small",
        "model_config": tts.cfg,
        "text_encoder_config": tts.text_encoder_cfg,
        "dacvae_config": dac.config_dict(),
        "null_speaker": dp.null_speaker.detach().cpu().float().tolist() if dp is not None else [],
        "scope_open_ids": dp.scope_open_ids.detach().cpu().tolist() if dp is not None else [],
        "scope_close_ids": dp.scope_close_ids.detach().cpu().tolist() if dp is not None else [],
    }
    if dp is not None:
        extra_files["bracket_codes.npy"] = dp.bracket_codes.detach().cpu().numpy().tobytes()

    res = kr.export_kiri_bundle(
        functions=functions,
        out_dir=out_path,
        name="irodori-tts-v5-small",
        default_function="dit_velocity_step",
        metadata=metadata,
        extra_files=extra_files or None,
    )
    return res


def _irodori_mode_to_cli(mode: str) -> str:
    m = str(mode).strip().lower()
    mapping = {
        "w4_g128": "4bit",
        "w4": "4bit",
        "w8": "8bit",
        "fp16": "fp16",
        "e8_1p0": "1bit",
        "e8_1p5": "1.5bit",
        "e8_2p0": "2bit",
        "e8_2p5": "2.5bit",
        "e8_3p0": "3bit",
        "auto": "auto",
    }
    return mapping.get(m, m)


_IRODORI_PROFILE_PRESETS: Dict[str, Dict[str, Any]] = {
    "near_lossless": {
        "text_emb": "4bit", "caption_emb": "4bit",
        "text_bb_mid": "3bit", "text_bb_bdry": "3bit",
        "cap": "2.5bit", "cap_bdry": "2.5bit",
        "speaker": "2.5bit", "prefix": "2.5bit", "dur": "3bit",
        "dit_attn": "3bit", "dit_mlp": "3bit", "dit_bdry": "3bit", "dit_adaln": "3bit",
        "dac_up": "3bit", "dac_conv": "3bit", "group_size": 64, "ecvq_lambda": 0.0,
    },
    "hero_opt": {
        "text_emb": "2bit", "caption_emb": "1.5bit",
        "text_bb_mid": "2.5bit", "text_bb_bdry": "2.5bit",
        "cap": "1.5bit", "cap_bdry": "2bit",
        "speaker": "1.5bit", "prefix": "1.5bit", "dur": "2bit",
        "dit_attn": "2.5bit", "dit_mlp": "2.5bit", "dit_bdry": "2.5bit", "dit_adaln": "2.5bit",
        "dac_up": "2.5bit", "dac_conv": "2.5bit", "group_size": 64, "ecvq_lambda": 0.0,
    },
    "champion": {
        "text_emb": "2bit", "caption_emb": "1.5bit",
        "text_bb_mid": "2bit", "text_bb_bdry": "2.5bit",
        "cap": "1.5bit", "cap_bdry": "2bit",
        "speaker": "1.5bit", "prefix": "1.5bit", "dur": "2bit",
        "dit_attn": "2.5bit", "dit_mlp": "2bit", "dit_bdry": "2.5bit", "dit_adaln": "2.5bit",
        "dac_up": "2.5bit", "dac_conv": "2.5bit", "group_size": 64, "ecvq_lambda": 0.015,
    },
    "hero": {
        "text_emb": "2bit", "caption_emb": "1.5bit",
        "text_bb_mid": "2.5bit", "text_bb_bdry": "2.5bit",
        "cap": "2bit", "cap_bdry": "2bit",
        "speaker": "2bit", "prefix": "2bit", "dur": "2.5bit",
        "dit_attn": "2.5bit", "dit_mlp": "2.5bit", "dit_bdry": "2.5bit", "dit_adaln": "2.5bit",
        "dac_up": "2.5bit", "dac_conv": "2.5bit", "group_size": 64, "ecvq_lambda": 0.0,
    },
    "compact": {
        "text_emb": "2bit", "caption_emb": "1.5bit",
        "text_bb_mid": "2bit", "text_bb_bdry": "2.5bit",
        "cap": "1.5bit", "cap_bdry": "2bit",
        "speaker": "1.5bit", "prefix": "1.5bit", "dur": "2bit",
        "dit_attn": "2bit", "dit_mlp": "2bit", "dit_bdry": "2.5bit", "dit_adaln": "2.5bit",
        "dac_up": "2.5bit", "dac_conv": "2.5bit", "group_size": 64, "ecvq_lambda": 0.0,
    },
    "ultra_tight": {
        "text_emb": "1.5bit", "caption_emb": "1.5bit",
        "text_bb_mid": "1.5bit", "text_bb_bdry": "2.5bit",
        "cap": "1.5bit", "cap_bdry": "2bit",
        "speaker": "1.5bit", "prefix": "1.5bit", "dur": "2bit",
        "dit_attn": "2bit", "dit_mlp": "1.5bit", "dit_bdry": "2.5bit", "dit_adaln": "2bit",
        "dac_up": "2bit", "dac_conv": "2.5bit", "group_size": 64, "ecvq_lambda": 0.0,
    },
}


def build_irodori_c_opt_pipeline(
    profile: str | Any = "champion",
    *,
    target: str = "auto",
    fp16: bool = True,
    fuse_siblings: bool = True,
    quant_effort: str = "balanced",
    scale_quant: str = "uint8_row",
    size_budget: Optional[str | float] = None,
    entropy_weight: Optional[float] = None,
    min_quant_params: int = 4096,
    group_size: int = 64,
    threads: Optional[int] = None,
    opt_level: str = "O3",
) -> Dict[str, Any]:
    """Build a C++23 `kiri-opt` pipeline & CLI arguments for Irodori-TTS-v5 + Semantic-DACVAE."""
    from kiri.optimizer import resolve_auto_target

    eff_target = resolve_auto_target(target)
    embed_rules = ""
    if isinstance(profile, str):
        pname = profile.strip().lower()
        if pname == "auto":
            base_precision = "auto"
            embed_precision = "2bit"
            ecvq = float(entropy_weight) if entropy_weight is not None else 0.0
            rules = ""
        else:
            if pname not in _IRODORI_PROFILE_PRESETS:
                raise ValueError(f"Unknown Irodori profile {profile!r}; choices: {sorted(_IRODORI_PROFILE_PRESETS) + ['auto']}")
            pr = _IRODORI_PROFILE_PRESETS[pname]
            base_precision = pr["dit_attn"]
            embed_precision = pr["text_emb"]
            ecvq = float(entropy_weight) if entropy_weight is not None else float(pr["ecvq_lambda"])
            group_size = int(pr.get("group_size", group_size))
            embed_rules = f"*voice_encode*:{pr['caption_emb']}|*style_encode*:{pr['caption_emb']}"
            rules = "|".join([
                f"*text_encode*layers.*:{pr['text_bb_mid']}",
                f"*text_encode*layers.0.*:{pr['text_bb_bdry']}",
                f"*text_encode*layers.24.*:{pr['text_bb_bdry']}",
                f"*voice_encode*:{pr['cap']}",
                f"*voice_encode*layers.0.*:{pr['cap_bdry']}",
                f"*voice_encode*layers.24.*:{pr['cap_bdry']}",
                f"*style_encode*:{pr['cap']}",
                f"*speaker_encode*:{pr['speaker']}",
                f"*prefix_encode*:{pr['prefix']}",
                f"*duration_states*:{pr['dur']}",
                f"*dit_velocity_step*w1*:{pr['dit_mlp']}",
                f"*dit_velocity_step*w2*:{pr['dit_mlp']}",
                f"*dit_velocity_step*w3*:{pr['dit_mlp']}",
                f"*dit_velocity_step*blocks.0.*:{pr['dit_bdry']}",
                f"*dit_velocity_step*blocks.11.*:{pr['dit_bdry']}",
                f"*dit_velocity_step*adaln*:{pr['dit_adaln']}",
                f"*dac_decode*:{pr['dac_up']}",
                f"*dac_encode*:{pr['dac_conv']}",
            ])
    else:
        pobj = profile
        base_precision = _irodori_mode_to_cli(pobj.dit_attn_mode)
        embed_precision = _irodori_mode_to_cli(pobj.text_emb_mode)
        cap_emb = _irodori_mode_to_cli(pobj.caption_emb_mode)
        ecvq = float(entropy_weight) if entropy_weight is not None else float(getattr(pobj, "ecvq_lambda", 0.0))
        group_size = int(getattr(pobj, "group_size", group_size))
        embed_rules = f"*voice_encode*:{cap_emb}|*style_encode*:{cap_emb}"
        rules = "|".join([
            f"*text_encode*layers.*:{_irodori_mode_to_cli(pobj.text_bb_mid_mode)}",
            f"*text_encode*layers.0.*:{_irodori_mode_to_cli(pobj.text_bb_bdry_mode)}",
            f"*text_encode*layers.24.*:{_irodori_mode_to_cli(pobj.text_bb_bdry_mode)}",
            f"*voice_encode*:{_irodori_mode_to_cli(pobj.caption_bb_mid_mode)}",
            f"*voice_encode*layers.0.*:{_irodori_mode_to_cli(pobj.caption_bb_bdry_mode)}",
            f"*voice_encode*layers.24.*:{_irodori_mode_to_cli(pobj.caption_bb_bdry_mode)}",
            f"*style_encode*:{_irodori_mode_to_cli(pobj.caption_bb_mid_mode)}",
            f"*speaker_encode*:{_irodori_mode_to_cli(pobj.speaker_mode)}",
            f"*prefix_encode*:{_irodori_mode_to_cli(pobj.prefix_mode)}",
            f"*duration_states*:{_irodori_mode_to_cli(pobj.duration_mode)}",
            f"*dit_velocity_step*w1*:{_irodori_mode_to_cli(pobj.dit_mlp_mode)}",
            f"*dit_velocity_step*w2*:{_irodori_mode_to_cli(pobj.dit_mlp_mode)}",
            f"*dit_velocity_step*w3*:{_irodori_mode_to_cli(pobj.dit_mlp_mode)}",
            f"*dit_velocity_step*blocks.0.*:{_irodori_mode_to_cli(pobj.dit_bdry_mode)}",
            f"*dit_velocity_step*blocks.11.*:{_irodori_mode_to_cli(pobj.dit_bdry_mode)}",
            f"*dit_velocity_step*adaln*:{_irodori_mode_to_cli(pobj.dit_adaln_mode)}",
            f"*dac_decode*:{_irodori_mode_to_cli(pobj.dac_up_mode)}",
            f"*dac_encode*:{_irodori_mode_to_cli(pobj.dac_conv_mode)}",
        ])

    prefix: List[str] = ["dce", "identity-elim", "cse", "algebraic-simplify"]
    if fuse_siblings:
        fopts = ["force=1"]
        if rules:
            fopts.append(f"rules={rules}")
        prefix.append(f"horizontal-linear-fuse<{';'.join(fopts)}>")

    eopts = [
        f"mode={embed_precision}",
        f"group_size={group_size}",
        f"min_elements={min_quant_params}",
        f"effort={quant_effort}",
        f"scale_quant={scale_quant}",
    ]
    if embed_rules:
        eopts.append(f"rules={embed_rules}")
    if threads and threads > 0:
        eopts.append(f"threads={int(threads)}")
    prefix.append(f"graph-quantize-embed<{';'.join(eopts)}>")

    qopts = [
        f"mode={base_precision}",
        f"group_size={group_size}",
        f"min_elements={min_quant_params}",
        f"effort={quant_effort}",
        f"scale_quant={scale_quant}",
        "shared_fwht=1",
    ]
    if ecvq > 0.0:
        qopts.append(f"ecvq_lambda={ecvq}")
    if rules:
        qopts.append(f"rules={rules}")
    if size_budget is not None:
        sb = str(size_budget).strip().lower()
        try:
            fv = float(sb)
            if 0.0 < fv <= 1.0:
                qopts.append(f"budget_ratio={fv}")
            else:
                qopts.append(f"budget_bytes={fv}")
        except ValueError:
            if sb.endswith("gb"):
                qopts.append(f"budget_bytes={float(sb[:-2]) * 1e9}")
            elif sb.endswith("mb"):
                qopts.append(f"budget_bytes={float(sb[:-2]) * 1e6}")
    if threads and threads > 0:
        qopts.append(f"threads={int(threads)}")
    prefix.append(f"graph-quantize<{';'.join(qopts)}>")

    if fp16:
        prefix.append("graph-mixed-precision<keep_io_f32=1>")

    pipeline = ",".join(prefix) + "," + opt_level
    cli_args = [
        "--target", eff_target,
        "--precision", base_precision,
        "--embed-precision", embed_precision,
        "--group-size", str(group_size),
        "--min-quant-params", str(min_quant_params),
        "--quant-effort", str(quant_effort),
        "--scale-quant", str(scale_quant),
    ]
    if embed_rules:
        cli_args += ["--embed-rules", embed_rules]
    if ecvq > 0.0:
        cli_args += ["--entropy-weight", str(ecvq)]
    if size_budget is not None:
        cli_args += ["--size-budget", str(size_budget)]
    if rules:
        cli_args += ["--layer-rules", rules]
    if fuse_siblings:
        cli_args.append("--fuse-siblings")
    if fp16:
        cli_args.append("--fp16")
    if threads and threads > 0:
        cli_args += ["--threads", str(int(threads))]

    return {
        "target": eff_target,
        "precision": base_precision,
        "embed_precision": embed_precision,
        "layer_rules": rules,
        "embed_rules": embed_rules,
        "scale_quant": scale_quant,
        "pipeline": pipeline,
        "cli_args": cli_args,
    }


@torch.no_grad()
def verify_irodori_bundle(
    tts: IrodoriTTSv5,
    dac: SemanticDACVAE,
    bundle_dir: str | Path,
    *,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Verify ALL 10 exported functions in C++20 `kiri_runtime.BundleSession` against PyTorch."""
    kr = import_kiri_runtime()
    tts = _prep_cpu_for_tracing(tts)
    dac = _prep_cpu_for_tracing(dac)

    torch.manual_seed(123)
    vocab_sz = int(tts.pretrained_text_backbone.tok_embeddings.num_embeddings)
    t_ids = torch.tensor([[1, 100, 200, 300, 102400, 400]], dtype=torch.long) % vocab_sz
    t_mask = torch.ones_like(t_ids, dtype=torch.bool)
    t_bias = torch.zeros((1, 1, 6, 6), dtype=torch.float32)

    cap_vocab_sz = int(tts.pretrained_caption_backbone.tok_embeddings.num_embeddings)
    c_ids = torch.tensor([[1, 50, 60, 70]], dtype=torch.long) % cap_vocab_sz
    c_mask = torch.ones_like(c_ids, dtype=torch.bool)
    c_bias = torch.zeros((1, 1, 4, 4), dtype=torch.float32)

    ref_patches = torch.randn((1, 6, 128), dtype=torch.float32) * 0.2
    pre_patches = torch.randn((1, 4, 128), dtype=torch.float32) * 0.2
    wav_in = torch.randn((1, 1, dac.hop_length * 3), dtype=torch.float32) * 0.1
    lat_in = torch.randn((1, 5, 32), dtype=torch.float32) * 0.2

    # PyTorch reference outputs
    ref_text = tts.encode_text(t_ids, t_mask)
    ref_voice = tts.encode_voice_caption(c_ids, c_mask)
    ref_style = tts.encode_style_caption(c_ids, c_mask)
    ref_spk = tts.speaker_norm(tts.speaker_encoder(ref_patches, torch.ones((1, 6), dtype=torch.bool)))
    ref_pre = tts.prefix_norm(tts.prefix_encoder(pre_patches, torch.ones((1, 4), dtype=torch.bool)))

    spk_v = ref_spk[:, 0]
    vo_v = ref_voice.mean(dim=1)
    st_v = ref_style.mean(dim=1)
    ref_dur_h = tts.duration_predictor.token_states(
        ref_text, ref_spk, torch.tensor([True]), vo_v, st_v
    )
    ref_tok_logits = tts.duration_predictor.token_out_proj(tts.duration_predictor.token_out_norm(ref_dur_h))

    from kiri_recipes.irodori.model import Conditions, get_timestep_embedding
    pre_pos = torch.arange(4, dtype=torch.long).unsqueeze(0) * 4
    cond = Conditions(
        text=ref_text, text_mask=t_mask,
        speaker=ref_spk, speaker_mask=torch.ones((1, 6), dtype=torch.bool),
        voice=ref_voice, voice_mask=c_mask,
        style=ref_style, style_mask=c_mask,
        prefix=ref_pre, prefix_mask=torch.ones((1, 4), dtype=torch.bool),
        prefix_positions=pre_pos, target_start=torch.tensor([16], dtype=torch.long),
    )
    x_t = torch.randn((1, 6, 32), dtype=torch.float32) * 0.5
    t = torch.tensor([0.65], dtype=torch.float32)
    t_emb = get_timestep_embedding(t, int(tts.cfg["timestep_embed_dim"]))
    ref_vel = tts.velocity(x_t, t, cond, torch.ones((1, 6), dtype=torch.bool))

    ref_dac_z = dac.encode(wav_in)
    ref_dac_y = dac.decode(lat_in)

    report: Dict[str, Any] = {}
    with kr.BundleSession.load(Path(bundle_dir) / "kiri_graph.json", device=device) as sess:
        def _chk(name: str, got: np.ndarray, ref: torch.Tensor) -> None:
            r = ref.detach().cpu().numpy()
            abs_e = float(np.max(np.abs(got - r)))
            rel_e = float(np.linalg.norm(got - r) / (np.linalg.norm(r) + 1e-9))
            report[name] = {"max_abs_err": round(abs_e, 6), "rel_l2": round(rel_e, 6)}

        got_text = sess.call("text_encode", {"text_ids": t_ids.numpy(), "full_bias": t_bias.numpy(), "slide_bias": t_bias.numpy()})["text_state"]
        _chk("text_encode", got_text, ref_text)

        got_voice = sess.call("voice_encode", {"voice_ids": c_ids.numpy(), "full_bias": c_bias.numpy(), "slide_bias": c_bias.numpy()})["voice_state"]
        _chk("voice_encode", got_voice, ref_voice)

        got_style = sess.call("style_encode", {"style_ids": c_ids.numpy(), "full_bias": c_bias.numpy(), "slide_bias": c_bias.numpy()})["style_state"]
        _chk("style_encode", got_style, ref_style)

        got_spk = sess.call("speaker_encode", {"ref_patches": ref_patches.numpy()})["speaker_state"]
        _chk("speaker_encode", got_spk, ref_spk)

        got_pre = sess.call("prefix_encode", {"prefix_patches": pre_patches.numpy()})["prefix_state"]
        _chk("prefix_encode", got_pre, ref_pre)

        got_dur = sess.call("duration_states", {
            "text_state": ref_text.numpy(), "speaker_vec": spk_v.numpy(),
            "voice_vec": vo_v.numpy(), "style_vec": st_v.numpy(),
        })
        _chk("duration_states", got_dur["token_logits"], ref_tok_logits)

        dh = int(tts.cfg["model_dim"]) // int(tts.cfg["num_heads"])
        inv = 10000.0 ** (-torch.arange(0, dh, 2, dtype=torch.float32) / float(dh))
        ang = pre_pos[0].float()[:, None] * inv[None, :]
        pr_cos = ang.cos().view(1, 1, 4, dh // 2, 1).numpy()
        pr_sin = ang.sin().view(1, 1, 4, dh // 2, 1).numpy()
        got_ctx = sess.call("dit_project_context", {
            "text": ref_text.numpy(), "speaker": ref_spk.numpy(),
            "voice": ref_voice.numpy(), "style": ref_style.numpy(), "prefix": ref_pre.numpy(),
            "prefix_cos": pr_cos, "prefix_sin": pr_sin,
        })
        k_ctx, v_ctx = got_ctx["k_ctx"], got_ctx["v_ctx"]
        s_ctx = k_ctx.shape[2]
        dit_bias = np.zeros((1, 1, 6, 6 + s_ctx), dtype=np.float32)
        got_vel = sess.call("dit_velocity_step", {
            "x_t": x_t.numpy(), "t_emb": t_emb.numpy(),
            "pos_offset": np.array([16], dtype=np.int64),
            "attn_bias": dit_bias, "k_ctx": k_ctx, "v_ctx": v_ctx,
        })["velocity"]
        _chk("dit_velocity_step", got_vel, ref_vel)

        got_z = sess.call("dac_encode", {"wav_padded": wav_in.numpy()})["latent"]
        _chk("dac_encode", got_z, ref_dac_z)

        got_y = sess.call("dac_decode", {"latent": lat_in.numpy()})["wav"]
        _chk("dac_decode", got_y, ref_dac_y)

        stats = sess.arena_stats()
        report["arena_stats"] = stats

    return report
