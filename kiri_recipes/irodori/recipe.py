#!/usr/bin/env python3
"""Optimize Aratako/Irodori-TTS-v5-Small (1.19B) + Semantic-DACVAE (107M) with KIRI.

Compresses EVERY component end-to-end (RF-DiT + Text ModernBERT + Caption ModernBERT +
Speaker Encoder + Prefix Encoder + Duration Predictor + Semantic-DACVAE) while preserving
ALL 5 v5 features (Voice Design, Voice Cloning, Style Control, Tag Control, Continuation)
and FP32-grade synthesis accuracy via:
  1. Zero-loss dead watermark branch pruning in DACVAE (-14.74M / -59 MB FP32, 0.0 err)
  2. Algebraically exact ConvTranspose1d / large Conv1d -> nn.Linear reparameterization
     (96.9% of DACVAE active params become native KIRI E8 linear ops, max err < 5e-6)
  3. Disjoint multi-domain calibration Gram collection across all 5 conditions + tags
  4. Fused CUDA Block-Wise Reverse-Cholesky E8 OBQ + sign-FWHT + uint8_row scales
     (including tail-padded non-multiple-of-8 dims like Speaker/Prefix w2 `1996 -> 768`!)
  5. Validation-Guarded Cascaded Frozen-Code Polish (monotonic rollback: NEVER degrades Zero-SGD!)
  6. Safe FP16 packing of remaining tiny unquantized conv/linear weights

Run:
    python3 kiri_recipes/optimize_irodori_tts.py --profile hero --profile compact --profile ultra_tight --out /dev/shm/irodori_out
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from kiri.polish import enable_qat_ste, finalize_qat_ste
from kiri.quant import QuantSpec, QuantizedEmbedding, QuantizedLinear, pack_int4, quantize_groupwise_rtn, reverse_cholesky_obq
from kiri.seed_vq import SeedVQLinear, SeedVQSpec, encode_seed_vq_block_obq
from kiri.sites import get_module_by_path, set_module_by_path
try:
    from kiri_runtime.layers.cross_residual import CrossResidualEmbedding, CrossResidualLinear
except ImportError:
    CrossResidualEmbedding = None  # type: ignore[assignment,misc]
    CrossResidualLinear = None  # type: ignore[assignment,misc]
from kiri_recipes.chibi.asr import load_chibi_asr
from kiri_recipes.irodori.dacvae import SemanticDACVAE, load_semantic_dacvae
try:
    from kiri_recipes.irodori.eval import (
        IrodoriTokenizer,
        build_eval_suite,
        evaluate_full,
        load_audio_48k,
    )
except ImportError:
    IrodoriTokenizer = None  # type: ignore[assignment]
    build_eval_suite = None  # type: ignore[assignment]
    evaluate_full = None  # type: ignore[assignment]
    load_audio_48k = None  # type: ignore[assignment]
from kiri_recipes.irodori.model import IrodoriTTSv5, load_irodori_v5
from kiri_recipes.irodori.seed_vq_emb import SeedVQEmbedding


# ---------------------------------------------------------------------------
# Profile Definitions (Calibrated from Component-Wise Frontier Scan!)
# ---------------------------------------------------------------------------


@dataclass
class IrodoriProfile:
    name: str
    description: str
    # Embedding quantization: "w4_g128" | "e8_2p0" | "e8_1p5" | "e8_1p0"
    text_emb_mode: str = "e8_2p0"
    caption_emb_mode: str = "e8_1p5"
    # ModernBERT layers (25 layers each)
    text_bb_mid_mode: str = "e8_2p5"
    text_bb_bdry_mode: str = "e8_2p5"
    caption_bb_mid_mode: str = "e8_2p0"
    caption_bb_bdry_mode: str = "e8_2p0"
    # Optional depth pruning (drop lowest-sensitivity ModernBERT layers)
    text_bb_drop_layers: Tuple[int, ...] = ()
    caption_bb_drop_layers: Tuple[int, ...] = ()
    # Speaker & Prefix LatentEncoders (8 layers each)
    speaker_mode: str = "e8_2p0"
    prefix_mode: str = "e8_2p0"
    # Duration predictor & projectors & cond_module
    duration_mode: str = "e8_2p5"
    proj_mode: str = "e8_2p5"
    # RF-DiT 12 blocks
    dit_attn_mode: str = "e8_2p5"
    dit_ctx_mode: str = ""
    dit_mlp_mode: str = "e8_2p5"
    dit_bdry_mode: str = "e8_2p5"
    dit_adaln_mode: str = "e8_2p5"
    # Semantic-DACVAE active Linear layers (89.74M / 92.64M)
    dac_up_mode: str = "e8_2p5"
    dac_conv_mode: str = "e8_2p5"
    # Quantization knobs
    group_size: int = 64
    fwht_block_size: int = 128
    scale_quant: str = "uint8_row"
    ecvq_lambda: float = 0.0
    # Clarity / next-gen optimization knobs
    caption_cross_residual: bool = False
    dac_dec_keep_fp_last_stage: bool = False
    use_hf_perceptual_polish: bool = False
    # Validation-guarded Polish steps (with grad_accum=4, monotonic rollback)
    polish_dac_enc_steps: int = 120
    polish_dac_dec_steps: int = 160
    polish_text_steps: int = 240
    polish_caption_steps: int = 200
    polish_latent_enc_steps: int = 160
    polish_dur_steps: int = 160
    polish_dit_steps: int = 400


PROFILES: Dict[str, IrodoriProfile] = {
    "near_lossless": IrodoriProfile(
        name="near_lossless",
        description="Near-Lossless (~485 MB phys, 10.7x vs FP32): W4 Emb + E8 3.0 DiT/Text/DACVAE + E8 2.5 Cap/Spk/Pre",
        text_emb_mode="w4_g128",
        caption_emb_mode="w4_g128",
        text_bb_mid_mode="e8_3p0",
        text_bb_bdry_mode="e8_3p0",
        caption_bb_mid_mode="e8_2p5",
        caption_bb_bdry_mode="e8_2p5",
        speaker_mode="e8_2p5",
        prefix_mode="e8_2p5",
        duration_mode="e8_3p0",
        proj_mode="e8_3p0",
        dit_attn_mode="e8_3p0",
        dit_mlp_mode="e8_3p0",
        dit_bdry_mode="e8_3p0",
        dit_adaln_mode="e8_3p0",
        dac_up_mode="e8_3p0",
        dac_conv_mode="e8_3p0",
    ),
    "hero_opt": IrodoriProfile(
        name="hero_opt",
        description="Lossless Optimal Champion (~374 MB phys, 13.8x vs FP32): Full E8 2.5 Text/DiT/DACVAE (beats FP32 CER) + E8 1.5/2.0 Cap/Spk/Pre/Dur + E8 2.0/1.5 Emb",
        text_emb_mode="e8_2p0",
        caption_emb_mode="e8_1p5",
        text_bb_mid_mode="e8_2p5",
        text_bb_bdry_mode="e8_2p5",
        caption_bb_mid_mode="e8_1p5",
        caption_bb_bdry_mode="e8_2p0",
        speaker_mode="e8_1p5",
        prefix_mode="e8_1p5",
        duration_mode="e8_2p0",
        proj_mode="e8_2p5",
        dit_attn_mode="e8_2p5",
        dit_mlp_mode="e8_2p5",
        dit_bdry_mode="e8_2p5",
        dit_adaln_mode="e8_2p5",
        dac_up_mode="e8_2p5",
        dac_conv_mode="e8_2p5",
        ecvq_lambda=0.0,
    ),
    "champion": IrodoriProfile(
        name="champion",
        description="Golden Lossless Champion (~357 MB phys / ~320 MB LZMA, 14.5x-16x vs FP32): E8 2.0/1.5 Emb + E8 2.5 DiT-Attn/Bdry + E8 2.0 DiT-MidMLP + E8 2.5/2.0 Text + E8 1.5/2.0 Cap/Spk/Pre + E8 2.5 DACVAE + ECVQ",
        text_emb_mode="e8_2p0",
        caption_emb_mode="e8_1p5",
        text_bb_mid_mode="e8_2p0",
        text_bb_bdry_mode="e8_2p5",
        caption_bb_mid_mode="e8_1p5",
        caption_bb_bdry_mode="e8_2p0",
        speaker_mode="e8_1p5",
        prefix_mode="e8_1p5",
        duration_mode="e8_2p0",
        proj_mode="e8_2p5",
        dit_attn_mode="e8_2p5",
        dit_mlp_mode="e8_2p0",
        dit_bdry_mode="e8_2p5",
        dit_adaln_mode="e8_2p5",
        dac_up_mode="e8_2p5",
        dac_conv_mode="e8_2p5",
        ecvq_lambda=0.015,
        polish_text_steps=300,
        polish_dit_steps=500,
    ),
    "hero": IrodoriProfile(
        name="hero",
        description="Sweet-Spot Hero (~388 MB phys, 13.3x vs FP32): E8 2.0/1.5 Emb + E8 2.5 DiT/Text/DACVAE + E8 2.0 Cap/Spk/Pre",
        text_emb_mode="e8_2p0",
        caption_emb_mode="e8_1p5",
        text_bb_mid_mode="e8_2p5",
        text_bb_bdry_mode="e8_2p5",
        caption_bb_mid_mode="e8_2p0",
        caption_bb_bdry_mode="e8_2p0",
        speaker_mode="e8_2p0",
        prefix_mode="e8_2p0",
        duration_mode="e8_2p5",
        proj_mode="e8_2p5",
        dit_attn_mode="e8_2p5",
        dit_mlp_mode="e8_2p5",
        dit_bdry_mode="e8_2p5",
        dit_adaln_mode="e8_2p5",
        dac_up_mode="e8_2p5",
        dac_conv_mode="e8_2p5",
    ),
    "compact": IrodoriProfile(
        name="compact",
        description="Compact Lossless (~328 MB phys, 15.8x vs FP32): E8 2.0/1.5 Emb + Mixed E8 2.0/2.5 DiT & Text + E8 1.5/2.0 Cap/Spk/Pre + E8 2.5 DACVAE",
        text_emb_mode="e8_2p0",
        caption_emb_mode="e8_1p5",
        text_bb_mid_mode="e8_2p0",
        text_bb_bdry_mode="e8_2p5",
        caption_bb_mid_mode="e8_1p5",
        caption_bb_bdry_mode="e8_2p0",
        speaker_mode="e8_1p5",
        prefix_mode="e8_1p5",
        duration_mode="e8_2p0",
        proj_mode="e8_2p5",
        dit_attn_mode="e8_2p0",
        dit_mlp_mode="e8_2p0",
        dit_bdry_mode="e8_2p5",
        dit_adaln_mode="e8_2p5",
        dac_up_mode="e8_2p5",
        dac_conv_mode="e8_2p5",
        polish_dit_steps=500,
    ),
    "clarity": IrodoriProfile(
        name="clarity",
        description="High-Clarity <=414 MB: Cross-Tower Residual Caption (1.5b bdry) + uint8_row + W4-G64 DiT Core & DACVAE Up + E8 3.0b Context + Tuned HF-Jacobian DiT Polish",
        text_emb_mode="e8_2p0",
        caption_emb_mode="e8_1p0",
        text_bb_mid_mode="e8_2p5",
        text_bb_bdry_mode="e8_2p5",
        caption_bb_mid_mode="e8_1p0",
        caption_bb_bdry_mode="e8_1p5",
        speaker_mode="e8_2p5",
        prefix_mode="e8_1p0",
        duration_mode="e8_2p0",
        proj_mode="w4_g64",
        dit_attn_mode="w4_g64",
        dit_ctx_mode="e8_3p0",
        dit_mlp_mode="e8_2p5",
        dit_bdry_mode="w4_g64",
        dit_adaln_mode="w4_g64",
        dac_up_mode="w4_g64",
        dac_conv_mode="e8_2p5",
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        ecvq_lambda=0.0,
        caption_cross_residual=True,
        dac_dec_keep_fp_last_stage=True,
        use_hf_perceptual_polish=True,
        polish_dac_enc_steps=160,
        polish_dac_dec_steps=260,
        polish_text_steps=260,
        polish_caption_steps=280,
        polish_latent_enc_steps=180,
        polish_dur_steps=160,
        polish_dit_steps=360,
    ),
    "ultra_tight": IrodoriProfile(
        name="ultra_tight",
        description="Ultra-Tight (~278 MB phys, 18.6x vs FP32): E8 1.5 Emb + E8 2.0/1.5 Text/Cap + E8 2.0/1.5 DiT + E8 2.0/2.5 DACVAE + Cascaded Polish",
        text_emb_mode="e8_1p5",
        caption_emb_mode="e8_1p5",
        text_bb_mid_mode="e8_1p5",
        text_bb_bdry_mode="e8_2p5",
        caption_bb_mid_mode="e8_1p5",
        caption_bb_bdry_mode="e8_2p0",
        speaker_mode="e8_1p5",
        prefix_mode="e8_1p5",
        duration_mode="e8_2p0",
        proj_mode="e8_2p0",
        dit_attn_mode="e8_2p0",
        dit_mlp_mode="e8_1p5",
        dit_bdry_mode="e8_2p5",
        dit_adaln_mode="e8_2p0",
        dac_up_mode="e8_2p0",
        dac_conv_mode="e8_2p5",
        polish_text_steps=320,
        polish_caption_steps=280,
        polish_dit_steps=600,
    ),
}

_MODE_TO_BPB = {
    "e8_1p0": 8,
    "e8_1p5": 12,
    "e8_2p0": 16,
    "e8_2p5": 20,
    "e8_3p0": 24,
}


# ---------------------------------------------------------------------------
# Calibration Data Builder (Strictly Disjoint Head Splits from /bench)
# ---------------------------------------------------------------------------

_VOICE_CAPTIONS = [
    "温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。",
    "明るく透き通った少し高めの声質を持つ若い女性の声。",
    "落ち着いた中音域で、信頼感のある男性ナレーターの声。",
    "柔らかく優しい響きを持つ大人の女性の声。",
    "力強く太めで、張りのある男性の声。",
    "少しハスキーで落ち着いた雰囲気の女性の声。",
    "明瞭で聴き取りやすいニュースアナウンサー風の女性の声。",
    "親しみやすく軽やかな若い男性の声。",
    "穏やかで深みのある高齢の男性の声。",
    "可愛らしく弾むような高い声の少女。",
    "A young woman with a bright, clear, slightly high-pitched voice.",
    "An adult man with a warm, deep, resonant baritone voice.",
    "A calm middle-aged female narrator with clean diction.",
    "A gentle, soft-spoken young male voice with subtle breathiness.",
    "An energetic young female speaker with crisp articulation.",
    "A mature man with a firm, authoritative lower register.",
    "A cheerful woman speaking with a light, melodic timbre.",
    "A quiet, slightly husky voice with intimate presence.",
]

_STYLE_CAPTIONS = [
    "落ち着いた丁寧な話し方。一定のペースで、明瞭に語る。",
    "明るく元気な話し方。テンポはやや速めで、はきはきと発音する。",
    "優しく穏やかな口調で、ゆっくりと安心感を与えて話す。",
    "真剣で力強い語り口。重要な言葉を強調して話す。",
    "少し恥ずかしそうに、ためらいがちに小さく話す。",
    "楽しそうに笑いを含ませながら、軽快なテンポで話す。",
    "静かで落ち着いた朗読調。間を取りながら丁寧に語る。",
    "急いでいるように早口で、感情を込めて話す。",
    "Cheerful and energetic, speaking briskly with crisp articulation.",
    "Calm, measured, and polite delivery at a steady pace.",
    "Warm and reassuring tone with gentle pacing.",
    "Stern and commanding delivery with strong emphasis.",
    "Soft, hesitant, and intimate speaking style.",
    "Playful and amused tone with natural conversational rhythm.",
    "Formal news-reading style, neutral and highly intelligible.",
    "Expressive storytelling style with dynamic intonation.",
]

_FREEFORM_TAGS = [
    "[calm, matter-of-fact]",
    "[gentle, reassuring]",
    "[pause]",
    "[soft breathy giggle]",
    "[soft inhale]",
    "[hesitant, shy]",
    "[stern, commanding]",
    "[amused]",
    "[relaxed, conversational]",
    "[audible inhalation]",
    "[warm, reassuring]",
    "[calm narration]",
    "[soft breathy chuckle]",
    "[excited]",
]

_SCOPED_TAGS = ["whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful"]


def _augment_with_tags(text: str, rng: random.Random) -> str:
    p = rng.random()
    if p < 0.35:
        return text
    out = text
    if rng.random() < 0.65:
        out = rng.choice(_FREEFORM_TAGS) + out
    if rng.random() < 0.60 and len(out) >= 8:
        tag = rng.choice(_SCOPED_TAGS)
        a = rng.randint(0, max(0, len(out) // 3))
        b = rng.randint(min(len(out), a + 3), len(out))
        out = f"{out[:a]}<{tag}>{out[a:b]}</{tag}>{out[b:]}"
    if rng.random() < 0.3 and "。" in out[:-1]:
        idx = out.index("。") + 1
        out = out[:idx] + rng.choice(_FREEFORM_TAGS) + out[idx:]
    return out


def load_or_build_calibration_data(
    dacvae: SemanticDACVAE,
    bench_dir: str | Path = "/bench",
    cache_path: str | Path = "/dev/shm/irodori_calib_cache.pt",
    device: str | torch.device = "cuda",
) -> Dict[str, Any]:
    cp = Path(cache_path)
    if cp.is_file():
        return torch.load(str(cp), map_location="cpu", weights_only=False)

    bdir = Path(bench_dir)
    rng = random.Random(20261231)
    texts: List[str] = []
    audio_items: List[Tuple[str, str]] = []

    sources = [
        ("jsut.jsonl", 90),
        ("fleurs.jsonl", 40),
        ("jvs.jsonl", 40),
        ("jvnv.jsonl", 30),
        ("jvs-whisper.jsonl", 20),
    ]
    for fname, limit in sources:
        fp = bdir / fname
        if not fp.is_file():
            continue
        lines = fp.read_text(encoding="utf-8").splitlines()
        usable = lines[: max(0, min(limit, len(lines) - 30))]
        for ln in usable:
            row = json.loads(ln)
            txt = str(row.get("text", "")).strip()
            ap = bdir / row["audio"]
            if txt:
                texts.append(txt)
            if txt and ap.is_file():
                audio_items.append((str(ap), txt))

    rng.shuffle(audio_items)
    selected_audio = audio_items[:64]

    dev = torch.device(device)
    dac_dt = next(dacvae.parameters()).dtype
    wavs_48k: List[torch.Tensor] = []
    latents: List[torch.Tensor] = []
    paired_texts: List[str] = []
    with torch.no_grad():
        for ap, txt in selected_audio:
            w = load_audio_48k(ap)
            max_s = 48000 * 4
            if w.shape[-1] < 48000:
                continue
            w = w[:, :, : min(w.shape[-1], max_s)].contiguous()
            z = dacvae.encode(w.to(dev, dtype=dac_dt)).float().cpu()
            wavs_48k.append(w.squeeze(0).cpu())
            latents.append(z.squeeze(0).cpu())
            paired_texts.append(txt)

    tagged_texts = [_augment_with_tags(t, rng) for t in texts]
    all_texts = list(dict.fromkeys(texts + tagged_texts))[:240]

    data = {
        "texts": all_texts,
        "voice_captions": list(_VOICE_CAPTIONS),
        "style_captions": list(_STYLE_CAPTIONS),
        "wavs_48k": wavs_48k,
        "latents": latents,
        "paired_texts": paired_texts,
    }
    torch.save(data, str(cp))
    print(f"[Calib] Built & cached {len(all_texts)} texts, {len(wavs_48k)} audio/latent pairs at {cp}")
    return data


# ---------------------------------------------------------------------------
# Generic Fast CUDA Gram Collector & E8 OBQ Quantizer (Supports non-8-divisible!)
# ---------------------------------------------------------------------------


def _make_e8_spec(
    mode: str,
    *,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    ecvq_lambda: float = 0.0,
    in_features: int = 768,
    salt_str: str = "",
) -> SeedVQSpec:
    bpb = _MODE_TO_BPB[mode]
    # Pick largest power-of-2 fwht_block_size <= fwht_block_size that divides in_features
    fbs = int(fwht_block_size)
    while fbs >= 8 and (in_features % fbs != 0):
        fbs //= 2
    use_fwht = (fbs >= 8) and (in_features % fbs == 0)
    salt = (abs(hash(salt_str)) % 1_000_000) if salt_str else 0
    return SeedVQSpec(
        mode=mode,
        bits_per_block=bpb,
        group_size=group_size,
        use_fwht=use_fwht,
        fwht_block_size=fbs if use_fwht else 0,
        fwht_seed=salt,
        layer_salt=salt,
        scale_quant=scale_quant,
        ecvq_lambda=ecvq_lambda,
    )


def _cholesky_from_gram(cov: torch.Tensor, damping_alpha: float = 1e-2) -> torch.Tensor:
    d = cov.shape[0]
    c = 0.5 * (cov + cov.T)
    diag_mean = float(torch.diag(c).clamp_min(0.0).mean().item())
    damp = max(1e-6, damping_alpha * diag_mean)
    eye = torch.eye(d, device=c.device, dtype=c.dtype)
    for mult in (1.0, 5.0, 25.0, 100.0):
        try:
            return torch.linalg.cholesky(c + (damp * mult) * eye)
        except RuntimeError:
            continue
    return torch.linalg.cholesky(torch.diag(torch.diag(c).clamp_min(damp)) + damp * eye)


@torch.no_grad()
def collect_linear_grams(
    module: nn.Module,
    target_paths: Sequence[str],
    run_calib_fn: Callable[[], None],
) -> Dict[str, torch.Tensor]:
    grams: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []

    def _make_hook(path: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            if x.shape[0] > 8192:
                step = max(1, x.shape[0] // 8192)
                x = x[::step]
            g = x.T @ x
            if path not in grams:
                grams[path] = g.clone()
                counts[path] = int(x.shape[0])
            else:
                grams[path].add_(g)
                counts[path] += int(x.shape[0])

        return _hook

    for path in target_paths:
        sub = get_module_by_path(module, path)
        if isinstance(sub, nn.Linear):
            hooks.append(sub.register_forward_hook(_make_hook(path)))
    try:
        run_calib_fn()
    finally:
        for h in hooks:
            h.remove()

    for path in list(grams.keys()):
        grams[path] = grams[path] / max(1, counts[path])
    return grams


@torch.no_grad()
def quantize_linears_e8_obq(
    root: nn.Module,
    path_to_mode: Dict[str, str],
    grams: Dict[str, torch.Tensor],
    prof: IrodoriProfile,
    *,
    device: torch.device,
) -> int:
    """Replace targeted `nn.Linear` layers with OBQ-encoded `SeedVQLinear` or `QuantizedLinear` (`w4_g64`/`w4_g128`)."""
    n_q = 0
    for path, mode in path_to_mode.items():
        mod = get_module_by_path(root, path)
        if not isinstance(mod, nn.Linear):
            continue
        in_f, out_f = int(mod.in_features), int(mod.out_features)
        if in_f < 16:
            continue
        w = mod.weight.detach().to(device=device, dtype=torch.float32)
        cov = grams.get(path)
        if mode in ("w4_g64", "w4_g128", "w4"):
            gs = 128 if mode == "w4_g128" else 64
            gs = gs if (in_f % gs == 0 and in_f >= gs) else in_f
            spec_q = QuantSpec(bits=4, group_size=gs, symmetric=True, scale_bits=16, mse_scale_search=True)
            if cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all():
                cov_d = cov.to(device=device, dtype=torch.float32)
                L = _cholesky_from_gram(cov_d, damping_alpha=1e-2)
                res_q = reverse_cholesky_obq(w, L, spec_q)
            else:
                res_q = quantize_groupwise_rtn(w, spec_q)
            q_mod = QuantizedLinear(
                in_f,
                out_f,
                spec_q,
                q_int=res_q.q_int,
                scales=res_q.scales,
                zeros=res_q.zeros,
                bias=mod.bias,
            ).to(device)
            set_module_by_path(root, path, q_mod)
            n_q += 1
            continue
        if mode == "fp16":
            continue
        spec = _make_e8_spec(
            mode,
            group_size=prof.group_size,
            fwht_block_size=prof.fwht_block_size,
            scale_quant=prof.scale_quant,
            ecvq_lambda=prof.ecvq_lambda,
            in_features=in_f,
            salt_str=path,
        )
        if cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all():
            cov_d = cov.to(device=device, dtype=torch.float32)
            L = _cholesky_from_gram(cov_d, damping_alpha=1e-2)
            res = encode_seed_vq_block_obq(w, spec, L_gram=L, gram_raw=cov_d, scale_refit_sweeps=2)
        else:
            res = encode_seed_vq_block_obq(w, spec, scale_refit_sweeps=2)
        q_mod = SeedVQLinear.from_encode_result(res, in_f, out_f, spec, bias=mod.bias).to(device)
        set_module_by_path(root, path, q_mod)
        n_q += 1
    return n_q


@torch.no_grad()
def quantize_embedding(emb: nn.Embedding, mode: str, prof: IrodoriProfile, device: torch.device) -> nn.Module:
    if mode == "w4_g128":
        w = emb.weight.detach()
        v_sz, d = int(w.shape[0]), int(w.shape[1])
        spec = QuantSpec(bits=4, group_size=128, symmetric=True, scale_bits=16, mse_scale_search=True)
        q_parts, s_parts = [], []
        for r0 in range(0, v_sz, 16384):
            r1 = min(v_sz, r0 + 16384)
            res = quantize_groupwise_rtn(w[r0:r1].to(device=device, dtype=torch.float32), spec)
            q_parts.append(pack_int4(res.q_int, symmetric=True).cpu())
            s_parts.append(res.scales.to(torch.float16).cpu())
        q_full = torch.cat(q_parts, dim=0).to(device).contiguous()
        s_full = torch.cat(s_parts, dim=0).to(device).contiguous()
        return QuantizedEmbedding(
            v_sz, d, padding_idx=emb.padding_idx, qweight_packed=q_full, scales=s_full, bits=4, group_size=128
        ).to(device)
    else:
        spec = _make_e8_spec(
            mode,
            group_size=prof.group_size,
            fwht_block_size=prof.fwht_block_size,
            scale_quant=prof.scale_quant,
            ecvq_lambda=prof.ecvq_lambda,
            in_features=int(emb.embedding_dim),
            salt_str=f"emb_{mode}_{emb.num_embeddings}",
        )
        return SeedVQEmbedding.from_embedding(emb, spec, chunk_rows=8192, device=device)


# ---------------------------------------------------------------------------
# Monotonic Validation-Guarded Frozen-Code Polish (NEVER degrades Zero-SGD!)
# ---------------------------------------------------------------------------


def run_validated_polish(
    module: nn.Module,
    steps: int,
    step_loss_fn: Callable[[int], torch.Tensor],
    val_loss_fn: Callable[[], float],
    *,
    lr: float = 3e-4,
    scale_lr_mult: float = 4.0,
    grad_accum: int = 4,
    eval_every: int = 40,
    tag: str = "polish",
) -> Tuple[float, float]:
    """Validation-guarded Frozen-Code Polish with strict monotonic rollback to Zero-SGD if no gain."""
    if steps <= 0:
        return 0.0, 0.0

    for p in module.parameters():
        p.requires_grad_(False)
    enable_qat_ste(module, learn_scales=True, init_from_comp=True, learn_weights=False, lrq_learn_weights=True)

    param_groups = []
    trainable_params: List[nn.Parameter] = []
    seen = set()
    emb_types = (nn.Embedding, QuantizedEmbedding, SeedVQEmbedding) + (
        (CrossResidualEmbedding,) if CrossResidualEmbedding is not None else ()
    )
    for name, m in module.named_modules():
        if isinstance(m, emb_types):
            if CrossResidualEmbedding is not None and isinstance(m, CrossResidualEmbedding) and id(m.alpha) not in seen:
                m.alpha.requires_grad_(True)
                param_groups.append({"params": [m.alpha], "lr": lr * 2.0})
                trainable_params.append(m.alpha)
                seen.add(id(m.alpha))
            continue
        if isinstance(m, SeedVQLinear):
            ps = getattr(m, "_polish_scales", None)
            if isinstance(ps, nn.Parameter) and id(ps) not in seen:
                ps.requires_grad_(True)
                med = float(ps.detach().abs().median().clamp_min(1e-3).item())
                param_groups.append({"params": [ps], "lr": lr * scale_lr_mult * med})
                trainable_params.append(ps)
                seen.add(id(ps))
            if m.bias is not None and id(m.bias) not in seen:
                m.bias.requires_grad_(True)
                param_groups.append({"params": [m.bias], "lr": lr})
                trainable_params.append(m.bias)
                seen.add(id(m.bias))
        elif isinstance(m, QuantizedLinear):
            qs = getattr(m, "_qat_scales", None)
            if isinstance(qs, nn.Parameter) and id(qs) not in seen:
                qs.requires_grad_(True)
                med = float(qs.detach().abs().median().clamp_min(1e-3).item())
                param_groups.append({"params": [qs], "lr": lr * scale_lr_mult * med})
                trainable_params.append(qs)
                seen.add(id(qs))
            if m.bias is not None and id(m.bias) not in seen:
                m.bias.requires_grad_(True)
                param_groups.append({"params": [m.bias], "lr": lr})
                trainable_params.append(m.bias)
                seen.add(id(m.bias))
        else:
            for _pn, p in m.named_parameters(recurse=False):
                if id(p) in seen or not p.is_floating_point():
                    continue
                if p.numel() < 120_000:
                    p.requires_grad_(True)
                    param_groups.append({"params": [p], "lr": lr})
                    trainable_params.append(p)
                    seen.add(id(p))

    if not trainable_params:
        finalize_qat_ste(module)
        return 0.0, 0.0

    module.eval()
    with torch.no_grad():
        val_init = float(val_loss_fn())
    best_val = val_init
    best_snap = [p.detach().cpu().clone() for p in trainable_params]

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.time()
    for step in range(1, steps + 1):
        module.train()
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for g_i in range(grad_accum):
            loss = step_loss_fn(step * grad_accum + g_i)
            if not torch.isfinite(loss):
                continue
            (loss / grad_accum).backward()
            acc_loss += float(loss.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            module.eval()
            with torch.no_grad():
                v = float(val_loss_fn())
            improved = v < best_val
            if improved:
                best_val = v
                best_snap = [p.detach().cpu().clone() for p in trainable_params]
            mark = "*" if improved else ""
            if step in (eval_every, steps) or improved:
                print(
                    f"  [{tag}] step {step:3d}/{steps} train={acc_loss:.5f} val={v:.5f} "
                    f"(init={val_init:.5f} best={best_val:.5f}{mark}) ({time.time()-t0:.1f}s)"
                )

    # Restore exact best validation snapshot (guaranteed <= Zero-SGD init loss!)
    with torch.no_grad():
        for p, snap in zip(trainable_params, best_snap):
            p.copy_(snap.to(device=p.device, dtype=p.dtype))

    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    finalize_qat_ste(module)
    return val_init, best_val


def mr_stft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.squeeze(1).float()
    t = target.squeeze(1).float()
    n = min(p.shape[-1], t.shape[-1])
    p, t = p[:, :n], t[:, :n]
    loss = F.l1_loss(p, t) * 2.0
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        if n < n_fft:
            continue
        win = torch.hann_window(n_fft, device=p.device, dtype=torch.float32)
        sp = torch.stft(p, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        st = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sc = (st - sp).norm(p="fro") / (st.norm(p="fro") + 1e-6)
        lm = F.l1_loss(torch.log(sp.clamp_min(1e-5)), torch.log(st.clamp_min(1e-5)))
        loss = loss + 0.5 * (sc + lm)
    return loss


def hf_mr_stft_loss(pred: torch.Tensor, target: torch.Tensor, hf_boost: float = 4.0) -> torch.Tensor:
    """High-frequency weighted multi-resolution STFT loss (emphasizes 6-24 kHz clarity & sibilants)."""
    p = pred.squeeze(1).float()
    t = target.squeeze(1).float()
    n = min(p.shape[-1], t.shape[-1])
    p, t = p[:, :n], t[:, :n]
    loss = F.l1_loss(p, t) * 1.5
    for n_fft, hop in ((256, 64), (512, 128), (1024, 256), (2048, 512)):
        if n < n_fft:
            continue
        win = torch.hann_window(n_fft, device=p.device, dtype=torch.float32)
        sp = torch.stft(p, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        st = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        n_bins = st.shape[-2]
        w_f = (1.0 + hf_boost * torch.linspace(0.0, 1.0, n_bins, device=p.device, dtype=torch.float32)).view(1, n_bins, 1)
        sc = ((st - sp) * w_f).norm(p="fro") / ((st * w_f).norm(p="fro") + 1e-6)
        lm = (torch.abs(torch.log(sp.clamp_min(1e-5)) - torch.log(st.clamp_min(1e-5))) * w_f).mean()
        loss = loss + 0.45 * (sc + lm)
    return loss


def compute_perceptual_latent_metric(
    teacher_dac: SemanticDACVAE,
    latents: Sequence[torch.Tensor],
    device: torch.device,
    *,
    num_clips: int = 8,
    damp: float = 0.25,
) -> torch.Tensor:
    """Compute empirical 32x32 latent Jacobian metric M_hf = E[g_z^T g_z] for HF MR-STFT sensitivity."""
    cov = torch.zeros((32, 32), device=device, dtype=torch.float32)
    n_obs = 0
    for i in range(min(num_clips, len(latents))):
        z0 = latents[i][:40].unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            wav_ref = teacher_dac.decode(z0).detach()
        z_var = (z0 + 0.02 * torch.randn_like(z0)).detach().requires_grad_(True)
        wav_p = teacher_dac.decode(z_var)
        loss = hf_mr_stft_loss(wav_p, wav_ref, hf_boost=6.0)
        grad = torch.autograd.grad(loss, z_var)[0].detach().reshape(-1, 32)
        cov += grad.T @ grad
        n_obs += int(grad.shape[0])
    if n_obs > 0:
        cov = cov / float(n_obs)
    diag_mean = float(torch.diag(cov).mean().clamp_min(1e-12).item())
    cov = cov / diag_mean
    cov = 0.5 * (cov + cov.T) + float(damp) * torch.eye(32, device=device, dtype=torch.float32)
    # Normalize mean diagonal to 1.0 for clean loss scaling
    cov = cov / float(torch.diag(cov).mean().item())
    return cov.detach()


# ---------------------------------------------------------------------------
# Component Optimization Stages
# ---------------------------------------------------------------------------


def optimize_dacvae(
    teacher_dac: SemanticDACVAE,
    calib: Dict[str, Any],
    prof: IrodoriProfile,
    device: torch.device,
    *,
    dac_weights: str = "/models/dacvae/weights.pth",
) -> SemanticDACVAE:
    print(f"\n--- [Stage 1] Semantic-DACVAE ({prof.name}: up={prof.dac_up_mode}, conv={prof.dac_conv_mode}, keep_last={prof.dac_dec_keep_fp_last_stage}) ---")
    student = load_semantic_dacvae(dac_weights, device=device, dtype=torch.float32, linear_upsample=True)
    student.convert_large_convs_to_linear(min_params=200_000)

    path_to_mode: Dict[str, str] = {}
    for name, m in student.named_modules():
        if isinstance(m, nn.Linear) and m.weight.numel() >= 100_000:
            if prof.dac_dec_keep_fp_last_stage and name.startswith("dec_stages.3."):
                continue
            path_to_mode[name] = prof.dac_up_mode if ".up." in name else prof.dac_conv_mode

    n_wavs = len(calib["wavs_48k"])
    n_val = max(4, n_wavs // 8)
    train_idx = list(range(0, n_wavs - n_val))
    val_idx = list(range(n_wavs - n_val, n_wavs))

    def _run_dac_calib():
        for i in train_idx[:32]:
            w = calib["wavs_48k"][i].unsqueeze(0).to(device)
            z = student.encode(w)
            _ = student.decode(z)

    grams = collect_linear_grams(student, list(path_to_mode.keys()), _run_dac_calib)
    n_q = quantize_linears_e8_obq(student, path_to_mode, grams, prof, device=device)
    print(f"  Quantized {n_q} DACVAE linear/conv layers via Fused CUDA E8 OBQ")

    rng = random.Random(101)
    # Encoder validation-guarded polish
    enc_mods = nn.ModuleList([student.enc_in, student.enc_stages, student.enc_out_act, student.enc_out, student.enc_mean_proj])
    val_wavs = [calib["wavs_48k"][i][:, :48000 * 2].unsqueeze(0).to(device) for i in val_idx]
    val_z_refs = [teacher_dac.encode(w).detach() for w in val_wavs]

    def _enc_loss(step: int) -> torch.Tensor:
        w = calib["wavs_48k"][rng.choice(train_idx)].unsqueeze(0).to(device)
        if w.shape[-1] > 48000 + 19200:
            s0 = rng.randrange(0, w.shape[-1] - 48000)
            w = w[:, :, s0 : s0 + 48000]
        with torch.no_grad():
            z_t = teacher_dac.encode(w)
        z_s = student.encode(w)
        return F.mse_loss(z_s, z_t) + 0.5 * F.l1_loss(z_s, z_t)

    def _enc_val() -> float:
        tot = 0.0
        for w, zr in zip(val_wavs, val_z_refs):
            zs = student.encode(w)
            tot += float((F.mse_loss(zs, zr) + 0.5 * F.l1_loss(zs, zr)).item())
        return tot / len(val_wavs)

    run_validated_polish(
        enc_mods, prof.polish_dac_enc_steps, _enc_loss, _enc_val, lr=2e-4, scale_lr_mult=3.0, grad_accum=4, eval_every=40, tag="dac_enc"
    )

    # Decoder validation-guarded polish
    dec_mods = nn.ModuleList([student.dec_in_proj, student.dec_in, student.dec_stages, student.dec_out_act, student.dec_out])
    val_zs = [calib["latents"][i][:40].unsqueeze(0).to(device) for i in val_idx]
    val_y_refs = [teacher_dac.decode(z).detach() for z in val_zs]

    dec_loss_fn = hf_mr_stft_loss if prof.use_hf_perceptual_polish else mr_stft_loss

    def _dec_loss(step: int) -> torch.Tensor:
        z = calib["latents"][rng.choice(train_idx)].unsqueeze(0).to(device)
        if z.shape[1] > 30:
            s0 = rng.randrange(0, z.shape[1] - 25)
            z = z[:, s0 : s0 + 25, :]
        with torch.no_grad():
            y_t = teacher_dac.decode(z)
        y_s = student.decode(z)
        return dec_loss_fn(y_s, y_t)

    def _dec_val() -> float:
        tot = 0.0
        for z, yr in zip(val_zs, val_y_refs):
            ys = student.decode(z)
            tot += float(dec_loss_fn(ys, yr).item())
        return tot / len(val_zs)

    run_validated_polish(
        dec_mods, prof.polish_dac_dec_steps, _dec_loss, _dec_val, lr=2e-4, scale_lr_mult=3.0, grad_accum=4, eval_every=40, tag="dac_dec"
    )
    return student.eval()


def _prune_modernbert_layers(bb: nn.Module, drop_indices: Sequence[int]) -> None:
    if not drop_indices:
        return
    drop_set = set(int(i) for i in drop_indices)
    kept = [layer for i, layer in enumerate(bb.layers) if i not in drop_set]
    bb.layers = nn.ModuleList(kept)
    bb.num_hidden_layers = len(kept)


def optimize_text_and_caption_encoders(
    teacher: IrodoriTTSv5,
    student: IrodoriTTSv5,
    tok: IrodoriTokenizer,
    calib: Dict[str, Any],
    prof: IrodoriProfile,
    device: torch.device,
) -> None:
    # ---- Stage 2: Text Backbone + Text Projector ----
    print(f"\n--- [Stage 2] Text Encoder (emb={prof.text_emb_mode}, mid={prof.text_bb_mid_mode}, bdry={prof.text_bb_bdry_mode}) ---")
    _prune_modernbert_layers(student.pretrained_text_backbone, prof.text_bb_drop_layers)
    student.pretrained_text_backbone.tok_embeddings = quantize_embedding(
        student.pretrained_text_backbone.tok_embeddings, prof.text_emb_mode, prof, device
    )

    texts = calib["texts"]
    all_batches = [tok.encode_batch(texts[i : i + 8], device=device) for i in range(0, min(192, len(texts)), 8)]
    train_b = all_batches[:-3]
    val_b = all_batches[-3:]

    n_tl = len(student.pretrained_text_backbone.layers)
    t_modes: Dict[str, str] = {}
    for name, m in student.pretrained_text_backbone.named_modules():
        if isinstance(m, nn.Linear):
            is_bdry = False
            if name.startswith("layers."):
                li = int(name.split(".")[1])
                if li <= 2 or li >= n_tl - 8:
                    is_bdry = True
            t_modes[f"pretrained_text_backbone.{name}"] = prof.text_bb_bdry_mode if is_bdry else prof.text_bb_mid_mode
    for name, m in student.text_encoder.named_modules():
        if isinstance(m, nn.Linear):
            t_modes[f"text_encoder.{name}"] = prof.proj_mode

    grams_t = collect_linear_grams(
        student,
        list(t_modes.keys()),
        lambda: [student.encode_text(ids, msk) for ids, msk in train_b],
    )
    n_qt = quantize_linears_e8_obq(student, t_modes, grams_t, prof, device=device)
    print(f"  Quantized {n_qt} Text Encoder linears")

    teacher_tr = [teacher.encode_text(ids, msk).detach().cpu() for ids, msk in train_b]
    teacher_va = [teacher.encode_text(ids, msk).detach().to(device) for ids, msk in val_b]

    text_sub = nn.ModuleList([student.pretrained_text_backbone, student.text_encoder, student.text_norm])
    rng = random.Random(202)

    def _text_loss(step: int) -> torch.Tensor:
        bi = rng.randrange(len(train_b))
        ids, msk = train_b[bi]
        ref = teacher_tr[bi].to(device)
        out = student.encode_text(ids, msk)
        o_m, r_m = out[msk], ref[msk]
        return F.mse_loss(o_m, r_m) + 0.5 * (1.0 - F.cosine_similarity(o_m, r_m, dim=-1).mean())

    def _text_val() -> float:
        tot = 0.0
        for (ids, msk), ref in zip(val_b, teacher_va):
            out = student.encode_text(ids, msk)
            o_m, r_m = out[msk], ref[msk]
            tot += float((F.mse_loss(o_m, r_m) + 0.5 * (1.0 - F.cosine_similarity(o_m, r_m, dim=-1).mean())).item())
        return tot / len(val_b)

    run_validated_polish(
        text_sub, prof.polish_text_steps, _text_loss, _text_val, lr=4e-4, scale_lr_mult=4.0, grad_accum=2, eval_every=60, tag="text_enc"
    )

    # ---- Stage 3: Caption Backbone + Voice/Style Projectors ----
    print(
        f"\n--- [Stage 3] Caption Encoder (cross_res={prof.caption_cross_residual}, emb={prof.caption_emb_mode}, "
        f"mid={prof.caption_bb_mid_mode}, bdry={prof.caption_bb_bdry_mode}) ---"
    )
    _prune_modernbert_layers(student.pretrained_caption_backbone, prof.caption_bb_drop_layers)

    v_caps = calib["voice_captions"]
    s_caps = calib["style_captions"]
    v_batches = [tok.encode_voice(v_caps[i : i + 6], device=device) for i in range(0, len(v_caps), 6)]
    s_batches = [tok.encode_style(s_caps[i : i + 6], device=device) for i in range(0, len(s_caps), 6)]

    if prof.caption_cross_residual and len(student.pretrained_caption_backbone.layers) == len(student.pretrained_text_backbone.layers):
        if CrossResidualEmbedding is None or CrossResidualLinear is None:
            raise RuntimeError(
                "caption_cross_residual requires a newer kiri-runtime with "
                "CrossResidualLinear/CrossResidualEmbedding support."
            )
        cap_emb_tgt = student.pretrained_caption_backbone.tok_embeddings
        text_emb_base = student.pretrained_text_backbone.tok_embeddings
        student.pretrained_caption_backbone.tok_embeddings = CrossResidualEmbedding.from_embedding(
            cap_emb_tgt,
            text_emb_base,
            lambda emb_r: quantize_embedding(emb_r, prof.caption_emb_mode, prof, device),
            chunk_rows=8192,
        )
        # Collect caption activation grams BEFORE replacing linears
        n_cl = len(student.pretrained_caption_backbone.layers)
        bb_paths = [
            f"pretrained_caption_backbone.{name}"
            for name, m in student.pretrained_caption_backbone.named_modules()
            if isinstance(m, nn.Linear)
        ]
        proj_modes: Dict[str, str] = {}
        for pref in ("caption_encoder", "style_encoder"):
            for name, m in getattr(student, pref).named_modules():
                if isinstance(m, nn.Linear):
                    proj_modes[f"{pref}.{name}"] = prof.proj_mode

        def _run_cap_calib():
            for ids, msk in v_batches:
                student.encode_voice_caption(ids, msk)
            for ids, msk in s_batches:
                student.encode_style_caption(ids, msk)

        grams_c = collect_linear_grams(student, bb_paths + list(proj_modes.keys()), _run_cap_calib)
        n_cr = 0
        for rel_name in bb_paths:
            short = rel_name.replace("pretrained_caption_backbone.", "", 1)
            tgt_m = get_module_by_path(student.pretrained_caption_backbone, short)
            base_m = get_module_by_path(student.pretrained_text_backbone, short)
            if not isinstance(tgt_m, nn.Linear) or base_m is None:
                continue
            in_f, out_f = int(tgt_m.in_features), int(tgt_m.out_features)
            is_bdry = False
            if short.startswith("layers."):
                li = int(short.split(".")[1])
                if li <= 2 or li >= n_cl - 6:
                    is_bdry = True
            d_mode = prof.caption_bb_bdry_mode if is_bdry else prof.caption_bb_mid_mode
            d_spec = _make_e8_spec(
                d_mode,
                group_size=prof.group_size,
                fwht_block_size=prof.fwht_block_size,
                scale_quant=prof.scale_quant,
                ecvq_lambda=prof.ecvq_lambda,
                in_features=in_f,
                salt_str=f"cr_{rel_name}",
            )
            cov = grams_c.get(rel_name)
            L = _cholesky_from_gram(cov.to(device=device, dtype=torch.float32), damping_alpha=1e-2) if (cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all()) else None
            gram_d = cov.to(device=device, dtype=torch.float32) if (cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all()) else None

            def _enc_delta(r_w: torch.Tensor, b_w: Optional[torch.Tensor], _sp=d_spec, _in=in_f, _out=out_f, _L=L, _g=gram_d):
                res = encode_seed_vq_block_obq(r_w, _sp, L_gram=_L, gram_raw=_g, scale_refit_sweeps=2)
                return SeedVQLinear.from_encode_result(res, _in, _out, _sp, bias=b_w).to(device)

            cr_mod = CrossResidualLinear.from_linear(tgt_m, base_m, _enc_delta, per_row=True)
            set_module_by_path(student.pretrained_caption_backbone, short, cr_mod)
            n_cr += 1
        n_qp = quantize_linears_e8_obq(student, proj_modes, grams_c, prof, device=device)
        print(f"  Cross-Tower Residualized {n_cr} Caption linears + emb (delta={prof.caption_bb_mid_mode}) & quantized {n_qp} projectors")
    else:
        student.pretrained_caption_backbone.tok_embeddings = quantize_embedding(
            student.pretrained_caption_backbone.tok_embeddings, prof.caption_emb_mode, prof, device
        )

        n_cl = len(student.pretrained_caption_backbone.layers)
        c_modes: Dict[str, str] = {}
        for name, m in student.pretrained_caption_backbone.named_modules():
            if isinstance(m, nn.Linear):
                is_bdry = False
                if name.startswith("layers."):
                    li = int(name.split(".")[1])
                    if li <= 2 or li >= n_cl - 6 or (n_cl == 25 and li in (11, 12, 20, 21)):
                        is_bdry = True
                c_modes[f"pretrained_caption_backbone.{name}"] = prof.caption_bb_bdry_mode if is_bdry else prof.caption_bb_mid_mode
        for pref in ("caption_encoder", "style_encoder"):
            for name, m in getattr(student, pref).named_modules():
                if isinstance(m, nn.Linear):
                    c_modes[f"{pref}.{name}"] = prof.proj_mode

        def _run_cap_calib():
            for ids, msk in v_batches:
                student.encode_voice_caption(ids, msk)
            for ids, msk in s_batches:
                student.encode_style_caption(ids, msk)

        grams_c = collect_linear_grams(student, list(c_modes.keys()), _run_cap_calib)
        n_qc = quantize_linears_e8_obq(student, c_modes, grams_c, prof, device=device)
        print(f"  Quantized {n_qc} Caption Encoder linears")

    teacher_v_outs = [teacher.encode_voice_caption(ids, msk).detach().to(device) for ids, msk in v_batches]
    teacher_s_outs = [teacher.encode_style_caption(ids, msk).detach().to(device) for ids, msk in s_batches]

    cap_sub = nn.ModuleList([
        student.pretrained_caption_backbone,
        student.caption_encoder,
        student.caption_norm,
        student.style_encoder,
        student.style_norm,
    ])

    def _cap_loss(step: int) -> torch.Tensor:
        if step % 2 == 0:
            bi = rng.randrange(len(v_batches))
            ids, msk = v_batches[bi]
            ref = teacher_v_outs[bi]
            out = student.encode_voice_caption(ids, msk)
        else:
            bi = rng.randrange(len(s_batches))
            ids, msk = s_batches[bi]
            ref = teacher_s_outs[bi]
            out = student.encode_style_caption(ids, msk)
        o_m, r_m = out[msk], ref[msk]
        return F.mse_loss(o_m, r_m) + 0.5 * (1.0 - F.cosine_similarity(o_m, r_m, dim=-1).mean())

    def _cap_val() -> float:
        tot = 0.0
        for (ids, msk), ref in zip(v_batches, teacher_v_outs):
            out = student.encode_voice_caption(ids, msk)
            tot += float(F.mse_loss(out[msk], ref[msk]).item())
        for (ids, msk), ref in zip(s_batches, teacher_s_outs):
            out = student.encode_style_caption(ids, msk)
            tot += float(F.mse_loss(out[msk], ref[msk]).item())
        return tot / (len(v_batches) + len(s_batches))

    run_validated_polish(
        cap_sub, prof.polish_caption_steps, _cap_loss, _cap_val, lr=4e-4, scale_lr_mult=4.0, grad_accum=2, eval_every=50, tag="cap_enc"
    )


def optimize_latent_encoders_and_duration(
    teacher: IrodoriTTSv5,
    student: IrodoriTTSv5,
    tok: IrodoriTokenizer,
    calib: Dict[str, Any],
    prof: IrodoriProfile,
    device: torch.device,
) -> None:
    lats = calib["latents"]
    rng = random.Random(303)
    n_val = max(4, len(lats) // 8)
    tr_lats = lats[:-n_val]
    va_lats = lats[-n_val:]

    # ---- Stage 4: Speaker & Prefix LatentEncoders (ALL linears including w2 1996->768!) ----
    print(f"\n--- [Stage 4] Speaker & Prefix Encoders (spk={prof.speaker_mode}, pre={prof.prefix_mode}) ---")
    le_modes: Dict[str, str] = {}
    for pref, mode in (("speaker_encoder", prof.speaker_mode), ("prefix_encoder", prof.prefix_mode)):
        for name, m in getattr(student, pref).named_modules():
            if isinstance(m, nn.Linear):
                le_modes[f"{pref}.{name}"] = "e8_2p5" if name == "in_proj" else mode

    def _run_le_calib():
        for z in tr_lats[:48]:
            zt = z.unsqueeze(0).to(device)
            zm = torch.ones(zt.shape[:2], device=device, dtype=torch.bool)
            student.encode_speaker(zt, zm)
            student.encode_prefix(zt, zm)

    grams_le = collect_linear_grams(student, list(le_modes.keys()), _run_le_calib)
    n_qle = quantize_linears_e8_obq(student, le_modes, grams_le, prof, device=device)
    print(f"  Quantized {n_qle} Speaker & Prefix Encoder linears (including 1996-dim w2!)")

    le_sub = nn.ModuleList([student.speaker_encoder, student.speaker_norm, student.prefix_encoder, student.prefix_norm])
    va_spk_refs = []
    va_pre_refs = []
    with torch.no_grad():
        for z in va_lats:
            zt = z.unsqueeze(0).to(device)
            zm = torch.ones(zt.shape[:2], device=device, dtype=torch.bool)
            va_spk_refs.append((zt, zm, teacher.encode_speaker(zt, zm)[0].detach()))
            va_pre_refs.append((zt, zm, teacher.encode_prefix(zt, zm)[0].detach()))

    def _le_loss(step: int) -> torch.Tensor:
        z = tr_lats[rng.randrange(len(tr_lats))].unsqueeze(0).to(device)
        zm = torch.ones(z.shape[:2], device=device, dtype=torch.bool)
        if step % 2 == 0:
            with torch.no_grad():
                ref, _ = teacher.encode_speaker(z, zm)
            out, _ = student.encode_speaker(z, zm)
        else:
            with torch.no_grad():
                ref, _, _, _ = teacher.encode_prefix(z, zm)
            out, _, _, _ = student.encode_prefix(z, zm)
        return F.mse_loss(out, ref) + 0.5 * (1.0 - F.cosine_similarity(out, ref, dim=-1).mean())

    def _le_val() -> float:
        tot = 0.0
        for zt, zm, ref in va_spk_refs:
            out, _ = student.encode_speaker(zt, zm)
            tot += float(F.mse_loss(out, ref).item())
        for zt, zm, ref in va_pre_refs:
            out, _, _, _ = student.encode_prefix(zt, zm)
            tot += float(F.mse_loss(out, ref).item())
        return tot / (len(va_spk_refs) + len(va_pre_refs))

    run_validated_polish(
        le_sub, prof.polish_latent_enc_steps, _le_loss, _le_val, lr=3e-4, scale_lr_mult=4.0, grad_accum=4, eval_every=40, tag="spk_pre"
    )

    # ---- Stage 5: Duration Predictor ----
    print(f"\n--- [Stage 5] Duration Predictor (mode={prof.duration_mode}) ---")
    dur_modes: Dict[str, str] = {}
    for name, m in student.duration_predictor.named_modules():
        if isinstance(m, nn.Linear) and m.out_features >= 16:
            dur_modes[f"duration_predictor.{name}"] = prof.duration_mode

    dur_samples = []
    texts = calib["texts"]
    v_caps = calib["voice_captions"]
    s_caps = calib["style_captions"]
    with torch.no_grad():
        for i in range(60):
            t_ids, t_msk = tok.encode_batch([texts[i % len(texts)]], device=device)
            use_spk = (i % 2 == 0)
            use_v = not use_spk
            use_s = (i % 3 != 0)
            z = lats[i % len(lats)].unsqueeze(0).to(device) if use_spk else None
            zm = torch.ones(z.shape[:2], device=device, dtype=torch.bool) if z is not None else None
            v_ids, v_msk = tok.encode_voice([v_caps[i % len(v_caps)]], device=device) if use_v else (None, None)
            s_ids, s_msk = tok.encode_style([s_caps[i % len(s_caps)]], device=device) if use_s else (None, None)
            cond_s = student.encode_conditions(
                text_ids=t_ids, text_mask=t_msk, ref_latent=z, ref_mask=zm,
                voice_ids=v_ids, voice_mask=v_msk, style_ids=s_ids, style_mask=s_msk,
            )
            cond_t = teacher.encode_conditions(
                text_ids=t_ids, text_mask=t_msk, ref_latent=z, ref_mask=zm,
                voice_ids=v_ids, voice_mask=v_msk, style_ids=s_ids, style_mask=s_msk,
            )
            t_log1p = torch.log1p(teacher.predict_duration_frames(cond_t, t_ids))
            dur_samples.append((t_ids, cond_s, t_log1p))

    tr_dur = dur_samples[:-10]
    va_dur = dur_samples[-10:]
    grams_d = collect_linear_grams(
        student,
        list(dur_modes.keys()),
        lambda: [student.predict_duration_frames(cs, tids) for tids, cs, _ in tr_dur],
    )
    n_qd = quantize_linears_e8_obq(student, dur_modes, grams_d, prof, device=device)
    print(f"  Quantized {n_qd} Duration Predictor linears")

    def _dur_loss(step: int) -> torch.Tensor:
        t_ids, cs, t_log1p = tr_dur[rng.randrange(len(tr_dur))]
        pred_f = student.predict_duration_frames(cs, t_ids)
        return F.smooth_l1_loss(torch.log1p(pred_f), t_log1p, beta=0.05)

    def _dur_val() -> float:
        tot = 0.0
        for t_ids, cs, t_log1p in va_dur:
            pred_f = student.predict_duration_frames(cs, t_ids)
            tot += float(F.smooth_l1_loss(torch.log1p(pred_f), t_log1p, beta=0.05).item())
        return tot / len(va_dur)

    run_validated_polish(
        student.duration_predictor, prof.polish_dur_steps, _dur_loss, _dur_val, lr=3e-4, scale_lr_mult=3.0, grad_accum=4, eval_every=40, tag="duration"
    )


def optimize_rf_dit(
    teacher: IrodoriTTSv5,
    student: IrodoriTTSv5,
    tok: IrodoriTokenizer,
    calib: Dict[str, Any],
    prof: IrodoriProfile,
    device: torch.device,
    *,
    teacher_dac: Optional[SemanticDACVAE] = None,
) -> None:
    print(
        f"\n--- [Stage 6] RF-DiT 12 Blocks + CondModule "
        f"(attn={prof.dit_attn_mode}, mlp={prof.dit_mlp_mode}, bdry={prof.dit_bdry_mode}, adaln={prof.dit_adaln_mode}) ---"
    )
    lats = calib["latents"]
    p_texts = calib["paired_texts"]
    v_caps = calib["voice_captions"]
    s_caps = calib["style_captions"]
    rng = random.Random(404)

    dit_items = []
    with torch.no_grad():
        for i in range(min(64, len(lats))):
            z_full = lats[i].to(device)
            is_cont = (i % 5 == 0) and (z_full.shape[0] >= 40)
            if is_cont:
                split = z_full.shape[0] // 3
                pre_z = z_full[:split].unsqueeze(0)
                pre_m = torch.ones(pre_z.shape[:2], device=device, dtype=torch.bool)
                x0 = z_full[split:].unsqueeze(0)
            else:
                pre_z = pre_m = None
                x0 = z_full.unsqueeze(0)

            txt = _augment_with_tags(p_texts[i], rng)
            t_ids, t_msk = tok.encode_batch([txt], device=device)

            mode_pick = i % 4
            ref_z = ref_m = v_ids = v_msk = s_ids = s_msk = None
            if mode_pick in (0, 1):
                ref_raw = lats[(i + 7) % len(lats)].to(device)
                ref_z = ref_raw[: min(ref_raw.shape[0], 60)].unsqueeze(0)
                ref_m = torch.ones(ref_z.shape[:2], device=device, dtype=torch.bool)
            if mode_pick in (2, 3):
                v_ids, v_msk = tok.encode_voice([v_caps[i % len(v_caps)]], device=device)
            if mode_pick in (1, 2):
                s_ids, s_msk = tok.encode_style([s_caps[i % len(s_caps)]], device=device)

            cond_t = teacher.encode_conditions(
                text_ids=t_ids, text_mask=t_msk, ref_latent=ref_z, ref_mask=ref_m,
                voice_ids=v_ids, voice_mask=v_msk, style_ids=s_ids, style_mask=s_msk,
                prefix_latent=pre_z, prefix_mask=pre_m,
            )
            cond_s = student.encode_conditions(
                text_ids=t_ids, text_mask=t_msk, ref_latent=ref_z, ref_mask=ref_m,
                voice_ids=v_ids, voice_mask=v_msk, style_ids=s_ids, style_mask=s_msk,
                prefix_latent=pre_z, prefix_mask=pre_m,
            )
            dit_items.append((x0.cpu(), cond_t.to(torch.device("cpu")), cond_s.to(torch.device("cpu"))))

    tr_items = dit_items[:-8]
    va_items = dit_items[-8:]

    n_blk = len(student.blocks)
    dit_modes: Dict[str, str] = {}
    for name, m in student.cond_module.named_modules():
        if isinstance(m, nn.Linear):
            dit_modes[f"cond_module.{name}"] = prof.proj_mode
    ctx_names = ("wk_text", "wv_text", "wk_speaker", "wv_speaker", "wk_voice", "wv_voice", "wk_style", "wv_style", "wk_latent", "wv_latent")
    for bi, blk in enumerate(student.blocks):
        is_bdry = (bi == 0 or bi == n_blk - 1)
        for name, m in blk.named_modules():
            if not isinstance(m, nn.Linear):
                continue
            if "adaln" in name:
                mode = prof.dit_adaln_mode
            elif "mlp." in name:
                mode = prof.dit_bdry_mode if is_bdry else prof.dit_mlp_mode
            elif prof.dit_ctx_mode and any(cn in name for cn in ctx_names):
                mode = prof.dit_ctx_mode
            else:
                mode = prof.dit_bdry_mode if is_bdry else prof.dit_attn_mode
            dit_modes[f"blocks.{bi}.{name}"] = mode

    def _run_dit_calib():
        gen = torch.Generator(device="cpu").manual_seed(777)
        for idx, (x0_c, _, cond_s_c) in enumerate(tr_items):
            x0 = x0_c.to(device)
            cond_s = cond_s_c.to(device)
            lmask = torch.ones(x0.shape[:2], device=device, dtype=torch.bool)
            for t_val in (0.15, 0.50, 0.85):
                noise = torch.randn(x0.shape, generator=gen).to(device)
                t = torch.tensor([t_val], device=device, dtype=torch.float32)
                student.velocity((1.0 - t_val) * x0 + t_val * noise, t, cond_s, lmask)
            if idx % 3 == 0:
                drop_name = ("text", "speaker", "voice", "style")[idx % 4]
                t = torch.tensor([0.75], device=device, dtype=torch.float32)
                noise = torch.randn(x0.shape, generator=gen).to(device)
                student.velocity(0.25 * x0 + 0.75 * noise, t, cond_s.drop(drop_name), lmask)

    grams_dit = collect_linear_grams(student, list(dit_modes.keys()), _run_dit_calib)
    n_qdit = quantize_linears_e8_obq(student, dit_modes, grams_dit, prof, device=device)
    print(f"  Quantized {n_qdit} RF-DiT linears via Fused CUDA E8 OBQ")

    # Precompute fixed deterministic validation velocity probes for monotonic rollback!
    va_probes = []
    vgen = torch.Generator(device="cpu").manual_seed(999)
    with torch.no_grad():
        for x0_c, cond_t_c, cond_s_c in va_items:
            x0 = x0_c.to(device)
            ct = cond_t_c.to(device)
            cs = cond_s_c.to(device)
            lm = torch.ones(x0.shape[:2], device=device, dtype=torch.bool)
            for tv in (0.25, 0.65, 0.90):
                noise = torch.randn(x0.shape, generator=vgen).to(device)
                xt = (1.0 - tv) * x0 + tv * noise
                t = torch.tensor([tv], device=device, dtype=torch.float32)
                vt = teacher.velocity(xt, t, ct, lm).detach()
                va_probes.append((xt, t, cs, lm, vt))

    m_hf: Optional[torch.Tensor] = None
    if prof.use_hf_perceptual_polish and teacher_dac is not None:
        print("  Computing 32x32 Acoustic-Jacobian HF metric M_hf via frozen FP32 DACVAE...")
        m_hf = compute_perceptual_latent_metric(teacher_dac, lats, device, num_clips=8, damp=0.25)
        eigs = torch.linalg.eigvalsh(m_hf)
        print(f"  M_hf eig range: min={eigs[0].item():.3f}, median={eigs[16].item():.3f}, max={eigs[-1].item():.3f}")

    dit_sub = nn.ModuleList([student.cond_module, student.in_proj, student.blocks, student.out_norm, student.out_proj])

    def _dit_loss(step: int) -> torch.Tensor:
        x0_c, cond_t_c, cond_s_c = tr_items[rng.randrange(len(tr_items))]
        x0 = x0_c.to(device)
        cond_t = cond_t_c.to(device)
        cond_s = cond_s_c.to(device)
        lmask = torch.ones(x0.shape[:2], device=device, dtype=torch.bool)
        do_cfg = prof.use_hf_perceptual_polish and (rng.random() < 0.30)
        drop_name = None
        if do_cfg:
            drop_name = rng.choice(("text", "speaker", "voice", "style"))
        elif rng.random() < 0.25:
            dn = rng.choice(("text", "speaker", "voice", "style"))
            cond_t = cond_t.drop(dn)
            cond_s = cond_s.drop(dn)

        if prof.use_hf_perceptual_polish:
            # Bias heavily toward low-noise t in [0.02, 0.45] where 6-20 kHz details form!
            u = rng.uniform(0.02, 0.45) if rng.random() < 0.55 else rng.uniform(0.45, 0.995)
        else:
            u = rng.uniform(0.02, 0.995)
        t = torch.tensor([u], device=device, dtype=torch.float32)
        noise = torch.randn_like(x0)
        x_t = (1.0 - u) * x0 + u * noise
        with torch.no_grad():
            v_teacher = teacher.velocity(x_t, t, cond_t, lmask)
            if do_cfg and drop_name is not None:
                v_td = teacher.velocity(x_t, t, cond_t.drop(drop_name), lmask)
                v_t_target = v_teacher + 3.0 * (v_teacher - v_td)
            else:
                v_t_target = v_teacher

        v_student = student.velocity(x_t, t, cond_s, lmask)
        if do_cfg and drop_name is not None:
            v_sd = student.velocity(x_t, t, cond_s.drop(drop_name), lmask)
            v_s_pred = v_student + 3.0 * (v_student - v_sd)
        else:
            v_s_pred = v_student

        loss = F.mse_loss(v_s_pred, v_t_target)
        if prof.use_hf_perceptual_polish:
            dv = v_s_pred - v_t_target
            if m_hf is not None:
                loss = loss + 0.5 * ((dv @ m_hf) * dv).mean()
            if dv.shape[1] > 2:
                loss = loss + 0.5 * F.mse_loss(v_s_pred[:, 1:] - v_s_pred[:, :-1], v_t_target[:, 1:] - v_t_target[:, :-1])
            # Direct frozen FP32 DACVAE HF-MR-STFT backprop on low-noise steps
            if teacher_dac is not None and u <= 0.45 and (rng.random() < 0.35):
                x0_s = x_t - u * v_student
                x0_t = x_t - u * v_teacher
                t_len = x0_s.shape[1]
                win_f = min(50, t_len)
                s0 = rng.randrange(0, max(1, t_len - win_f + 1))
                with torch.no_grad():
                    wav_t = teacher_dac.decode(x0_t[:, s0 : s0 + win_f, :].detach())
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    wav_s = teacher_dac.decode(x0_s[:, s0 : s0 + win_f, :])
                loss = loss + 0.05 * hf_mr_stft_loss(wav_s.float(), wav_t.float(), hf_boost=4.0)
        return loss

    def _dit_val() -> float:
        tot = 0.0
        for xt, t, cs, lm, vt in va_probes:
            vs = student.velocity(xt, t, cs, lm)
            err = F.mse_loss(vs, vt)
            if m_hf is not None:
                dv = vs - vt
                err = err + 0.5 * ((dv @ m_hf) * dv).mean()
            tot += float(err.item())
        return tot / len(va_probes)

    if prof.use_hf_perceptual_polish:
        run_validated_polish(
            dit_sub, prof.polish_dit_steps, _dit_loss, _dit_val, lr=6e-5, scale_lr_mult=2.0, grad_accum=8, eval_every=60, tag="rf_dit"
        )
    else:
        run_validated_polish(
            dit_sub, prof.polish_dit_steps, _dit_loss, _dit_val, lr=3e-4, scale_lr_mult=4.0, grad_accum=4, eval_every=80, tag="rf_dit"
        )


# ---------------------------------------------------------------------------
# Physical Size Accounting & Checkpoint Saving
# ---------------------------------------------------------------------------


def cast_tiny_dense_fp16(model: nn.Module) -> None:
    """Cast remaining unquantized dense Conv1d/Linear weights (>= 4096 elems) to FP16 for compact storage."""
    for _name, m in model.named_modules():
        if isinstance(m, (SeedVQLinear, SeedVQEmbedding, QuantizedEmbedding)):
            continue
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.ConvTranspose1d)):
            if m.weight.dtype == torch.float32 and m.weight.numel() >= 4096:
                m.weight.data = m.weight.data.to(torch.float16)
                if m.bias is not None and m.bias.dtype == torch.float32:
                    m.bias.data = m.bias.data.to(torch.float16)


def compute_physical_breakdown(tts: IrodoriTTSv5, dac: SemanticDACVAE) -> Dict[str, Any]:
    def _mod_bytes(m: nn.Module) -> int:
        seen = set()
        tot = 0
        for t in list(m.parameters()) + list(m.buffers()):
            ptr = t.untyped_storage().data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            tot += int(t.numel() * t.element_size())
        return tot

    parts = {
        "dit_blocks": _mod_bytes(tts.blocks),
        "text_emb": _mod_bytes(tts.pretrained_text_backbone.tok_embeddings),
        "text_layers": _mod_bytes(tts.pretrained_text_backbone) - _mod_bytes(tts.pretrained_text_backbone.tok_embeddings),
        "caption_emb": _mod_bytes(tts.pretrained_caption_backbone.tok_embeddings),
        "caption_layers": _mod_bytes(tts.pretrained_caption_backbone) - _mod_bytes(tts.pretrained_caption_backbone.tok_embeddings),
        "speaker_encoder": _mod_bytes(tts.speaker_encoder) + _mod_bytes(tts.speaker_norm),
        "prefix_encoder": _mod_bytes(tts.prefix_encoder) + _mod_bytes(tts.prefix_norm),
        "duration_predictor": _mod_bytes(tts.duration_predictor) if tts.duration_predictor is not None else 0,
        "cond_and_projs": (
            _mod_bytes(tts.cond_module)
            + _mod_bytes(tts.text_encoder)
            + _mod_bytes(tts.caption_encoder)
            + _mod_bytes(tts.style_encoder)
            + _mod_bytes(tts.in_proj)
            + _mod_bytes(tts.out_proj)
        ),
        "dacvae": _mod_bytes(dac),
    }
    tts_tot = _mod_bytes(tts)
    dac_tot = _mod_bytes(dac)
    tot = tts_tot + dac_tot
    return {
        "tts_mb": round(tts_tot / 1e6, 2),
        "dacvae_mb": round(dac_tot / 1e6, 2),
        "total_mb": round(tot / 1e6, 2),
        "ratio_vs_fp32": round(5177.5 / (tot / 1e6), 2),
        "ratio_vs_fp16": round(2588.8 / (tot / 1e6), 2),
        "parts_mb": {k: round(v / 1e6, 2) for k, v in parts.items()},
    }


def save_compressed_checkpoint(
    tts: IrodoriTTSv5,
    dac: SemanticDACVAE,
    prof: IrodoriProfile,
    out_dir: Path,
    *,
    measure_lzma: bool = True,
) -> Dict[str, Any]:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)

    def _collect_meta(root: nn.Module) -> Dict[str, Any]:
        q_meta: Dict[str, Any] = {}
        for name, m in root.named_modules():
            if isinstance(m, SeedVQLinear):
                q_meta[name] = {
                    "type": "SeedVQLinear",
                    "in_features": m.in_features,
                    "out_features": m.out_features,
                    "has_bias": m.bias is not None,
                    "spec": {
                        "mode": m.spec.mode,
                        "bits_per_block": m.spec.bits_per_block,
                        "group_size": m.spec.group_size,
                        "use_fwht": m.spec.use_fwht,
                        "fwht_block_size": m.spec.fwht_block_size,
                        "fwht_seed": m.spec.fwht_seed,
                        "layer_salt": m.spec.layer_salt,
                        "scale_quant": m.spec.scale_quant,
                        "ecvq_lambda": m.spec.ecvq_lambda,
                    },
                }
            elif isinstance(m, SeedVQEmbedding):
                q_meta[name] = {
                    "type": "SeedVQEmbedding",
                    "num_embeddings": m.num_embeddings,
                    "embedding_dim": m.embedding_dim,
                    "padding_idx": m.padding_idx,
                    "spec": {
                        "mode": m.spec.mode,
                        "bits_per_block": m.spec.bits_per_block,
                        "group_size": m.spec.group_size,
                        "use_fwht": m.spec.use_fwht,
                        "fwht_block_size": m.spec.fwht_block_size,
                        "fwht_seed": m.spec.fwht_seed,
                        "layer_salt": m.spec.layer_salt,
                        "scale_quant": m.spec.scale_quant,
                        "ecvq_lambda": m.spec.ecvq_lambda,
                    },
                }
            elif isinstance(m, QuantizedEmbedding):
                q_meta[name] = {
                    "type": "QuantizedEmbedding",
                    "num_embeddings": m.num_embeddings,
                    "embedding_dim": m.embedding_dim,
                    "padding_idx": m.padding_idx,
                    "bits": m.bits,
                    "group_size": m.group_size,
                }
        return q_meta

    # Save float32 dense convs/linears as fp16 on disk (tiny norms/Snake alphas stay fp32)
    tts_sd = {}
    for k, v in tts.state_dict().items():
        t = v.detach().cpu().contiguous()
        if t.dtype == torch.float32 and t.numel() >= 4096 and not k.endswith(".bias"):
            t = t.to(torch.float16)
        tts_sd[k] = t
    dac_sd = {}
    for k, v in dac.state_dict().items():
        t = v.detach().cpu().contiguous()
        if t.dtype == torch.float32 and t.numel() >= 4096 and not k.endswith(".bias"):
            t = t.to(torch.float16)
        dac_sd[k] = t

    tts_sf = out_dir / "irodori_v5_kiri.safetensors"
    dac_sf = out_dir / "dacvae_kiri.safetensors"
    save_file(tts_sd, str(tts_sf))
    save_file(dac_sd, str(dac_sf))

    manifest = {
        "profile": prof.name,
        "description": prof.description,
        "model_config": tts.cfg,
        "text_encoder_config": tts.text_encoder_cfg,
        "text_bb_num_layers": len(tts.pretrained_text_backbone.layers),
        "caption_bb_num_layers": len(tts.pretrained_caption_backbone.layers),
        "text_bb_drop_layers": list(prof.text_bb_drop_layers),
        "caption_bb_drop_layers": list(prof.caption_bb_drop_layers),
        "dacvae_config": dac.config_dict(),
        "dacvae_linear_convs_min_params": 200_000,
        "tts_quant_modules": _collect_meta(tts),
        "dac_quant_modules": _collect_meta(dac),
    }
    (out_dir / "kiri_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tts_bytes = tts_sf.stat().st_size
    dac_bytes = dac_sf.stat().st_size
    info: Dict[str, Any] = {
        "tts_file_mb": round(tts_bytes / 1e6, 2),
        "dacvae_file_mb": round(dac_bytes / 1e6, 2),
        "total_file_mb": round((tts_bytes + dac_bytes) / 1e6, 2),
        "ratio_file_vs_fp32": round(5177.5 / ((tts_bytes + dac_bytes) / 1e6), 2),
        "ratio_file_vs_fp16": round(2588.8 / ((tts_bytes + dac_bytes) / 1e6), 2),
    }
    if measure_lzma:
        with tempfile.TemporaryDirectory() as td:
            tot_xz = 0
            for fp in (tts_sf, dac_sf):
                out_xz = Path(td) / (fp.name + ".xz")
                subprocess.run(["xz", "-T0", "-6", "-c", str(fp)], stdout=open(out_xz, "wb"), check=True)
                tot_xz += out_xz.stat().st_size
            info["total_lzma_mb"] = round(tot_xz / 1e6, 2)
            info["ratio_lzma_vs_fp32"] = round(5177.5 / (tot_xz / 1e6), 2)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize Irodori-TTS-v5-Small + Semantic-DACVAE with KIRI")
    parser.add_argument("--profile", action="append", default=None, help="near_lossless | hero | compact | ultra_tight")
    parser.add_argument("--out", default="/dev/shm/irodori_out")
    parser.add_argument("--model-dir", default="/models/v5_small")
    parser.add_argument("--dac-weights", default="/models/dacvae/weights.pth")
    parser.add_argument("--bench-dir", default="/bench")
    parser.add_argument("--baseline-cache", default="/dev/shm/irodori_baseline_fp32.pt")
    parser.add_argument("--no-polish", action="store_true")
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--export-bundle", default=None, help="Export optimized models to Graph IR v2 bundle dir")
    parser.add_argument("--bundle-dtype", choices=("f32", "f16"), default="f32", help="Graph IR v2 activation dtype")
    parser.add_argument("--graph-opt", default="O3", help="C++23 Graph IR opt preset/DSL ('none' to skip)")
    parser.add_argument("--target", default="auto", help="C++23 target preset or alias (auto|cpu|metal|cuda|...)")
    parser.add_argument("--runtime-device", choices=("auto", "cpu", "cuda", "metal"), default="auto", help="kiri-runtime v2 backend for verify/bench")
    parser.add_argument("--verify-bundle", action="store_true", help="Verify exported v2 bundle via BundleSession")
    parser.add_argument("--bench-bundle", action="store_true", help="Benchmark exported v2 bundle via kiri-runtime v2")
    parser.add_argument("--engine", choices=("python", "cpp"), default="python", help="Optimization engine: python | cpp (native C++23 kiri-opt)")
    parser.add_argument("--quant-effort", choices=("fast", "balanced", "max"), default="balanced", help="C++23 quantization search effort")
    parser.add_argument("--entropy-weight", type=float, default=None, help="ECVQ entropy regularization weight for C++23 E8")
    parser.add_argument("--fuse-siblings", action="store_true", help="Fuse sibling linears before quantization in C++23 mode")
    parser.add_argument("--size-budget", default=None, help="Size budget (ratio or MB/GB) for C++23 auto precision")
    parser.add_argument("--threads", type=int, default=0, help="Worker thread limit for C++23 quantization (0=auto)")
    parser.add_argument("--report-json", default=None, help="Write combined Pareto/v2 JSON report to path")
    parser.add_argument("--save-samples", default=None, help="Directory to save 7 FP32 vs KIRI comparison WAVs + spectral report")
    args = parser.parse_args()

    prof_names = args.profile if args.profile else ["hero", "compact", "ultra_tight"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    tok = IrodoriTokenizer(Path(args.model_dir) / "tokenizer")
    cases, codec_wavs = build_eval_suite(Path(args.model_dir) / "samples", args.bench_dir)

    print("Loading FP32 Teacher Irodori-TTS-v5-Small & Semantic-DACVAE + FP32 chibi-asr...")
    teacher_dac = load_semantic_dacvae(args.dac_weights, device=device, dtype=torch.float32, linear_upsample=True)
    teacher_tts = load_irodori_v5(args.model_dir, device=device, dtype=torch.float32)
    asr = load_chibi_asr("simulacra-inc/chibi-asr", device=device, dtype=torch.float32)

    calib = load_or_build_calibration_data(teacher_dac, bench_dir=args.bench_dir, device=device)
    bc_path = Path(args.baseline_cache)
    if bc_path.is_file():
        base_blob = torch.load(str(bc_path), map_location="cpu", weights_only=False)
        baseline_cache = base_blob["cache"]
    else:
        print(f"[Baseline] Generating FP32 baseline cache at {bc_path}...")
        base_sum, baseline_cache = evaluate_full(
            teacher_tts,
            teacher_dac,
            tok,
            cases,
            codec_wavs,
            asr_model=asr,
            baseline_cache=None,
            teacher_spk_encoder=teacher_tts,
            num_steps=32,
            device=device,
        )
        print("[Baseline] FP32:", json.dumps({k: v for k, v in base_sum.items() if k != "per_case_summary"}, ensure_ascii=False))
        bc_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"summary": base_sum, "cache": baseline_cache}, str(bc_path))

    results = []
    for pname in prof_names:
        if pname not in PROFILES:
            raise ValueError(f"Unknown profile {pname!r}; choices: {sorted(PROFILES)}")
        prof = PROFILES[pname]
        if args.no_polish:
            prof = IrodoriProfile(
                **{
                    **prof.__dict__,
                    "polish_dac_enc_steps": 0,
                    "polish_dac_dec_steps": 0,
                    "polish_text_steps": 0,
                    "polish_caption_steps": 0,
                    "polish_latent_enc_steps": 0,
                    "polish_dur_steps": 0,
                    "polish_dit_steps": 0,
                }
            )
        t_start = time.time()
        print(f"\n============================================================")
        print(f"RUNNING KIRI PROFILE: {prof.name} — {prof.description}")
        print(f"============================================================")

        if args.engine == "cpp":
            from kiri.optimizer import finalize_v2_bundle
            from kiri_recipes.irodori.export import build_irodori_c_opt_pipeline, export_irodori_bundle, verify_irodori_bundle

            teacher_dac.convert_large_convs_to_linear(min_params=200_000)

            broot = Path(args.export_bundle) if args.export_bundle else (out_root / f"{prof.name}_cpp_bundle")
            bdir = (broot / prof.name) if len(prof_names) > 1 and args.export_bundle else broot
            tok_json = Path(args.model_dir) / "tokenizer" / "tokenizer.json"
            pipe_spec = build_irodori_c_opt_pipeline(
                prof,
                target=args.target,
                fp16=(args.bundle_dtype == "f16"),
                fuse_siblings=args.fuse_siblings,
                quant_effort=args.quant_effort,
                size_budget=args.size_budget,
                entropy_weight=args.entropy_weight,
                threads=args.threads if args.threads > 0 else None,
            )

            def _export_iro_cpp(pair, out_dir, *, activation_dtype: str = "f32"):
                tts_m, dac_m = pair
                return export_irodori_bundle(
                    tts_m,
                    dac_m,
                    out_dir,
                    tokenizer_json_path=tok_json if tok_json.is_file() else None,
                    activation_dtype=activation_dtype,
                )

            def _verify_iro_cpp(pair, out_dir):
                tts_m, dac_m = pair
                return verify_irodori_bundle(tts_m, dac_m, out_dir, device=args.runtime_device)

            bundle_report = finalize_v2_bundle(
                (teacher_tts, teacher_dac),
                bdir,
                export_fn=_export_iro_cpp,
                verify_fn=_verify_iro_cpp,
                export_kwargs={"activation_dtype": "f32"},
                graph_opt=pipe_spec["pipeline"],
                target=pipe_spec["target"],
                runtime_device=args.runtime_device,
                verify=args.verify_bundle,
                bench=args.bench_bundle,
            )
            rec = {
                "profile": prof.name,
                "engine": "cpp",
                "elapsed_s": round(time.time() - t_start, 2),
                "pipeline_spec": pipe_spec,
                "bundle_report": bundle_report,
            }
            results.append(rec)
            (out_root / f"report_{prof.name}_cpp.json").write_text(
                json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            continue

        student_dac = optimize_dacvae(teacher_dac, calib, prof, device=device, dac_weights=args.dac_weights)
        student_tts = load_irodori_v5(args.model_dir, device=device, dtype=torch.float32)
        optimize_text_and_caption_encoders(teacher_tts, student_tts, tok, calib, prof, device=device)
        optimize_latent_encoders_and_duration(teacher_tts, student_tts, tok, calib, prof, device=device)
        optimize_rf_dit(teacher_tts, student_tts, tok, calib, prof, device=device, teacher_dac=teacher_dac)

        size_info = compute_physical_breakdown(student_tts, student_dac)
        print("\n=== IN-MEMORY PHYSICAL BREAKDOWN ===")
        print(json.dumps(size_info, indent=2))

        print("\n=== EVALUATING ALL 5 FEATURES VS FP32 BASELINE ===")
        eval_sum, student_cache = evaluate_full(
            student_tts,
            student_dac,
            tok,
            cases,
            codec_wavs,
            asr_model=asr,
            baseline_cache=baseline_cache,
            teacher_spk_encoder=teacher_tts,
            num_steps=32,
            device=device,
        )
        if args.save_samples:
            import soundfile as sf

            samp_dir = Path(args.save_samples)
            samp_dir.mkdir(parents=True, exist_ok=True)
            keep_names = [
                "design_ja_male_calm",
                "clone_official_ref1",
                "clone_with_style",
                "continuation_official",
                "tag_whisper",
                "tag_fast",
                "tag_slow",
            ]
            print("\n=== SPECTRAL BAND COMPARISON (KIRI vs FP32, 0-20 kHz) ===")
            for kn in keep_names:
                if kn not in student_cache.get("cases", {}) or kn not in baseline_cache.get("cases", {}):
                    continue
                w0 = np.asarray(baseline_cache["cases"][kn]["wav"], dtype=np.float32).reshape(-1)
                w1 = np.asarray(student_cache["cases"][kn]["wav"], dtype=np.float32).reshape(-1)
                sf.write(str(samp_dir / f"{kn}_fp32.wav"), w0, 48000)
                sf.write(str(samp_dir / f"{kn}_kiri_hero.wav"), w1, 48000)
                n_s = min(len(w0), len(w1))
                f0 = np.abs(np.fft.rfft(w0[:n_s])) ** 2
                f1 = np.abs(np.fft.rfft(w1[:n_s])) ** 2
                freqs = np.fft.rfftfreq(n_s, 1.0 / 48000)
                diffs = []
                for lo in range(0, 18, 2):
                    m = (freqs >= lo * 1000) & (freqs < (lo + 2) * 1000)
                    db = 10.0 * np.log10((f1[m].mean() + 1e-18) / (f0[m].mean() + 1e-18))
                    diffs.append(f"{lo}-{lo+2}k:{db:+.1f}dB")
                print(f"  {kn:24s} " + "  ".join(diffs))
        summary_short = {k: v for k, v in eval_sum.items() if k != "per_case_summary"}
        print(json.dumps(summary_short, indent=2, ensure_ascii=False))
        for cname, cinfo in eval_sum["per_case_summary"].items():
            print(
                f"  {cname:26s} [{cinfo['category']:12s}] dur={cinfo['pred_frames']:5.1f}f "
                f"cer={cinfo['cer']:6.3f} spk={cinfo['spk_sim']} mcd={cinfo['mcd_vs_base']} "
                f"hyp={cinfo['asr_hyp'][:36]}"
            )

        save_info = {}
        if not args.skip_save:
            save_info = save_compressed_checkpoint(
                student_tts, student_dac, prof, out_root / prof.name, measure_lzma=True
            )
            print("\n=== SAVED CHECKPOINT SIZES (with FP16 tiny dense pack) ===")
            print(json.dumps(save_info, indent=2))

        bundle_report = None
        if args.export_bundle:
            from kiri.optimizer import finalize_v2_bundle
            from kiri_recipes.irodori.export import export_irodori_bundle, verify_irodori_bundle

            broot = Path(args.export_bundle)
            bdir = (broot / prof.name) if len(prof_names) > 1 else broot
            tok_json = Path(args.model_dir) / "tokenizer" / "tokenizer.json"

            def _export_iro(pair, out_dir, *, activation_dtype: str = "f32"):
                tts_m, dac_m = pair
                return export_irodori_bundle(
                    tts_m,
                    dac_m,
                    out_dir,
                    tokenizer_json_path=tok_json if tok_json.is_file() else None,
                    activation_dtype=activation_dtype,
                )

            def _verify_iro(pair, out_dir):
                tts_m, dac_m = pair
                return verify_irodori_bundle(tts_m, dac_m, out_dir, device=args.runtime_device)

            bundle_report = finalize_v2_bundle(
                (student_tts, student_dac),
                bdir,
                export_fn=_export_iro,
                verify_fn=_verify_iro,
                export_kwargs={"activation_dtype": args.bundle_dtype},
                graph_opt=args.graph_opt,
                target=args.target,
                runtime_device=args.runtime_device,
                verify=args.verify_bundle,
                bench=args.bench_bundle,
            )

        rec = {
            "profile": prof.name,
            "elapsed_s": round(time.time() - t_start, 1),
            "size": size_info,
            "saved": save_info,
            "metrics": summary_short,
            "per_case": eval_sum["per_case_summary"],
            "bundle_report": bundle_report,
        }
        results.append(rec)
        (out_root / f"report_{prof.name}.json").write_text(
            json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        del student_tts, student_dac
        gc.collect()
        torch.cuda.empty_cache()

    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n==================== FINAL PARETO SUMMARY ====================")
    for r in results:
        m = r["metrics"]
        sv = r["saved"]
        fmb = sv.get("total_file_mb", r["size"]["total_mb"])
        rat = sv.get("ratio_file_vs_fp32", r["size"]["ratio_vs_fp32"])
        print(
            f"{r['profile']:13s} | file={fmb:5.1f} MB ({rat:4.1f}x vs FP32) "
            f"| lzma={sv.get('total_lzma_mb', '-')} MB | CER={m['rt_cer_pct']}% | Spk={m['clone_spk_cos']} "
            f"| Fast/Slow={m['fast_slow_dur_ratio']} | WhispHF={m['whisper_hf_ratio']} "
            f"| DurMAE={m['dur_mae_frames']}f | LatCos={m['e2e_lat_cos_vs_base']} | CodecSISDR={m['codec_sisdr_db']}dB"
        )



# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------

from kiri.kit import ModelAdapter, register_adapter


@register_adapter
class IrodoriTTSRecipe(ModelAdapter):
    name = "irodori-tts"
    description = "Irodori-TTS-v5-Small + Semantic-DACVAE (all 10 Graph IR v2 functions)"
    default_function = "dit_velocity_step"
    profiles = {k: {"description": v.description} for k, v in PROFILES.items()}

    def list_profiles(self):
        return sorted(PROFILES.keys())

    def load(self, ckpt, *, dac_weights=None, **kwargs):
        tts = load_irodori_v5(ckpt, device="cpu", dtype=torch.float32)
        dac_p = Path(dac_weights) if dac_weights else (Path(ckpt) / "dacvae" / "weights.pth")
        dac = load_semantic_dacvae(dac_p, device="cpu", dtype=torch.float32, linear_upsample=True)
        dac.convert_large_convs_to_linear(min_params=200_000)
        return (tts, dac)

    def default_opt_kwargs(self, profile=None):
        if not profile:
            return {}
        from kiri_recipes.irodori.export import build_irodori_c_opt_pipeline

        return build_irodori_c_opt_pipeline(profile)

    def optimize(self, model, *, profile=None, polish=False, device="auto", **kwargs):
        prof_name = profile or "clarity"
        if prof_name not in PROFILES:
            return model
        prof = copy.deepcopy(PROFILES[prof_name])
        if not polish:
            prof.polish_dac_enc_steps = 0
            prof.polish_dac_dec_steps = 0
            prof.polish_text_steps = 0
            prof.polish_caption_steps = 0
            prof.polish_latent_enc_steps = 0
            prof.polish_dur_steps = 0
            prof.polish_dit_steps = 0
        tts, dac = model
        eff_dev = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        calib = kwargs.get("calib")
        tok = kwargs.get("tokenizer")
        if calib is None or tok is None:
            raise ValueError(
                "Irodori PyTorch optimize/polish requires `calib` and `tokenizer` passed via `optimize_kwargs` "
                "(or use `kiri build irodori-tts --ckpt ... --precision ...` for Zero-SGD C++23 optimization)."
            )
        student_dac = optimize_dacvae(dac, calib, prof, device=eff_dev, dac_weights=kwargs.get("dac_weights"))
        student_tts = copy.deepcopy(tts).to(eff_dev)
        optimize_text_and_caption_encoders(tts, student_tts, tok, calib, prof, device=eff_dev)
        optimize_latent_encoders_and_duration(tts, student_tts, tok, calib, prof, device=eff_dev)
        optimize_rf_dit(tts, student_tts, tok, calib, prof, device=eff_dev, teacher_dac=dac)
        return (student_tts, student_dac)

    def export(self, model, out_dir, *, activation_dtype: str = "f32", **kwargs):
        from kiri_recipes.irodori.export import export_irodori_bundle

        tts, dac = model
        return export_irodori_bundle(tts, dac, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model, bundle_dir, *, device: str = "auto", **kwargs):
        from kiri_recipes.irodori.export import verify_irodori_bundle

        tts, dac = model
        return verify_irodori_bundle(tts, dac, bundle_dir, device=device)

    def bench_kwargs(self):
        return {"function": "dit_project_context"}


adapter = IrodoriTTSRecipe()

if __name__ == "__main__":
    main()
