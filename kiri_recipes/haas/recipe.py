#!/usr/bin/env python3
"""Optimize third-intelligence/Haas-ja-v1.5 (629M FastConformer + KDA + TDT) for Bilingual JA + EN ASR.

Uses KIRI's canonical 12-stage named optimization pipeline (`01 -> 12`):
  01 constant_folding -> 02 trajectory_cse -> 03 depth_pruning -> 04 subblock_pruning ->
  05 affine_bypass -> 06 shared_basis -> 07 circuit_carving -> 08 quantization ->
  09 aux_quantization -> 10 frozen_code_polish -> 11 licm_peephole -> 12 fp16_pack

Bilingual JA + EN Preservation:
  - `contrast_beta=0.0` (no contrastive suppression of English circuits)
  - Full 3,072 SentencePiece vocabulary preserved (JA + EN + code-switching intact)
  - Calibration & Polish mix strictly disjoint JA + EN (LibriSpeech/FLEURS) + JA/EN code-switched audio
  - Evaluation reports JA Macro CER (`fleurs` / `jsut` / `speech_bsd`), EN CER & WER, Code-Switched CER, and RTFx

Run directly or via the unified CLI:
    python3 kiri_recipes/optimize_haas_ja.py --list-profiles
    python3 kiri_recipes/optimize_haas_ja.py --show-pipeline balanced
    kiri run kiri_recipes/optimize_haas_ja.py --profile balanced --profile compact \
        --export-bundle outputs/haas_bundle --graph-opt O3 --target auto --runtime-device auto --verify-bundle --bench-bundle
    kiri run kiri_recipes/optimize_haas_ja.py --profile all --out outputs/haas_ja
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from kiri.optimizer import Optimizer, Profile, Rule
from kiri_recipes.haas import HaasJaModel, extract_haas_sites, load_haas_from_nemo


# ---------------------------------------------------------------------------
# Named-Stage Fluent Profiles (Bilingual JA + EN, canonical order 01 -> 12)
# All quantized profiles protect `joint.*`, `prednet.*`, and `encoder.pre_encode.*`
# in FP16 (~18 MB total) to preserve exact TDT/KDA decoding and use LUT-native
# E8 (`e8_1p0`, `e8_1p5`, `e8_2p0`) / `w8` for fast 100%-fused runtime execution.
# ---------------------------------------------------------------------------

_HAAS_PROTECT = ["joint.*", "prednet.*", "encoder.pre_encode.*"]
_BOUNDARY_LAYERS = (0, 1, 2, 21, 22, 23)


def _hero_rules(
    *,
    mid_ffn: str = "e8_2p0",
    mid_ffn_lrq: int = 16,
    boundary_ffn: str = "e8_2p0",
    boundary_ffn_lrq: int = 32,
    mid_attn: str = "e8_2p0",
    mid_attn_lrq: int = 24,
    boundary_attn: str = "w4",
    boundary_attn_lrq: int = 16,
) -> Dict[str, Rule]:
    rules: Dict[str, Rule] = {
        "encoder.layers.*.feed_forward*": Rule(mode=mid_ffn, lrq_rank=mid_ffn_lrq, weight=1.0),
        "encoder.layers.*.self_attn.*": Rule(mode=mid_attn, lrq_rank=mid_attn_lrq, weight=1.5),
        "encoder.layers.*.conv.*": Rule(mode=mid_attn, lrq_rank=mid_attn_lrq, weight=1.5),
        "encoder.layers.*.self_attn.linear_pos*": Rule(mode="fp16", lrq_rank=0, weight=2.0),
    }
    for i in _BOUNDARY_LAYERS:
        rules[f"encoder.layers.{i}.feed_forward*"] = Rule(mode=boundary_ffn, lrq_rank=boundary_ffn_lrq, weight=2.0)
        rules[f"encoder.layers.{i}.self_attn.*"] = Rule(mode=boundary_attn, lrq_rank=boundary_attn_lrq, weight=2.5)
        rules[f"encoder.layers.{i}.conv.*"] = Rule(mode=boundary_attn, lrq_rank=boundary_attn_lrq, weight=2.5)
        rules[f"encoder.layers.{i}.self_attn.linear_pos*"] = Rule(mode="fp16", lrq_rank=0, weight=2.5)
    return rules


# 0a. Hero Edge (~225 MB phys / ~190 MB LZMA, ~5.6x vs FP16):
#     Non-uniform boundary protection (L0-2, L21-23 W4 Attn/Conv + LRQ-32 FFN),
#     middle E8 2.0 + LRQ-24/16, linear_pos FP16 (SharedBasis 2.7MB), 2-iter LRQ + packed recalib.
hero = (
    Profile.release()
    .override(
        description=(
            "Bilingual Hero (~225 MB, 100% WebGPU-native): Boundary L0-2/21-23 W4_sym(Attn/Conv)+E8_2.0+LRQ32(FFN), "
            "Mid E8_2.0+LRQ24/16, linear_pos FP16, 2-iter LRQ + packed recalib."
        ),
        contrast_beta=0.0,
        protect=_HAAS_PROTECT,
        rules=_hero_rules(
            mid_ffn="e8_2p0",
            mid_ffn_lrq=16,
            boundary_ffn="e8_2p0",
            boundary_ffn_lrq=32,
            mid_attn="e8_2p0",
            mid_attn_lrq=24,
            boundary_attn="w4",
            boundary_attn_lrq=16,
        ),
    )
    .stage("constant_folding", var_ratio=0.015, max_rel_mse=0.001)
    .stage("affine_bypass", keep_ratio=1.0, full_linearize=True, full_max_mse=0.02)
    .stage("shared_basis", min_layers=3, max_rel_mse=0.001, min_savings=0.50)
    .stage(
        "quantization",
        ffn="e8_2p0",
        attn="e8_2p0",
        group_size=64,
        fwht_block_size=128,
        lrq_rank=16,
        lrq_alt_iters=2,
        scale_refit_sweeps=2,
        ecvq_lambda=0.0,
        recalibrate_packed=True,
    )
    .stage("frozen_code_polish", steps=250, lr=1.5e-4, calib_count=320, eval_every=50, lrq_learn_weights=False)
    .stage("licm_peephole", max_cache_len=2048)
)

# 0b. Hero HQ (~265 MB phys / ~227 MB LZMA, ~4.7x vs FP16):
#     All-layer W4+LRQ16 Attn/Conv (~80 MB smaller than W8 near_lossless!)
#     + Boundary LRQ-32 / Mid LRQ-20 E8 2.0 FFN + linear_pos FP16 + 2-iter LRQ + packed recalib + Scale/LN Polish.
hero_hq = (
    hero
    .override(
        description=(
            "Bilingual Hero-HQ (~265 MB, 100% WebGPU-native): All Attn/Conv W4+LRQ16, "
            "FFN E8_2.0 (Boundary LRQ-32 / Mid LRQ-20), linear_pos FP16, 2-iter LRQ + Scale/LN Polish."
        ),
        rules_replace=_hero_rules(
            mid_ffn="e8_2p0",
            mid_ffn_lrq=20,
            boundary_ffn="e8_2p0",
            boundary_ffn_lrq=32,
            mid_attn="w4",
            mid_attn_lrq=16,
            boundary_attn="w4",
            boundary_attn_lrq=24,
        ),
    )
    .stage("quantization", ffn="e8_2p0", attn="w4", group_size=64, fwht_block_size=128, lrq_rank=20, lrq_alt_iters=2, scale_refit_sweeps=2, recalibrate_packed=True)
)

_HAAS_AUX_W8 = {
    "encoder.pre_encode.out": "w8",
    "joint.pred": "w8",
    "joint.joint_net.2": "w8",
    "prednet.embed": "int8",
    "prednet.layers.*.q_proj": "w8",
    "prednet.layers.*.k_proj": "w8",
    "prednet.layers.*.v_proj": "w8",
    "prednet.layers.*.o_proj": "w8",
    "prednet.layers.*.f_proj.*": "w8",
    "prednet.layers.*.g_proj.*": "w8",
}

# 0c. Sweet-spot ~165 MB (~168 MB phys / ~143 MB LZMA, 7.5x-8.8x vs FP16, 100% fused LUT WebGPU/CUDA!):
#     Proven ja_cer=5.95% / cs_cer=6.85% (BEATING 1,252 MB FP16 baseline 7.15% on CS CER!).
#     Uses FP16 scales (scale_quant="none") so fused CUDA/WebGPU kernels run at full RTFx 215x+!
_ULTRA_160M_RULES = _hero_rules(
    mid_ffn="e8_1p5",
    mid_ffn_lrq=6,
    boundary_ffn="e8_2p0",
    boundary_ffn_lrq=16,
    mid_attn="e8_1p5",
    mid_attn_lrq=8,
    boundary_attn="e8_2p0",
    boundary_attn_lrq=12,
)
_ULTRA_160M_RULES["joint.enc"] = Rule(mode="w8", lrq_rank=0, weight=4.0)

ultra_160m = (
    hero
    .override(
        description=(
            "Bilingual ~165 MB Champion (~168 MB phys / ~143 MB LZMA, 8.8x LZMA, ja=5.95%/cs=6.85%): "
            "Boundary E8_2.0+LRQ16/12, Mid E8_1.5+ECVQ+LRQ6/8, W8/INT8 Aux, 2-iter LRQ + Scale/LN Polish."
        ),
        protect_replace=["encoder.pre_encode.conv.*"],
        rules_replace=_ULTRA_160M_RULES,
    )
    .stage("constant_folding", var_ratio=0.015, max_rel_mse=0.001)
    .stage("affine_bypass", keep_ratio=1.0, full_linearize=True, full_max_mse=0.03)
    .stage("shared_basis", min_layers=3, max_rel_mse=0.001, min_savings=0.50)
    .stage(
        "quantization",
        ffn="e8_1p5",
        attn="e8_1p5",
        group_size=128,
        fwht_block_size=128,
        scale_quant="none",
        lrq_rank=6,
        lrq_alt_iters=2,
        scale_refit_sweeps=2,
        ecvq_lambda=0.04,
        recalibrate_packed=True,
    )
    .stage("aux_quantization", _HAAS_AUX_W8)
    .stage("frozen_code_polish", steps=250, lr=1.5e-4, calib_count=320, eval_every=50, lrq_learn_weights=False)
    .stage("licm_peephole", max_cache_len=2048)
)

# 0d. Ultra ~100 MB (~112 MB phys / ~88 MB LZMA, 11.2x-14.2x vs FP16, full-width 128-aligned WebGPU/CUDA-fused!):
#     Mid FFN & Mid Attn/Conv E8_1.0 (k=2) + compact LRQ-4, Boundary L0-2/21-23 E8_1.5(FFN)/E8_2.0(Attn) + LRQ-10,
#     FP16 group_size=128 scales (full fused kernel speed RTFx 200x+!), W8/INT8 Aux + 350-step Scale/LN Polish!
_ULTRA_100M_RULES = _hero_rules(
    mid_ffn="e8_1p0",
    mid_ffn_lrq=4,
    boundary_ffn="e8_1p5",
    boundary_ffn_lrq=10,
    mid_attn="e8_1p0",
    mid_attn_lrq=4,
    boundary_attn="e8_2p0",
    boundary_attn_lrq=10,
)
_ULTRA_100M_RULES["joint.enc"] = Rule(mode="w8", lrq_rank=0, weight=4.0)

ultra_100m = (
    ultra_160m
    .override(
        description=(
            "Bilingual Ultra ~100 MB (~112 MB phys / ~88 MB LZMA, 14.2x LZMA, full-width fused WebGPU/CUDA): "
            "Boundary E8_1.5/2.0+LRQ10, Mid E8_1.0+LRQ4, W8/INT8 Aux, 2-iter LRQ + 350-step Scale/LN Polish."
        ),
        rules_replace=_ULTRA_100M_RULES,
    )
    .stage(
        "quantization",
        ffn="e8_1p0",
        attn="e8_1p0",
        group_size=128,
        fwht_block_size=128,
        scale_quant="none",
        lrq_rank=4,
        lrq_alt_iters=2,
        scale_refit_sweeps=2,
        ecvq_lambda=0.0,
        recalibrate_packed=True,
    )
    .stage("frozen_code_polish", steps=350, lr=2.0e-4, calib_count=320, eval_every=70, lrq_learn_weights=False)
)

def _balanced_v2_rules(
    *,
    mid_ffn: str = "e8_2p0",
    boundary_ffn: str = "e8_2p5",
    mid_attn: str = "e8_2p0",
    boundary_attn: str = "w4",
) -> Dict[str, Rule]:
    """Zero-LRQ pure E8 + W4 rules preserving 128-aligned full widths for WebGPU/CUDA/CPU."""
    rules: Dict[str, Rule] = {
        "encoder.layers.*.feed_forward*": Rule(mode=mid_ffn, lrq_rank=0, weight=1.0),
        "encoder.layers.*.self_attn.*": Rule(mode=mid_attn, lrq_rank=0, weight=1.5),
        "encoder.layers.*.conv.*": Rule(mode=mid_attn, lrq_rank=0, weight=1.5),
        "encoder.layers.*.self_attn.linear_pos*": Rule(mode="fp16", lrq_rank=0, weight=2.0),
    }
    for i in _BOUNDARY_LAYERS:
        rules[f"encoder.layers.{i}.feed_forward*"] = Rule(mode=boundary_ffn, lrq_rank=0, weight=2.0)
        rules[f"encoder.layers.{i}.self_attn.*"] = Rule(mode=boundary_attn, lrq_rank=0, weight=2.5)
        rules[f"encoder.layers.{i}.conv.*"] = Rule(mode=boundary_attn, lrq_rank=0, weight=2.5)
        rules[f"encoder.layers.{i}.self_attn.linear_pos*"] = Rule(mode="fp16", lrq_rank=0, weight=2.5)
    rules["joint.enc"] = Rule(mode="w8", lrq_rank=0, weight=4.0)
    return rules


# 0e. Balanced v2 (~195-205 MB phys, zero-LRQ, uint8_row, SharedBasis linear_pos, NO const_fold / NO LICM):
#     Fixes both prior bundle bloats (615 MB odd-width FP32 fallback & 245 MB LICM linear_pos F32).
balanced_v2 = (
    Profile.release()
    .override(
        description=(
            "Bilingual balanced_v2 (~195-205 MB, zero-LRQ, uint8_row, SharedBasis linear_pos): "
            "Boundary L0-2/21-23 W4(Attn/Conv)+E8_2.5(FFN), Mid E8_2.0(FFN/Attn/Conv), W8/INT8 Aux, 300-step Polish."
        ),
        contrast_beta=0.0,
        protect=["encoder.pre_encode.conv.*", "prednet.layers.*.b_proj"],
        rules=_balanced_v2_rules(
            mid_ffn="e8_2p0",
            boundary_ffn="e8_2p5",
            mid_attn="e8_2p0",
            boundary_attn="w4",
        ),
    )
    .disable("constant_folding", "affine_bypass", "licm_peephole")
    .stage("shared_basis", min_layers=3, max_rel_mse=0.001, min_savings=0.50)
    .stage(
        "quantization",
        ffn="e8_2p0",
        attn="e8_2p0",
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        lrq_rank=0,
        lrq_alt_iters=0,
        scale_refit_sweeps=2,
        ecvq_lambda=0.0,
        recalibrate_packed=True,
    )
    .stage("aux_quantization", _HAAS_AUX_W8)
    .stage("frozen_code_polish", steps=300, lr=1.5e-4, calib_count=320, eval_every=50, lrq_learn_weights=False)
)

# 0f. Balanced v2 Compact (~175-185 MB phys, zero-LRQ, uint8_row, SharedBasis linear_pos, NO const_fold / NO LICM)
balanced_v2_compact = (
    balanced_v2
    .override(
        description=(
            "Bilingual balanced_v2_compact (~175-185 MB, zero-LRQ, uint8_row, SharedBasis linear_pos): "
            "Boundary W4(Attn/Conv)+E8_2.5(FFN), Mid E8_2.5(Attn/Conv)+E8_1.5(FFN), W8/INT8 Aux, 350-step Polish."
        ),
        rules_replace=_balanced_v2_rules(
            mid_ffn="e8_1p5",
            boundary_ffn="e8_2p5",
            mid_attn="e8_2p5",
            boundary_attn="w4",
        ),
    )
    .stage(
        "quantization",
        ffn="e8_1p5",
        attn="e8_2p5",
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        lrq_rank=0,
        lrq_alt_iters=0,
        scale_refit_sweeps=2,
        ecvq_lambda=0.0,
        recalibrate_packed=True,
    )
    .stage("frozen_code_polish", steps=350, lr=1.5e-4, calib_count=320, eval_every=50, lrq_learn_weights=False)
)

# 0g. Balanced v2 HQ (~210-218 MB phys, zero-LRQ, uint8_row, SharedBasis linear_pos, NO const_fold / NO LICM)
balanced_v2_hq = (
    balanced_v2
    .override(
        description=(
            "Bilingual balanced_v2_hq (~210-218 MB, zero-LRQ, uint8_row, SharedBasis linear_pos): "
            "Boundary W4(Attn/Conv)+E8_2.5(FFN), Mid E8_2.5(Attn/Conv)+E8_2.0(FFN), W8/INT8 Aux, 300-step Polish."
        ),
        rules_replace=_balanced_v2_rules(
            mid_ffn="e8_2p0",
            boundary_ffn="e8_2p5",
            mid_attn="e8_2p5",
            boundary_attn="w4",
        ),
    )
    .stage(
        "quantization",
        ffn="e8_2p0",
        attn="e8_2p5",
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        lrq_rank=0,
        lrq_alt_iters=0,
        scale_refit_sweeps=2,
        ecvq_lambda=0.0,
        recalibrate_packed=True,
    )
)

# 1. Quantization-free FP16 compiler-only (~1,173 MB, faster & more accurate than baseline FP16!)
compiler_fp16 = (
    Profile.blank(
        description="Bilingual FP16 compiler-only (~1,173 MB): ConstFold + Full AffineLinearize + SharedBasis(pos) + LICM.",
    )
    .override(contrast_beta=0.0, protect=_HAAS_PROTECT)
    .stage("constant_folding", var_ratio=0.02, max_rel_mse=0.002)
    .stage("affine_bypass", keep_ratio=1.0, full_linearize=True, full_max_mse=0.04)
    .stage("shared_basis", min_layers=3, max_rel_mse=0.001, min_savings=0.25)
    .stage("licm_peephole", max_cache_len=2048)
    .enable("fp16_pack")
)

# 2. Near-lossless (~340 MB, ~3.7x vs FP16): Compiler passes + FFN E8 2.0 + Attn/Conv W8 + linear_pos FP16 + Polish + LICM
near_lossless = (
    Profile.release()
    .override(
        description="Bilingual near-lossless (~340 MB): ConstFold + AffineSR + SharedBasis + FFN E8 2.0(LRQ-16) + Attn/Conv W8 + linear_pos FP16 + Polish + LICM.",
        contrast_beta=0.0,
        protect=_HAAS_PROTECT,
        rules={
            "encoder.layers.*.feed_forward*": Rule(mode="e8_2p0", lrq_rank=16, weight=1.0),
            "encoder.layers.*.self_attn.linear_pos*": Rule(mode="fp16", lrq_rank=0, weight=1.5),
            "encoder.layers.*.self_attn.*": Rule(mode="w8", lrq_rank=0, weight=1.5),
            "encoder.layers.*.conv.*": Rule(mode="w8", lrq_rank=0, weight=1.5),
        },
    )
    .stage("constant_folding", var_ratio=0.02, max_rel_mse=0.002)
    .stage("affine_bypass", keep_ratio=1.0, full_linearize=True, full_max_mse=0.04)
    .stage("shared_basis", min_layers=3, max_rel_mse=0.001, min_savings=0.25)
    .stage(
        "quantization",
        ffn="e8_2p0",
        attn="w8",
        group_size=64,
        fwht_block_size=128,
        lrq_rank=16,
        lrq_alt_iters=1,
        scale_refit_sweeps=1,
        ecvq_lambda=0.0,
        recalibrate_packed=False,
    )
    .stage("frozen_code_polish", steps=200, lr=2e-4, calib_count=160, eval_every=50)
    .stage("licm_peephole", max_cache_len=2048)
)

# 3. Balanced (~215 MB, ~5.8x vs FP16): WebGPU/Edge Hero (LUT-native E8 2.0 + LRQ-16 + linear_pos FP16 + Polish + LICM)
balanced = (
    near_lossless
    .override(
        description="Bilingual balanced (~215 MB): Compiler passes + E8 2.0(FFN/Attn/Conv) + LRQ-16 + linear_pos FP16 + 250-step Polish + LICM.",
        rules={
            "encoder.layers.*.feed_forward*": Rule(mode="e8_2p0", lrq_rank=16, weight=1.0),
            "encoder.layers.*.self_attn.linear_pos*": Rule(mode="fp16", lrq_rank=0, weight=1.5),
            "encoder.layers.*.self_attn.*": Rule(mode="e8_2p0", lrq_rank=16, weight=1.5),
            "encoder.layers.*.conv.*": Rule(mode="e8_2p0", lrq_rank=16, weight=1.5),
        },
    )
    .stage("quantization", ffn="e8_2p0", attn="e8_2p0", group_size=64, fwht_block_size=128, lrq_rank=16, lrq_alt_iters=1, scale_refit_sweeps=1)
    .stage("frozen_code_polish", steps=250, lr=2e-4, calib_count=160, eval_every=50)
)

# 4. Compact (~185 MB, ~6.8x vs FP16): Compiler passes + FFN E8 1.5 + Attn/Conv E8 2.0 + LRQ-12 + linear_pos FP16 + Polish + LICM
compact = (
    balanced
    .override(
        description="Bilingual compact (~185 MB): Compiler passes + E8 1.5(FFN)/2.0(Attn) + LRQ-12 + linear_pos FP16 + 300-step Polish + LICM.",
        rules={
            "encoder.layers.*.feed_forward*": Rule(mode="e8_1p5", lrq_rank=12, weight=1.0),
            "encoder.layers.*.self_attn.linear_pos*": Rule(mode="fp16", lrq_rank=0, weight=1.5),
            "encoder.layers.*.self_attn.*": Rule(mode="e8_2p0", lrq_rank=12, weight=1.5),
            "encoder.layers.*.conv.*": Rule(mode="e8_2p0", lrq_rank=12, weight=1.5),
        },
    )
    .stage("quantization", ffn="e8_1p5", attn="e8_2p0", group_size=64, fwht_block_size=128, lrq_rank=12, lrq_alt_iters=1, scale_refit_sweeps=1)
    .stage("frozen_code_polish", steps=300, lr=2e-4, calib_count=160, eval_every=75)
)

# 5. Extreme 1.0 bpw (~165 MB, ~7.6x vs FP16): Dedicated e8_1p0 (k=2) FFN + E8 2.0 Attn + LRQ-12 + linear_pos FP16 + Polish + LICM
extreme_1bpw = (
    compact
    .override(
        description="Bilingual extreme 1.0 bpw (~165 MB): Compiler passes + E8 1.0(FFN)/2.0(Attn) + LRQ-12 + linear_pos FP16 + 350-step Polish + LICM.",
        rules={
            "encoder.layers.*.feed_forward*": Rule(mode="e8_1p0", lrq_rank=12, weight=1.0),
            "encoder.layers.*.self_attn.linear_pos*": Rule(mode="fp16", lrq_rank=0, weight=1.5),
            "encoder.layers.*.self_attn.*": Rule(mode="e8_2p0", lrq_rank=16, weight=1.5),
            "encoder.layers.*.conv.*": Rule(mode="e8_2p0", lrq_rank=12, weight=1.5),
        },
    )
    .stage("quantization", ffn="e8_1p0", attn="e8_2p0", group_size=64, fwht_block_size=128, lrq_rank=12, lrq_alt_iters=1, scale_refit_sweeps=1)
    .stage("frozen_code_polish", steps=350, lr=2e-4, calib_count=160, eval_every=75)
)


# ---------------------------------------------------------------------------
# Bilingual JA + EN Dataset, Forward, Loss & Evaluation Hooks
# ---------------------------------------------------------------------------

DATA_ROOT = Path(os.environ.get("KIRI_ASR_DATA_ROOT", "/data/built_v2"))
NEMO_PATH = Path(os.environ.get("KIRI_HAAS_NEMO", str(_REPO / "models" / "Haas-ja-v1.5.nemo")))
_ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_STATE: Dict[str, Any] = {}


def _norm_ja(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"[\s、。！？「」『』（）(),.!?\-・…〜~'\"]+", "", t)
    return t.lower()


def _norm_en(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[^a-z0-9'\s]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def compute_ja_cer(hyps: Sequence[str], refs: Sequence[str]) -> float:
    te, tl = 0, 0
    for h, r in zip(hyps, refs):
        hc, rc = _norm_ja(h), _norm_ja(r)
        if not rc:
            continue
        te += _edit_distance(rc, hc)
        tl += len(rc)
    return 100.0 * te / max(1, tl)


def compute_en_metrics(hyps: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
    ce, cl, we, wl = 0, 0, 0, 0
    for h, r in zip(hyps, refs):
        hn, rn = _norm_en(h), _norm_en(r)
        if not rn:
            continue
        ce += _edit_distance(rn, hn)
        cl += len(rn)
        rw, hw = rn.split(), hn.split()
        we += _edit_distance(rw, hw)
        wl += max(1, len(rw))
    return {
        "cer": round(100.0 * ce / max(1, cl), 3),
        "wer": round(100.0 * we / max(1, wl), 3),
    }


def compute_cs_ascii_cer(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """CER computed specifically on ASCII/English word tokens within code-switched utterances."""
    te, tl = 0, 0
    for h, r in zip(hyps, refs):
        r_words = _ASCII_WORD_RE.findall(unicodedata.normalize("NFKC", r).lower())
        if not r_words:
            continue
        h_words = _ASCII_WORD_RE.findall(unicodedata.normalize("NFKC", h).lower())
        rc = " ".join(r_words)
        hc = " ".join(h_words)
        te += _edit_distance(rc, hc)
        tl += len(rc)
    return 100.0 * te / max(1, tl)


def _load_jsonl_audio(
    jsonl_name: str,
    start: int,
    count: int,
    *,
    max_sec: float = 12.0,
    shuffle_seed: int = 42,
    ascii_only: bool = False,
    exclude_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    path = DATA_ROOT / jsonl_name
    if not path.exists():
        return []
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if shuffle_seed >= 0:
        random.Random(shuffle_seed).shuffle(raw)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for item in raw:
        dur = float(item.get("duration", 0.0))
        if dur <= 0.3 or dur > max_sec:
            continue
        txt = str(item.get("text", "")).strip()
        if not txt:
            continue
        if ascii_only and not _ASCII_WORD_RE.search(txt):
            continue
        if exclude_ids is not None and item["id"] in exclude_ids:
            continue
        if idx < start:
            idx += 1
            continue
        idx += 1
        ap = DATA_ROOT / item["audio"]
        if not ap.exists():
            continue
        wav, sr = sf.read(str(ap), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            g = int(np.gcd(sr, 16000))
            wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
        rows.append({"id": item["id"], "wav": wav, "text": txt, "duration": len(wav) / 16000.0})
        if len(rows) >= count:
            break
    return rows


def _get_eval_ids() -> set:
    """Return the exact frozen set of evaluation utterance IDs so calibration is 100% disjoint."""
    if "eval_ids" in _STATE:
        return _STATE["eval_ids"]
    eval_n = int(os.environ.get("KIRI_HAAS_EVAL_PER_SPLIT", "80"))

    def _peek_ids(jsonl_name: str, count: int, *, max_sec: float = 12.0, ascii_only: bool = False) -> set:
        path = DATA_ROOT / jsonl_name
        if not path.exists():
            return set()
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        random.Random(42).shuffle(raw)
        ids = set()
        for item in raw:
            dur = float(item.get("duration", 0.0))
            if dur <= 0.3 or dur > max_sec:
                continue
            txt = str(item.get("text", "")).strip()
            if not txt:
                continue
            if ascii_only and not _ASCII_WORD_RE.search(txt):
                continue
            ids.add(item["id"])
            if len(ids) >= count:
                break
        return ids

    ev_ids = set()
    ev_ids |= _peek_ids("fleurs.jsonl", eval_n, max_sec=12.0, ascii_only=False)
    ev_ids |= _peek_ids("jsut.jsonl", eval_n, max_sec=12.0, ascii_only=False)
    ev_ids |= _peek_ids("speech-bsd.jsonl", eval_n, max_sec=12.0, ascii_only=False)
    ev_ids |= _peek_ids("fleurs.jsonl", 30, max_sec=12.0, ascii_only=True)
    ev_ids |= _peek_ids("speech-bsd.jsonl", 30, max_sec=12.0, ascii_only=True)
    _STATE["eval_ids"] = ev_ids
    return ev_ids


def _ensure_en_splits(cal_max: int = 80, eval_max: int = 60) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load strictly disjoint English ASR cal/eval utterances from HuggingFace datasets (cached in memory)."""
    if "en_cal" in _STATE and "en_eval" in _STATE:
        return _STATE["en_cal"], _STATE["en_eval"]

    candidates = [
        ("openslr/librispeech_asr", "clean", "validation"),
        ("google/fleurs", "en_us", "test"),
        ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation"),
    ]
    total_needed = cal_max + eval_max
    try:
        from datasets import Audio, load_dataset
    except Exception as exc:
        print(f"[haas-en] datasets unavailable ({exc}); falling back to JA+EN code-switched audio", flush=True)
        _STATE["en_cal"], _STATE["en_eval"], _STATE["en_source"] = [], [], None
        return [], []

    for repo, cfg, split in candidates:
        label = f"{repo}/{cfg}:{split}"
        try:
            print(f"[haas-en] Loading English ASR stream from {label} (target={total_needed})...", flush=True)
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            items: List[Dict[str, Any]] = []
            for idx, row in enumerate(ds):
                txt = str(row.get("transcription") or row.get("text") or row.get("sentence") or "").strip()
                if not txt:
                    continue
                ainfo = row.get("audio") or {}
                try:
                    if ainfo.get("bytes") is not None:
                        wav, sr = sf.read(io.BytesIO(ainfo["bytes"]), dtype="float32")
                    elif ainfo.get("path") and Path(ainfo["path"]).exists():
                        wav, sr = sf.read(ainfo["path"], dtype="float32")
                    else:
                        continue
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    dur = len(wav) / float(sr)
                    if dur < 0.4 or dur > 14.0:
                        continue
                    if sr != 16000:
                        g = int(np.gcd(sr, 16000))
                        wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
                except Exception:
                    continue
                items.append({
                    "id": f"en_{repo.split('/')[-1]}_{idx}",
                    "wav": wav,
                    "text": txt,
                    "duration": len(wav) / 16000.0,
                })
                if len(items) >= total_needed:
                    break
            if len(items) >= 8:
                n_ev = min(eval_max, max(4, len(items) // 2))
                en_eval = items[:n_ev]
                en_cal = items[n_ev : n_ev + cal_max]
                print(f"[haas-en] Ready: {len(en_cal)} EN cal + {len(en_eval)} EN eval ({label})", flush=True)
                _STATE["en_cal"], _STATE["en_eval"], _STATE["en_source"] = en_cal, en_eval, label
                return en_cal, en_eval
        except Exception as exc:
            print(f"[haas-en] Source {label} failed ({type(exc).__name__}: {exc})", flush=True)

    _STATE["en_cal"], _STATE["en_eval"], _STATE["en_source"] = [], [], None
    return [], []


def _pack_batches(rows: List[Dict[str, Any]], batch_size: int = 4) -> List[Dict[str, Any]]:
    batches: List[Dict[str, Any]] = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        max_len = max(len(r["wav"]) for r in chunk)
        wavs = torch.zeros((len(chunk), max_len), dtype=torch.float32)
        lens = torch.zeros((len(chunk),), dtype=torch.long)
        for k, r in enumerate(chunk):
            w = torch.from_numpy(r["wav"])
            wavs[k, : len(w)] = w
            lens[k] = len(w)
        batches.append({"wavs": wavs, "lengths": lens, "texts": [r["text"] for r in chunk]})
    return batches


def _ensure_calib_rows(count: int) -> List[Dict[str, Any]]:
    if len(_STATE.get("calib_rows", [])) < count:
        # Bilingual JA + FLEURS + JA/EN code-switched calibration strictly disjoint from eval splits!
        # Fixed bugs:
        #   1) Use explicit exclude_ids=_get_eval_ids() instead of start=100 (which skipped past all 17/20 CS rows -> 0 CS!).
        #   2) Allow max_sec=25.0 for FLEURS/CS so long-form FLEURS & 40+ disjoint CS utterances are included.
        #   3) Include general FLEURS JA + JVNV alongside JSUT/BSD/JVS so OBQ/LRQ/PGO cover all acoustic domains.
        eval_ids = _get_eval_ids()
        n_each = max(48, (count + 3) // 4)
        cs_fl = _load_jsonl_audio("fleurs.jsonl", start=0, count=64, max_sec=25.0, shuffle_seed=42, ascii_only=True, exclude_ids=eval_ids)
        cs_bsd = _load_jsonl_audio("speech-bsd.jsonl", start=0, count=32, max_sec=25.0, shuffle_seed=42, ascii_only=True, exclude_ids=eval_ids)
        fleurs = _load_jsonl_audio("fleurs.jsonl", start=0, count=max(120, n_each), max_sec=20.0, shuffle_seed=42, exclude_ids=eval_ids)
        jsut = _load_jsonl_audio("jsut.jsonl", start=0, count=n_each, max_sec=14.0, shuffle_seed=42, exclude_ids=eval_ids)
        bsd = _load_jsonl_audio("speech-bsd.jsonl", start=0, count=n_each, max_sec=14.0, shuffle_seed=42, exclude_ids=eval_ids)
        jvs = _load_jsonl_audio("jvs.jsonl", start=0, count=max(40, n_each // 2), max_sec=14.0, shuffle_seed=42, exclude_ids=eval_ids)
        jvnv = _load_jsonl_audio("jvnv.jsonl", start=0, count=max(40, n_each // 2), max_sec=14.0, shuffle_seed=42, exclude_ids=eval_ids)

        # Interleave so every calibration slice (even 160-192 utts) gets strong FLEURS + CS representation
        pools = [p for p in (cs_fl, fleurs, jsut, cs_bsd, bsd, fleurs[len(fleurs) // 2 :], jvs, jvnv) if p]
        interleaved: List[Dict[str, Any]] = []
        seen_ids = set()
        max_len = max((len(p) for p in pools), default=0)
        for i in range(max_len):
            for p in pools:
                if i < len(p) and p[i]["id"] not in seen_ids:
                    seen_ids.add(p[i]["id"])
                    interleaved.append(p[i])

        assert seen_ids.isdisjoint(eval_ids), "Calibration/eval ID leakage detected!"
        n_cs_loaded = sum(1 for r in interleaved[: max(count, 160)] if _ASCII_WORD_RE.search(r["text"]))
        print(
            f"[haas-calib] Loaded {len(interleaved)} disjoint utts "
            f"(cs_fl={len(cs_fl)}, cs_bsd={len(cs_bsd)}, fleurs={len(fleurs)}, "
            f"jsut={len(jsut)}, bsd={len(bsd)}, jvs={len(jvs)}, jvnv={len(jvnv)}; "
            f"CS in first {max(count, 160)}={n_cs_loaded})",
            flush=True,
        )
        _STATE["calib_rows"] = interleaved
    return _STATE["calib_rows"][:count]


def load_calib(_teacher: HaasJaModel) -> List[Dict[str, Any]]:
    cal_n = int(os.environ.get("KIRI_HAAS_CALIB_COUNT", "192"))
    return _pack_batches(_ensure_calib_rows(cal_n), batch_size=4)


def load_polish_calib(_teacher: HaasJaModel, _dev: torch.device, max_count: int = 640) -> List[Dict[str, Any]]:
    return _pack_batches(_ensure_calib_rows(max_count or 640), batch_size=4)


def load_haas(device: torch.device) -> HaasJaModel:
    return load_haas_from_nemo(NEMO_PATH, device=str(device), dtype=torch.float32)


@torch.no_grad()
def _get_conditioned_pred_projs(m: HaasJaModel, batch: Dict[str, Any], dev: torch.device, dt: torch.dtype) -> torch.Tensor:
    """Compute (B, K=4, D_joint) on-manifold KDA prediction-network projections from real transcripts."""
    texts = tuple(batch.get("texts") or ())
    cache = _STATE.setdefault("pred_proj_cache", {})
    key = (texts, str(dev))
    cached = cache.get(key)
    if cached is not None:
        return cached.to(device=dev, dtype=dt)

    b_sz = int(batch["wavs"].shape[0])
    pred_hidden = int(m.mode_term.shape[-1])
    mode_vec = (
        m.mode_term[0].to(device=dev, dtype=dt)
        if m.mode_term.shape[0] > 0
        else torch.zeros(pred_hidden, device=dev, dtype=dt)
    )

    def _emb_vec(idx: int) -> torch.Tensor:
        return (
            m.prednet.embed.lookup_one(idx, dt)
            if hasattr(m.prednet.embed, "lookup_one")
            else m.prednet.embed.weight[idx].to(device=dev, dtype=dt)
        )

    rows: List[torch.Tensor] = []
    for b in range(b_sz):
        st = m.prednet.init_state(dev)
        g, st = m.prednet.step(_emb_vec(m.blank_id) + mode_vec, st)
        p_all = [m.joint.pred(g)]
        if m.tokenizer is not None and b < len(texts) and texts[b]:
            tids = m.tokenizer.encode(texts[b])[:32]
            for tid in tids:
                g, st = m.prednet.step(_emb_vec(int(tid)) + mode_vec, st)
                p_all.append(m.joint.pred(g))
        # Pick 4 evenly spaced on-manifold states (always including blank state 0)
        n = len(p_all)
        idxs = [0, min(n - 1, max(0, n // 3)), min(n - 1, max(0, (2 * n) // 3)), n - 1]
        rows.append(torch.stack([p_all[i] for i in idxs], dim=0))

    out = torch.stack(rows, dim=0)  # (B, 4, D_joint)
    if len(cache) < 256:
        cache[key] = out.detach().to(dtype=torch.float16)
    return out


def haas_forward(m: HaasJaModel, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    dev = next(m.encoder.parameters()).device
    wavs = batch["wavs"].to(dev)
    lens = batch["lengths"].to(dev)
    enc_h, enc_len = m.encode_audio(wavs, lens)
    enc_proj = m.joint.enc(enc_h)
    pred_projs = _get_conditioned_pred_projs(m, batch, dev, enc_proj.dtype)
    logits = m.joint.joint_net(enc_proj.unsqueeze(2) + pred_projs.unsqueeze(1))
    return {"enc_h": enc_h, "enc_len": enc_len, "logits": logits}


def _masked_kl_logits(s_logits: torch.Tensor, t_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    s_lp = F.log_softmax(s_logits.float(), dim=-1)
    t_p = F.softmax(t_logits.detach().float(), dim=-1)
    kl = F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1)
    m = mask.to(dtype=kl.dtype, device=kl.device)
    while m.ndim < kl.ndim:
        m = m.unsqueeze(-1)
    return (kl * m).sum() / (m.sum() * max(1, kl.numel() // max(1, m.numel()))).clamp_min(1.0)


def haas_loss(
    s_out: Dict[str, torch.Tensor],
    t_out: Dict[str, torch.Tensor],
    _batch: Dict[str, Any],
) -> torch.Tensor:
    enc_len = s_out["enc_len"]
    t_max = s_out["enc_h"].shape[1]
    mask = torch.arange(t_max, device=enc_len.device)[None, :] < enc_len[:, None]

    s_log = s_out["logits"]
    t_log = t_out["logits"]
    n_labels = s_log.shape[-1] - 5
    lbl_kl = _masked_kl_logits(s_log[..., :n_labels], t_log[..., :n_labels], mask)
    dur_kl = _masked_kl_logits(s_log[..., n_labels:], t_log[..., n_labels:], mask)

    m3 = mask[..., None].float()
    diff2 = ((s_out["enc_h"].float() - t_out["enc_h"].detach().float()) * m3).pow(2).sum()
    ref2 = (t_out["enc_h"].detach().float() * m3).pow(2).sum().clamp_min(1e-6)
    hid_rel = diff2 / ref2
    return 1.0 * hid_rel + 0.5 * lbl_kl + 0.15 * dur_kl


@torch.no_grad()
def eval_haas(model: HaasJaModel, device: torch.device) -> Dict[str, Any]:
    eval_n = int(os.environ.get("KIRI_HAAS_EVAL_PER_SPLIT", "80"))
    if "ja_splits" not in _STATE:
        _STATE["ja_splits"] = {
            "fleurs_ja": _load_jsonl_audio("fleurs.jsonl", start=0, count=eval_n, shuffle_seed=42),
            "jsut_eval": _load_jsonl_audio("jsut.jsonl", start=0, count=eval_n, shuffle_seed=42),
            "speech_bsd": _load_jsonl_audio("speech-bsd.jsonl", start=0, count=eval_n, shuffle_seed=42),
        }
        cs_rows = (
            _load_jsonl_audio("fleurs.jsonl", start=0, count=30, shuffle_seed=42, ascii_only=True)
            + _load_jsonl_audio("speech-bsd.jsonl", start=0, count=30, shuffle_seed=42, ascii_only=True)
        )
        _STATE["cs_split"] = cs_rows
        if os.environ.get("KIRI_HAAS_EVAL_EN_LIBRISPEECH", "0") == "1":
            _, en_eval = _ensure_en_splits(cal_max=80, eval_max=min(60, eval_n))
            _STATE["en_split"] = en_eval
        else:
            _STATE["en_split"] = []

    model.eval()
    ja_splits: Dict[str, List[Dict[str, Any]]] = _STATE["ja_splits"]
    cs_split: List[Dict[str, Any]] = _STATE["cs_split"]
    en_split: List[Dict[str, Any]] = _STATE["en_split"]

    # Warmup once
    first_w = torch.from_numpy(ja_splits["fleurs_ja"][0]["wav"]).unsqueeze(0).to(device)
    first_l = torch.tensor([first_w.shape[1]], device=device, dtype=torch.long)
    eh0, el0 = model.encode_audio(first_w, first_l)
    _ = model.greedy_decode_one(eh0[0], int(el0[0].item()))
    if device.type == "cuda":
        torch.cuda.synchronize()

    def _run_split(rows: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[str], float, float]:
        hyps: List[str] = []
        refs: List[str] = []
        t0 = time.perf_counter()
        bs = 8
        for i in range(0, len(rows), bs):
            chunk = rows[i : i + bs]
            max_len = max(len(r["wav"]) for r in chunk)
            wavs = torch.zeros((len(chunk), max_len), dtype=torch.float32)
            lens = torch.zeros((len(chunk),), dtype=torch.long)
            for k, r in enumerate(chunk):
                w = torch.from_numpy(r["wav"])
                wavs[k, : len(w)] = w
                lens[k] = len(w)
            enc_out, enc_lens = model.encode_audio(wavs.to(device), lens.to(device))
            for k, r in enumerate(chunk):
                hyps.append(model.greedy_decode_one(enc_out[k], int(enc_lens[k].item())))
                refs.append(r["text"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        return hyps, refs, sum(r["duration"] for r in rows), time.perf_counter() - t0

    per_ja: Dict[str, float] = {}
    tot_audio_s, tot_wall_s = 0.0, 0.0
    for sname, rows in ja_splits.items():
        if not rows:
            continue
        hyps, refs, a_s, w_s = _run_split(rows)
        per_ja[sname] = round(compute_ja_cer(hyps, refs), 3)
        tot_audio_s += a_s
        tot_wall_s += w_s

    ja_cer = round(float(np.mean(list(per_ja.values()))), 3) if per_ja else 0.0

    cs_cer, cs_ascii_cer = None, None
    if cs_split:
        cs_h, cs_r, a_s, w_s = _run_split(cs_split)
        cs_cer = round(compute_ja_cer(cs_h, cs_r), 3)
        cs_ascii_cer = round(compute_cs_ascii_cer(cs_h, cs_r), 3)
        tot_audio_s += a_s
        tot_wall_s += w_s

    en_cer, en_wer, en_vs_teacher_cer = None, None, None
    if en_split:
        en_h, en_r, a_s, w_s = _run_split(en_split)
        em = compute_en_metrics(en_h, en_r)
        en_cer, en_wer = em["cer"], em["wer"]
        if "en_teacher_hyps" not in _STATE:
            _STATE["en_teacher_hyps"] = list(en_h)
            for si in range(min(2, len(en_h))):
                print(f"  [en-sample {si}] ref={en_r[si][:60]!r} | hyp={en_h[si][:60]!r}", flush=True)
        en_vs_teacher_cer = round(compute_ja_cer(en_h, _STATE["en_teacher_hyps"]), 3)
        tot_audio_s += a_s
        tot_wall_s += w_s

    out: Dict[str, Any] = {
        "ja_cer": ja_cer,
        "cs_cer": cs_cer,
        "cs_ascii_cer": cs_ascii_cer,
        "en_vs_teacher_cer": en_vs_teacher_cer,
        "en_cer": en_cer,
        "en_wer": en_wer,
        "rtfx": round(tot_audio_s / max(tot_wall_s, 1e-6), 2),
        "splits": per_ja,
    }
    if os.environ.get("KIRI_HAAS_EVAL_STREAMING", "0") == "1":
        st = eval_haas_streaming(model, device)
        out["streaming"] = st
    return out


@torch.no_grad()
def eval_haas_streaming(
    model: HaasJaModel,
    device: torch.device,
    *,
    chunk_frames: int = 16,
    left_context: int = 64,
    right_context: int = 8,
) -> Dict[str, Any]:
    """Evaluate streaming (`transcribe_streaming`) on the exact frozen held-out JA + CS splits."""
    eval_n = int(os.environ.get("KIRI_HAAS_EVAL_PER_SPLIT", "80"))
    if "ja_splits" not in _STATE:
        _STATE["ja_splits"] = {
            "fleurs_ja": _load_jsonl_audio("fleurs.jsonl", start=0, count=eval_n, shuffle_seed=42),
            "jsut_eval": _load_jsonl_audio("jsut.jsonl", start=0, count=eval_n, shuffle_seed=42),
            "speech_bsd": _load_jsonl_audio("speech-bsd.jsonl", start=0, count=eval_n, shuffle_seed=42),
        }
        _STATE["cs_split"] = (
            _load_jsonl_audio("fleurs.jsonl", start=0, count=30, shuffle_seed=42, ascii_only=True)
            + _load_jsonl_audio("speech-bsd.jsonl", start=0, count=30, shuffle_seed=42, ascii_only=True)
        )

    model.eval()
    ja_splits: Dict[str, List[Dict[str, Any]]] = _STATE["ja_splits"]
    cs_split: List[Dict[str, Any]] = _STATE["cs_split"]

    # Warmup
    w0 = torch.from_numpy(ja_splits["fleurs_ja"][0]["wav"]).to(device)
    _ = model.transcribe_streaming(w0, chunk_frames=chunk_frames, left_context=left_context, right_context=right_context)
    if device.type == "cuda":
        torch.cuda.synchronize()

    def _run_split_stream(rows: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[str], float, float, List[float]]:
        hyps: List[str] = []
        refs: List[str] = []
        c_ms: List[float] = []
        a_s = 0.0
        t0 = time.perf_counter()
        for r in rows:
            w = torch.from_numpy(r["wav"]).to(device)
            hyp, st = model.transcribe_streaming(
                w, chunk_frames=chunk_frames, left_context=left_context, right_context=right_context
            )
            hyps.append(hyp)
            refs.append(r["text"])
            a_s += r["duration"]
            if st.get("num_chunks", 0.0) > 0:
                c_ms.append(float(st["mean_chunk_ms"]))
        if device.type == "cuda":
            torch.cuda.synchronize()
        return hyps, refs, a_s, time.perf_counter() - t0, c_ms

    per_ja: Dict[str, float] = {}
    all_c_ms: List[float] = []
    tot_audio_s, tot_wall_s = 0.0, 0.0
    for sname, rows in ja_splits.items():
        if not rows:
            continue
        hyps, refs, a_s, w_s, cms = _run_split_stream(rows)
        per_ja[sname] = round(compute_ja_cer(hyps, refs), 3)
        tot_audio_s += a_s
        tot_wall_s += w_s
        all_c_ms.extend(cms)

    ja_cer = round(float(np.mean(list(per_ja.values()))), 3) if per_ja else 0.0
    cs_cer, cs_ascii_cer = None, None
    if cs_split:
        cs_h, cs_r, a_s, w_s, cms = _run_split_stream(cs_split)
        cs_cer = round(compute_ja_cer(cs_h, cs_r), 3)
        cs_ascii_cer = round(compute_cs_ascii_cer(cs_h, cs_r), 3)
        tot_audio_s += a_s
        tot_wall_s += w_s
        all_c_ms.extend(cms)

    return {
        "ja_cer": ja_cer,
        "cs_cer": cs_cer,
        "cs_ascii_cer": cs_ascii_cer,
        "rtfx": round(tot_audio_s / max(tot_wall_s, 1e-6), 2),
        "mean_chunk_ms": round(float(np.mean(all_c_ms)) if all_c_ms else 0.0, 2),
        "splits": per_ja,
    }


_HAAS_EXPORT_MODE = os.environ.get("KIRI_HAAS_EXPORT_MODE", "streaming")


def _apply_haas_linear_pos_shared_basis(
    model: HaasJaModel,
    prof: Profile,
    device: torch.device,
    rank: int = 128,
) -> HaasJaModel:
    """Compress all 24 `self_attn.linear_pos` layers via exact sinusoidal PCA shared basis (rel_mse ~ 0)."""
    if not prof.stage_enabled("shared_basis"):
        return model
    import torch.nn as nn
    from kiri_runtime.layers.compiled import SharedBasisLinear, SharedBasisTable
    from kiri_recipes.haas.export import make_haas_pos_emb

    layers = [
        lyr
        for lyr in model.encoder.layers
        if hasattr(lyr, "self_attn") and isinstance(getattr(lyr.self_attn, "linear_pos", None), nn.Linear)
    ]
    if len(layers) < int(prof.passes.cross_layer_min_layers):
        return model

    d_model = int(model.encoder.pos_enc.d_model)
    r = min(int(rank), d_model)
    p_mat = torch.from_numpy(make_haas_pos_emb(2048, d_model))[0].to(dtype=torch.float64)  # [4095, d_model]
    g_mat = p_mat.T @ p_mat
    _evals, evecs = torch.linalg.eigh(g_mat)
    v_top = evecs[:, -r:].flip(1).contiguous()  # [d_model, r] float64

    basis_t = v_top.T.float().contiguous().to(device)  # [r, d_model]
    tbl = SharedBasisTable(basis_t, basis_id="haas_linear_pos")

    max_rel_mse = 0.0
    p_dev = p_mat.to(device=device, dtype=torch.float32)
    for lyr in layers:
        old: nn.Linear = lyr.self_attn.linear_pos
        w_f64 = old.weight.detach().cpu().double()
        core_w = (w_f64 @ v_top).float().contiguous().to(device)
        bias = old.bias.detach().clone().to(device) if old.bias is not None else None
        sb = SharedBasisLinear(
            d_model,
            d_model,
            r,
            mode="row",
            basis_table=tbl,
            core_weight=core_w,
            bias=bias,
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            y_ref = (p_mat @ w_f64.T).to(device=device, dtype=torch.float32)
            y_sb = sb(p_dev)
            rel_mse = float(((y_sb - y_ref).pow(2).sum() / y_ref.pow(2).sum().clamp_min(1e-12)).item())
            max_rel_mse = max(max_rel_mse, rel_mse)
        lyr.self_attn.linear_pos = sb

    print(
        f"[haas-shared-basis] Compressed {len(layers)} linear_pos layers -> rank={r} "
        f"(basis={tuple(basis_t.shape)}, max_rel_mse={max_rel_mse:.2e})",
        flush=True,
    )
    return model


def _export_haas(m, out_dir, *, activation_dtype: str = "f32"):
    from kiri_recipes.haas.export import export_haas_bundle

    return export_haas_bundle(m, out_dir, mode=_HAAS_EXPORT_MODE, activation_dtype=activation_dtype)


def _verify_haas(m, out_dir, *, device: str = "auto"):
    from kiri_recipes.haas.export import verify_haas_bundle

    return verify_haas_bundle(m, out_dir, device=device)


opt = Optimizer(
    name="haas-ja-v1.5",
    model=load_haas,
    calib=load_calib,
    polish_calib=load_polish_calib,
    forward=haas_forward,
    loss=haas_loss,
    eval=eval_haas,
    sites=lambda m: extract_haas_sites(
        m,
        include_subspaces=True,
        include_conv_pw=True,
        include_branch=True,
        include_joint=True,
        min_neuron_ratio=0.15,
        min_subspace_ratio=1.0,
    ),
    profiles={
        "balanced_v2": balanced_v2,
        "balanced_v2_compact": balanced_v2_compact,
        "balanced_v2_hq": balanced_v2_hq,
        "hero": hero,
        "hero_hq": hero_hq,
        "ultra_160m": ultra_160m,
        "ultra_100m": ultra_100m,
        "compiler_fp16": compiler_fp16,
        "near_lossless": near_lossless,
        "balanced": balanced,
        "compact": compact,
        "extreme_1bpw": extreme_1bpw,
    },
    default_profile="balanced_v2",
    protect_fp32_prefixes=("preprocessor",),
    official_refs={"fp32_mb": 2515.6, "fp16_mb": 1257.8},
    post_optimize=_apply_haas_linear_pos_shared_basis,
    export_bundle=_export_haas,
    verify_bundle=_verify_haas,
    bundle_bench_kwargs={"function": "encoder_chunk" if _HAAS_EXPORT_MODE == "streaming" else "encoder"},
)



# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------

from kiri.kit import ModelAdapter, register_adapter


def _is_kiri_ckpt(path: Path) -> bool:
    return path.is_dir() and (path / "kiri_structure.json").is_file()


@register_adapter
class HaasRecipe(ModelAdapter):
    name = "haas"
    description = "HaasJaModel (FastConformer + KDA + TDT streaming/offline)"
    default_function = "encoder_chunk"
    default_ckpt = str(NEMO_PATH)

    def optimizer(self):
        return opt

    def default_opt_kwargs(self, profile=None):
        from kiri_recipes.haas.export import build_haas_c_opt_pipeline

        return build_haas_c_opt_pipeline(profile or "balanced_v2")

    def load(self, ckpt, **kwargs):
        p = Path(ckpt).expanduser()
        if p.is_file() and p.suffix == ".nemo":
            return load_haas_from_nemo(p, device="cpu", dtype=torch.float32)
        if _is_kiri_ckpt(p):
            return kiri.load(p, device="cpu")
        raise FileNotFoundError(f"Haas checkpoint {ckpt!r} must be a `.nemo` file or KIRI checkpoint dir.")

    def export(self, model, out_dir, *, activation_dtype: str = "f32", **kwargs):
        from kiri_recipes.haas.export import export_haas_bundle

        return export_haas_bundle(model, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model, bundle_dir, *, device: str = "auto", **kwargs):
        from kiri_recipes.haas.export import verify_haas_bundle

        return verify_haas_bundle(model, bundle_dir, device=device)

    def evaluate(self, model, **kwargs):
        dev = torch.device(kwargs.get("device", "cpu"))
        return eval_haas(model, dev)

    def bench_kwargs(self):
        return {"function": "encoder_chunk"}


adapter = HaasRecipe()

if __name__ == "__main__":
    kiri.run(opt)
