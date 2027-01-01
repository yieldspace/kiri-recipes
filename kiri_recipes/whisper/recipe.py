#!/usr/bin/env python3
"""Optimize openai/whisper-large-v3-turbo (or whisper-small) for Japanese ASR with KIRI.

Uses KIRI's canonical 12-stage named optimization pipeline (`01 -> 12`).

Run directly or via the unified CLI:
    python3 kiri_recipes/optimize_whisper.py --list-profiles
    python3 kiri_recipes/optimize_whisper.py --show-pipeline balanced
    kiri run kiri_recipes/optimize_whisper.py --profile balanced --set frozen_code_polish.steps=0 \
        --export-bundle outputs/whisper_bundle --graph-opt O3 --target auto --runtime-device auto --verify-bundle --bench-bundle
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List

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
from kiri_recipes.whisper import build_whisper_ja_mandatory_tokens, extract_whisper_sites


# ---------------------------------------------------------------------------
# Named-Stage Fluent Profiles (canonical execution order 01 -> 12)
# ---------------------------------------------------------------------------

near_lossless = (
    Profile.release()
    .override(
        description="Near-lossless (~380 MB on turbo): AR decoder protected at E8 3.0+LRQ16, encoder E8 2.5+LRQ12.",
        rules={
            "model.encoder.layers.*.fc*": Rule(mode="e8_2p5", lrq_rank=12, weight=1.0),
            "model.encoder.layers.*.self_attn.*": Rule(mode="e8_2p5", lrq_rank=12, weight=1.5),
            "model.decoder.*": Rule(mode="e8_3p0", lrq_rank=16, weight=4.0),
        },
    )
    .stage("constant_folding", var_ratio=0.02, max_rel_mse=0.002)
    .stage("quantization", ffn="e8_2p5", attn="e8_2p5", group_size="auto", fwht_block_size="auto", lrq_rank=12)
    .stage("aux_quantization", {"model.decoder.embed_tokens": "int8"})
)

balanced = (
    near_lossless
    .override(
        description="Balanced (~290 MB on turbo): encoder E8 2.0+LRQ8, AR decoder E8 2.5/3.0+LRQ12 + Polish.",
        rules={
            "model.encoder.layers.*.fc*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.0),
            "model.encoder.layers.*.self_attn.*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.5),
            "model.decoder.layers.*.fc*": Rule(mode="e8_2p5", lrq_rank=12, weight=4.0),
            "model.decoder.layers.*.*_attn.*": Rule(mode="e8_3p0", lrq_rank=12, weight=4.0),
        },
    )
    .stage("quantization", ffn="e8_2p0", attn="e8_2p0", lrq_rank=8, ecvq_lambda=0.02, recalibrate_packed=True)
    .stage("frozen_code_polish", steps=300, lr=2e-4, calib_count=128, eval_every=75)
)

small = (
    balanced
    .override(
        description="Small (~220 MB on turbo): encoder E8 1.5/2.0+LRQ8, decoder E8 2.0/2.5+LRQ12 + Polish.",
        rules={
            "model.encoder.layers.*.fc*": Rule(mode="e8_1p5", lrq_rank=8, weight=1.0),
            "model.encoder.layers.*.self_attn.*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.5),
            "model.decoder.layers.*.fc*": Rule(mode="e8_2p0", lrq_rank=12, weight=4.0),
            "model.decoder.layers.*.*_attn.*": Rule(mode="e8_2p5", lrq_rank=12, weight=4.0),
        },
    )
    .stage("quantization", ffn="e8_1p5", attn="e8_2p0", lrq_rank=8, ecvq_lambda=0.02, recalibrate_packed=True)
)


# ---------------------------------------------------------------------------
# Lazy HuggingFace Loader, Calibration, Forward, Loss & Evaluation
# ---------------------------------------------------------------------------

MODEL_ID = os.environ.get("KIRI_WHISPER_MODEL", "openai/whisper-large-v3-turbo")
DATA_ROOT = Path(os.environ.get("KIRI_ASR_DATA_ROOT", "/data/built_v2"))
_STATE: Dict[str, Any] = {}


def _get_processor():
    if "processor" not in _STATE:
        from transformers import WhisperProcessor
        _STATE["processor"] = WhisperProcessor.from_pretrained(MODEL_ID)
    return _STATE["processor"]


def load_whisper(device: torch.device):
    from transformers import WhisperForConditionalGeneration
    dt = torch.float16 if device.type == "cuda" else torch.float32
    return WhisperForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dt).to(device).eval()


def _norm_ja(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\s、。！？「」『』（）(),.!?\-・…〜~'\"]+", "", t).lower()


def _load_audio_rows(jsonl_name: str, start: int, count: int) -> List[Dict[str, Any]]:
    path = DATA_ROOT / jsonl_name
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(42).shuffle(raw)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for item in raw:
        dur = float(item.get("duration", 0.0))
        if dur <= 0.3 or dur > 15.0:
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
        rows.append({"wav": wav, "text": item["text"], "duration": len(wav) / 16000.0})
        if len(rows) >= count:
            break
    return rows


def load_calib(_teacher, _dev: torch.device = torch.device("cpu"), max_count: int = 64) -> List[Dict[str, torch.Tensor]]:
    proc = _get_processor()
    rows = _load_audio_rows("jsut.jsonl", start=100, count=max_count or 64)
    batches: List[Dict[str, torch.Tensor]] = []
    for i in range(0, len(rows), 4):
        chunk = rows[i : i + 4]
        feats = proc.feature_extractor([r["wav"] for r in chunk], sampling_rate=16000, return_tensors="pt").input_features
        toks = proc.tokenizer([r["text"] for r in chunk], padding=True, truncation=True, max_length=96, return_tensors="pt").input_ids
        batches.append({"input_features": feats, "decoder_input_ids": toks})
    return batches


def whisper_forward(m, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    dev = next(m.parameters()).device
    dt = next(m.parameters()).dtype
    out = m(
        input_features=batch["input_features"].to(device=dev, dtype=dt),
        decoder_input_ids=batch["decoder_input_ids"].to(device=dev),
        use_cache=False,
    )
    return out.logits


def whisper_loss(s_logits: torch.Tensor, t_logits: torch.Tensor) -> torch.Tensor:
    return F.kl_div(
        F.log_softmax(s_logits.float(), dim=-1),
        F.softmax(t_logits.detach().float(), dim=-1),
        reduction="batchmean",
    )


def _whisper_sites(m):
    proc = _get_processor()
    mandatory = build_whisper_ja_mandatory_tokens(proc.tokenizer, int(m.config.vocab_size))
    return extract_whisper_sites(
        m,
        include_subspaces=True,
        include_vocab=False,
        mandatory_vocab_ids=mandatory,
        min_subspace_ratio=1.0,
    )


def _export_whisper(m, out_dir, *, activation_dtype: str = "f32"):
    from kiri_recipes.whisper.export import export_whisper_bundle

    return export_whisper_bundle(m, out_dir, activation_dtype=activation_dtype)


def _verify_whisper(m, out_dir, *, device: str = "auto"):
    from kiri_recipes.whisper.export import verify_whisper_bundle

    return verify_whisper_bundle(m, out_dir, device=device)


opt = Optimizer(
    name="whisper-ja",
    model=load_whisper,
    calib=load_calib,
    polish_calib=load_calib,
    forward=whisper_forward,
    loss=whisper_loss,
    sites=_whisper_sites,
    profiles={"near_lossless": near_lossless, "balanced": balanced, "small": small},
    default_profile="balanced",
    export_bundle=_export_whisper,
    verify_bundle=_verify_whisper,
    bundle_bench_kwargs={"function": "encoder"},
)



# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------

from kiri.kit import ModelAdapter, register_adapter


def _is_kiri_ckpt(path: Path) -> bool:
    return path.is_dir() and (path / "kiri_structure.json").is_file()


@register_adapter
class WhisperRecipe(ModelAdapter):
    name = "whisper"
    description = "OpenAI Whisper encoder + autoregressive decoder"
    default_function = "encoder"

    def optimizer(self):
        return opt

    def load(self, ckpt, **kwargs):
        p = Path(ckpt).expanduser()
        if _is_kiri_ckpt(p):
            return kiri.load(p, device="cpu")
        from transformers import WhisperForConditionalGeneration

        return WhisperForConditionalGeneration.from_pretrained(str(ckpt), torch_dtype=torch.float32).eval()

    def export(self, model, out_dir, *, activation_dtype: str = "f32", **kwargs):
        from kiri_recipes.whisper.export import export_whisper_bundle

        return export_whisper_bundle(model, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model, bundle_dir, *, device: str = "auto", **kwargs):
        from kiri_recipes.whisper.export import verify_whisper_bundle

        return verify_whisper_bundle(model, bundle_dir, device=device)

    def bench_kwargs(self):
        return {"function": "encoder"}


adapter = WhisperRecipe()

if __name__ == "__main__":
    kiri.run(opt)
