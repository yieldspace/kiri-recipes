#!/usr/bin/env python3
"""Optimize simulacra-inc/chibi-asr-v2 (Zipformer2 + Transducer) with KIRI.

Supports both the PyTorch KIRI Optimizer (`kiri.optimizer`) and the unified C++23
Graph IR v2 export + `kiri-opt` + `BundleSession` verification/benchmark pipeline:

    python3 kiri_recipes/optimize_chibi_asr_v2.py --profile balanced --profile small
    kiri run kiri_recipes/optimize_chibi_asr_v2.py --profile balanced --set frozen_code_polish.steps=0 \
        --export-bundle outputs/chibi_asr_v2_bundle --graph-opt O3 --target auto --verify-bundle --bench-bundle
    kiri run kiri_recipes/optimize_chibi_asr_v2.py --list-profiles
    kiri run kiri_recipes/optimize_chibi_asr_v2.py --show-profile balanced
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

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
from kiri_recipes.chibi.asr_v2 import (
    ChibiASRv2,
    compute_cer,
    extract_chibi_asr_v2_sites,
    history,
    load_chibi_asr_v2,
    recognize,
    recognize_streaming,
    token_ids,
)


# ---------------------------------------------------------------------------
# Named-Stage Fluent Profiles (canonical 01 -> 12 pipeline)
# Official references: FP32 100.06 MB | GGUF int8 29.3 MB | GGUF int4 18.7 MB
# ---------------------------------------------------------------------------

w8_obq = (
    Profile.release()
    .override(
        description="Lossless W8 OBQ (~27.2 MB, -7.2% vs official int8 GGUF): 100% OBQ INT8 linear + INT8 embed.",
        protect=["frontend.*", "encoder_embed.conv.*", "encoder_embed.convnext.*", "joiner.encoder_proj", "joiner.decoder_proj"],
    )
    .stage("quantization", ffn="int8", attn="int8", group_size=128)
    .stage(
        "aux_quantization",
        {
            "encoder_embed.out": "int8",
            "joiner.output_linear": "int8",
            "decoder.embedding": "int8",
        },
    )
)

w4_obq = (
    Profile.release()
    .override(
        description="Lossless Hero W4 OBQ (~15.7 MB / 13.5 MB LZMA, -15.8% vs official int4 GGUF, <=FP32 CER): INT4 OBQ encoder + INT8 joiner head.",
        protect=["frontend.*", "encoder_embed.conv.*", "encoder_embed.convnext.*", "joiner.encoder_proj", "joiner.decoder_proj"],
    )
    .stage("quantization", ffn="int4", attn="int4", group_size=128)
    .stage(
        "aux_quantization",
        {
            "encoder_embed.out": "int4",
            "joiner.output_linear": "int8",
            "decoder.embedding": "int4",
        },
    )
)

near_lossless = (
    Profile.release()
    .override(
        description="Near-lossless Zero-SGD (~13-14 MB): full width, E8 3.0 + LRQ-16, INT8 predictor embed.",
        rules={
            "encoder.*.feed_forward*": Rule(mode="e8_3p0", lrq_rank=16, weight=1.0),
            "encoder.*.conv_module*": Rule(mode="e8_3p0", lrq_rank=16, weight=1.5),
            "encoder.*.nonlin_attention.*": Rule(mode="e8_3p0", lrq_rank=16, weight=1.5),
            "encoder.*.self_attn*": Rule(mode="e8_3p0", lrq_rank=16, weight=2.5),
        },
        protect=["frontend.*", "encoder_embed.conv.*", "encoder_embed.convnext.*", "joiner.encoder_proj", "joiner.decoder_proj"],
    )
    .stage("quantization", ffn="e8_3p0", attn="e8_3p0", group_size="auto", fwht_block_size="auto", lrq_rank=16)
    .stage(
        "aux_quantization",
        {
            "encoder_embed.out": "e8_3p0",
            "joiner.output_linear": "e8_3p0",
            "decoder.embedding": "int8",
        },
    )
)

balanced = (
    near_lossless
    .override(
        description="Balanced (~10-11 MB, -42% vs official int4 GGUF): FFN E8 2.0, Conv/Nonlin E8 2.5, Attn/Head E8 3.0.",
        rules={
            "encoder.*.feed_forward*": Rule(mode="e8_2p0", lrq_rank=12, weight=1.0),
            "encoder.*.conv_module*": Rule(mode="e8_2p5", lrq_rank=12, weight=1.5),
            "encoder.*.nonlin_attention.*": Rule(mode="e8_2p5", lrq_rank=12, weight=1.5),
            "encoder.*.self_attn*": Rule(mode="e8_3p0", lrq_rank=16, weight=2.5),
        },
    )
    .stage("quantization", ffn="e8_2p0", attn="e8_2p5", lrq_rank=12, ecvq_lambda=0.02, recalibrate_packed=True)
    .stage("frozen_code_polish", steps=400, lr=5e-4, calib_count=128, eval_every=100)
)

small = (
    balanced
    .override(
        description="Small (~8-9 MB, <0.5x official int4 GGUF): FFN E8 1.5, Conv/Nonlin E8 2.0, Attn E8 2.5, INT4 embed.",
        rules={
            "encoder.*.feed_forward*": Rule(mode="e8_1p5", lrq_rank=8, weight=1.0),
            "encoder.*.conv_module*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.5),
            "encoder.*.nonlin_attention.*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.5),
            "encoder.*.self_attn*": Rule(mode="e8_2p5", lrq_rank=12, weight=2.5),
        },
    )
    .stage(
        "aux_quantization",
        {
            "encoder_embed.out": "e8_2p5",
            "joiner.output_linear": "e8_2p5",
            "decoder.embedding": "int4",
        },
    )
)

ultra = (
    small
    .override(
        description="Ultra (~6.5-7.5 MB, ~14x vs FP32): FFN E8 1.0, Conv/Nonlin E8 1.5, Attn E8 2.0, INT4 embed.",
        rules={
            "encoder.*.feed_forward*": Rule(mode="e8_1p0", lrq_rank=8, weight=1.0),
            "encoder.*.conv_module*": Rule(mode="e8_1p5", lrq_rank=8, weight=1.5),
            "encoder.*.nonlin_attention.*": Rule(mode="e8_1p5", lrq_rank=8, weight=1.5),
            "encoder.*.self_attn*": Rule(mode="e8_2p0", lrq_rank=12, weight=2.5),
        },
    )
    .stage(
        "aux_quantization",
        {
            "encoder_embed.out": "e8_2p0",
            "joiner.output_linear": "e8_2p0",
            "decoder.embedding": "int4",
        },
    )
)


# ---------------------------------------------------------------------------
# Dataset, Forward, Loss & Evaluation Hooks
# ---------------------------------------------------------------------------

DATA_ROOT = Path(os.environ.get("KIRI_ASR_V2_DATA_ROOT", os.environ.get("KIRI_ASR_DATA_ROOT", "/data/built_v2")))
_STATE: Dict[str, Any] = {}


def _load_jsonl_audio(root: Path, jsonl_name: str, start: int, count: int, max_sec: float = 15.0) -> List[Dict[str, Any]]:
    path = root / jsonl_name
    rows: List[Dict[str, Any]] = []
    idx = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if idx < start:
                idx += 1
                continue
            idx += 1
            dur = float(item.get("duration", 0.0))
            if dur <= 0.25 or dur > max_sec:
                continue
            ap = root / item["audio"]
            if not ap.exists():
                continue
            wav, sr = sf.read(str(ap), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                g = int(np.gcd(sr, 16000))
                wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
            rows.append({"id": item["id"], "wav": wav, "text": item["text"], "duration": len(wav) / 16000.0})
            if len(rows) >= count:
                break
    return rows


def _ensure_calib_rows(count: int) -> List[Dict[str, Any]]:
    if len(_STATE.get("calib_rows", [])) >= count:
        return _STATE["calib_rows"][:count]
    if (DATA_ROOT / "jsut_calib.jsonl").is_file():
        rows = _load_jsonl_audio(DATA_ROOT, "jsut_calib.jsonl", start=0, count=count)
    elif (DATA_ROOT / "jsut.jsonl").is_file():
        head = _load_jsonl_audio(DATA_ROOT, "jsut.jsonl", start=0, count=min(200, count))
        tail = _load_jsonl_audio(DATA_ROOT, "jsut.jsonl", start=300, count=max(0, count - len(head)))
        rows = head + tail
    else:
        raise FileNotFoundError(
            f"Could not find calibration JSONL in {DATA_ROOT}. "
            "Set KIRI_ASR_V2_DATA_ROOT to a directory containing jsut_calib.jsonl (or jsut.jsonl)."
        )
    _STATE["calib_rows"] = rows
    return rows[:count]


def _make_sample_histories(text: str, cfg: Any, max_steps: int = 32) -> torch.Tensor:
    ctx = int(cfg.network.predictor_context)
    try:
        toks = token_ids(text, cfg.tokens)[:max_steps]
    except ValueError:
        toks = []
    hists = [history(toks[:k], ctx) for k in range(len(toks) + 1)]
    return torch.tensor(hists, dtype=torch.long)


def _pack_items(rows: Sequence[Dict[str, Any]], cfg: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    tail_n = int(cfg.decoding.tail) * int(cfg.audio.hop)
    for r in rows:
        wav = np.concatenate([r["wav"], np.zeros(tail_n, dtype=np.float32)])
        out.append(
            {
                "id": r["id"],
                "wav": torch.from_numpy(wav),
                "histories": _make_sample_histories(r["text"], cfg),
            }
        )
    return out


def load_calib(teacher: ChibiASRv2) -> List[Dict[str, Any]]:
    return _pack_items(_ensure_calib_rows(64), teacher.config)


def load_polish_calib(teacher: ChibiASRv2, _dev: torch.device, max_count: int = 128) -> List[Dict[str, Any]]:
    return _pack_items(_ensure_calib_rows(max_count or 128), teacher.config)


def asr_v2_forward(m: ChibiASRv2, item: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    dev = next(m.parameters()).device
    wav = item["wav"].to(dev)
    hists = item["histories"].to(dev)
    feats = m.frontend(wav)
    enc = m.encode_full(feats)
    enc_proj = m.joiner.encoder_proj(enc.out)
    dec_out = m.decoder(hists)
    dec_proj = m.joiner.decoder_proj(dec_out)
    # Pair sampled encoder frames with predictor histories for joint transducer logits
    t_len = int(enc_proj.shape[0])
    u_len = int(dec_proj.shape[0])
    k = min(t_len, u_len)
    t_idx = torch.linspace(0, max(0, t_len - 1), steps=k, device=dev).long()
    u_idx = torch.linspace(0, max(0, u_len - 1), steps=k, device=dev).long()
    logits = m.joiner(enc_proj[t_idx], dec_proj[u_idx])
    return {
        "enc_out": enc.out,
        "enc_proj": enc_proj,
        "dec_proj": dec_proj,
        "logits": logits,
    }


def asr_v2_loss(
    s_out: Dict[str, torch.Tensor],
    t_out: Dict[str, torch.Tensor],
    _item: Dict[str, Any],
) -> torch.Tensor:
    enc_mse = F.mse_loss(s_out["enc_proj"].float(), t_out["enc_proj"].float())
    dec_mse = F.mse_loss(s_out["dec_proj"].float(), t_out["dec_proj"].float())
    s_lp = F.log_softmax(s_out["logits"].float(), dim=-1)
    t_p = F.softmax(t_out["logits"].float(), dim=-1)
    kl = F.kl_div(s_lp, t_p, reduction="batchmean")
    return enc_mse + dec_mse + kl


@torch.no_grad()
def eval_asr_v2(model: ChibiASRv2, device: torch.device) -> Dict[str, Any]:
    if "splits" not in _STATE:
        splits: Dict[str, List[Dict[str, Any]]] = {}
        if (DATA_ROOT / "jsut_eval.jsonl").is_file():
            splits["jsut_eval"] = _load_jsonl_audio(DATA_ROOT, "jsut_eval.jsonl", start=0, count=64)
        elif (DATA_ROOT / "jsut.jsonl").is_file():
            splits["jsut_eval"] = _load_jsonl_audio(DATA_ROOT, "jsut.jsonl", start=200, count=64)
        if (DATA_ROOT / "reazon_eval.jsonl").is_file():
            splits["reazon_eval"] = _load_jsonl_audio(DATA_ROOT, "reazon_eval.jsonl", start=0, count=64)
        if (DATA_ROOT / "fleurs.jsonl").is_file():
            splits["fleurs"] = _load_jsonl_audio(DATA_ROOT, "fleurs.jsonl", start=0, count=64)
        _STATE["splits"] = splits

    splits = _STATE["splits"]
    per: Dict[str, Any] = {}
    tot_s, tot_w = 0.0, 0.0
    for sname, rows in splits.items():
        p_full, p_stream, refs = [], [], []
        t0 = time.perf_counter()
        for r in rows:
            p_full.append(recognize(model, r["wav"], device=device).text)
            p_stream.append(recognize_streaming(model, r["wav"], device=device).text)
            refs.append(r["text"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        w = time.perf_counter() - t0
        s_sec = sum(r["duration"] for r in rows)
        per[sname] = {
            "cer_full": round(compute_cer(p_full, refs), 5),
            "cer_stream": round(compute_cer(p_stream, refs), 5),
        }
        tot_s += s_sec
        tot_w += w
    return {
        "macro_cer_full": round(float(np.mean([v["cer_full"] for v in per.values()])), 5) if per else 0.0,
        "macro_cer_stream": round(float(np.mean([v["cer_stream"] for v in per.values()])), 5) if per else 0.0,
        "rtfx": round(tot_s / max(tot_w, 1e-6), 2),
        "splits": per,
    }


def _export_chibi_asr_v2(m: ChibiASRv2, out_dir: Path, *, activation_dtype: str = "f32"):
    from kiri_recipes.chibi.export_v2 import export_chibi_asr_v2_bundle

    return export_chibi_asr_v2_bundle(m, out_dir, activation_dtype=activation_dtype)


def _verify_chibi_asr_v2(m: ChibiASRv2, out_dir: Path, *, device: str = "auto"):
    from kiri_recipes.chibi.export_v2 import verify_chibi_asr_v2_bundle

    return verify_chibi_asr_v2_bundle(m, out_dir, device=device)


opt = Optimizer(
    name="chibi-asr-v2",
    model=lambda dev: load_chibi_asr_v2("simulacra-inc/chibi-asr-v2", device=dev),
    calib=load_calib,
    polish_calib=load_polish_calib,
    forward=asr_v2_forward,
    loss=asr_v2_loss,
    eval=eval_asr_v2,
    sites=lambda m: extract_chibi_asr_v2_sites(m, min_subspace_ratio=1.0),
    profiles={
        "w8_obq": w8_obq,
        "w4_obq": w4_obq,
        "near_lossless": near_lossless,
        "balanced": balanced,
        "small": small,
        "ultra": ultra,
    },
    default_profile="w4_obq",
    protect_fp32_prefixes=("frontend",),
    official_refs={"fp32_mb": 100.06, "gguf_int8_mb": 29.3, "gguf_int4_mb": 18.7},
    export_bundle=_export_chibi_asr_v2,
    verify_bundle=_verify_chibi_asr_v2,
    bundle_bench_kwargs={"function": "encoder_chunk"},
)



# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------

from kiri.kit import ModelAdapter, register_adapter


def _is_kiri_ckpt(path: Path) -> bool:
    return path.is_dir() and (path / "kiri_structure.json").is_file()


@register_adapter
class ChibiASRv2Recipe(ModelAdapter):
    name = "chibi-asr-v2"
    description = "ChibiASR v2 Zipformer2 + Transducer (streaming encoder_chunk + decoder + joiner)"
    default_function = "encoder_chunk"
    default_ckpt = "simulacra-inc/chibi-asr-v2"

    def optimizer(self):
        return opt

    def load(self, ckpt, **kwargs):
        p = Path(ckpt).expanduser()
        if _is_kiri_ckpt(p):
            return kiri.load(p, device="cpu")
        return load_chibi_asr_v2(ckpt, device="cpu", dtype=torch.float32)

    def export(self, model, out_dir, *, activation_dtype: str = "f32", **kwargs):
        from kiri_recipes.chibi.export_v2 import export_chibi_asr_v2_bundle

        return export_chibi_asr_v2_bundle(model, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model, bundle_dir, *, device: str = "auto", **kwargs):
        from kiri_recipes.chibi.export_v2 import verify_chibi_asr_v2_bundle

        return verify_chibi_asr_v2_bundle(model, bundle_dir, device=device)

    def evaluate(self, model, **kwargs):
        dev = torch.device(kwargs.get("device", "cpu"))
        return eval_asr_v2(model, load_calib(model, dev), dev)

    def bench_kwargs(self):
        return {"function": "encoder_chunk"}


adapter = ChibiASRv2Recipe()

if __name__ == "__main__":
    kiri.run(opt)
