#!/usr/bin/env python3
"""Optimize simulacra-inc/chibi-asr with KIRI (`kiri.optimizer`).

Run either directly or through the unified CLI:
    python3 kiri_recipes/optimize_chibi_asr.py --profile balanced --profile small
    kiri run kiri_recipes/optimize_chibi_asr.py --profile small --set frozen_code_polish.steps=0 \
        --export-bundle outputs/chibi_asr_bundle --graph-opt O3 --target auto --runtime-device auto --verify-bundle --bench-bundle
    kiri run kiri_recipes/optimize_chibi_asr.py --list-profiles
    kiri run kiri_recipes/optimize_chibi_asr.py --list-stages
    kiri run kiri_recipes/optimize_chibi_asr.py --show-profile balanced
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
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
from kiri_recipes.chibi.asr import (
    ChibiASR,
    compute_cer,
    extract_chibi_asr_sites,
    load_chibi_asr,
    recognize,
    text_to_ids,
)


# ---------------------------------------------------------------------------
# Named-Stage Fluent Profiles (stages always run in canonical 01 -> 12 order)
# ---------------------------------------------------------------------------

near_lossless = (
    Profile.release()
    .override(description="Near-lossless Zero-SGD (~13.8 MB): full width, E8 3.0 + LRQ-16, INT8 tied embed.")
    .stage("quantization", ffn="e8_3p0", attn="e8_3p0", group_size="auto", fwht_block_size="auto", lrq_rank=16)
    .stage("aux_quantization", {"subsample.out": "e8_3p0", "text_head": "e8_3p0", "decoder.embed": "int8"})
)

balanced = (
    near_lossless
    .override(
        description="Plan A balanced (~10.5-11.5 MB): decoder protected E8 3.0+LRQ16, encoder hybrid E8 2.0/2.5+LRQ12+ECVQ.",
        rules={
            "blocks.*.ff*": Rule(mode="e8_2p0", lrq_rank=12, weight=1.0),
            "blocks.*.attn.*": Rule(mode="e8_2p5", lrq_rank=12, weight=1.5),
            "blocks.*.conv.*": Rule(mode="e8_2p5", lrq_rank=12, weight=1.5),
            "decoder.*": Rule(mode="e8_3p0", lrq_rank=16, weight=4.0),
        },
    )
    .stage("quantization", ffn="e8_2p0", attn="e8_2p5", lrq_rank=12, ecvq_lambda=0.02, recalibrate_packed=True)
    .stage("frozen_code_polish", steps=1500, lr=5e-4, calib_count=512, eval_every=150)
)

small = (
    balanced
    .override(
        description="Plan A small (~8.5-9.5 MB): full width, encoder E8 1.5/2.0+LRQ8, decoder E8 2.5+LRQ12.",
        rules={
            "blocks.*.ff*": Rule(mode="e8_1p5", lrq_rank=8, weight=1.0),
            "blocks.*.attn.*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.5),
            "blocks.*.conv.*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.5),
            "decoder.*": Rule(mode="e8_2p5", lrq_rank=12, weight=4.0),
        },
    )
    .stage("aux_quantization", {"subsample.out": "e8_2p5", "text_head": "e8_2p5", "decoder.embed": "int8"})
)


# ---------------------------------------------------------------------------
# Dataset, Forward, Loss & Evaluation Hooks
# ---------------------------------------------------------------------------

DATA_ROOT = Path(os.environ.get("KIRI_ASR_DATA_ROOT", "/data/built_v2"))
_STATE: Dict[str, Any] = {}


def _load_jsonl_audio(jsonl_name: str, start: int, count: int, max_sec: float = 15.0) -> List[Dict[str, Any]]:
    path = DATA_ROOT / jsonl_name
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
            ap = DATA_ROOT / item["audio"]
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


def _pack_batches(rows: List[Dict[str, Any]], cfg: Any, batch_size: int = 4) -> List[Dict[str, torch.Tensor]]:
    pad_zeros = np.zeros(round(cfg.decoding.pad * cfg.audio.sample_rate), dtype=np.float32)
    batches = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        wavs = [np.concatenate([pad_zeros, r["wav"], pad_zeros]) for r in chunk]
        max_len = max(len(w) for w in wavs)
        wav_t = torch.zeros((len(chunk), max_len), dtype=torch.float32)
        lens_t = torch.zeros((len(chunk),), dtype=torch.long)
        dec_list = [[0] + text_to_ids(r["text"], cfg)[:96] for r in chunk]
        max_u = max(len(x) for x in dec_list)
        dec_t = torch.zeros((len(chunk), max_u), dtype=torch.long)
        dec_m = torch.zeros((len(chunk), max_u), dtype=torch.bool)
        for k, (w, seq) in enumerate(zip(wavs, dec_list)):
            wav_t[k, : len(w)] = torch.from_numpy(w)
            lens_t[k] = len(w)
            dec_t[k, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            dec_m[k, : len(seq)] = True
        batches.append({"wav": wav_t, "lengths": lens_t, "dec_tokens": dec_t, "dec_mask": dec_m})
    return batches


def _ensure_calib(teacher: ChibiASR, count: int) -> List[Dict[str, Any]]:
    if len(_STATE.get("calib_rows", [])) < count:
        # Strictly disjoint from jsut_eval (rows 200..299)
        head = _load_jsonl_audio("jsut.jsonl", start=0, count=min(200, count))
        tail = _load_jsonl_audio("jsut.jsonl", start=300, count=max(0, count - len(head)))
        _STATE["calib_rows"] = head + tail
    return _STATE["calib_rows"][:count]


def load_calib(teacher: ChibiASR) -> List[Dict[str, torch.Tensor]]:
    return _pack_batches(_ensure_calib(teacher, 96), teacher.config, batch_size=4)


def load_polish_calib(teacher: ChibiASR, _dev: torch.device, max_count: int = 512) -> List[Dict[str, torch.Tensor]]:
    return _pack_batches(_ensure_calib(teacher, max_count or 512), teacher.config, batch_size=4)


def asr_forward(m: ChibiASR, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    dev = next(m.parameters()).device
    wav, lens, dec_t = batch["wav"].to(dev), batch["lengths"].to(dev), batch["dec_tokens"].to(dev)
    feats, n = m.fbank(wav, lens)
    enc, n_enc, _ = m.encode(feats, n)
    return {
        "n_enc": n_enc,
        "kana_lp": m.kana_log_probs(enc),
        "text_lp": m.text_log_probs(enc),
        "dec_lp": F.log_softmax(m.decoder(dec_t, enc, n_enc).float(), dim=-1),
    }


def _masked_kl(log_p: torch.Tensor, ref_log_p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    kl = F.kl_div(log_p.float(), ref_log_p.float().exp(), reduction="none").sum(dim=-1)
    m = mask.to(dtype=kl.dtype, device=kl.device)
    return (kl * m).sum() / m.sum().clamp_min(1.0)


def asr_loss(s_out: Dict[str, torch.Tensor], t_out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    dev = s_out["kana_lp"].device
    enc_m = torch.arange(s_out["kana_lp"].shape[1], device=dev)[None, :] < s_out["n_enc"][:, None]
    dec_m = batch["dec_mask"].to(dev)
    return (
        _masked_kl(s_out["kana_lp"], t_out["kana_lp"], enc_m)
        + _masked_kl(s_out["text_lp"], t_out["text_lp"], enc_m)
        + 2.0 * _masked_kl(s_out["dec_lp"], t_out["dec_lp"], dec_m)
    )


@torch.no_grad()
def eval_asr(model: ChibiASR, device: torch.device) -> Dict[str, Any]:
    if "splits" not in _STATE:
        _STATE["splits"] = {
            "fleurs": _load_jsonl_audio("fleurs.jsonl", start=0, count=100),
            "jsut_eval": _load_jsonl_audio("jsut.jsonl", start=200, count=100),
            "speech_bsd": _load_jsonl_audio("speech-bsd.jsonl", start=0, count=100),
        }
    splits = _STATE["splits"]
    per, tot_s, tot_w = {}, 0.0, 0.0
    for sname, rows in splits.items():
        pr, pc, rf = [], [], []
        t0 = time.perf_counter()
        for r in rows:
            res = recognize(model, r["wav"], device=device, use_rescoring=True)
            pr.append(res.text)
            pc.append(res.ctc)
            rf.append(r["text"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        w = time.perf_counter() - t0
        s_sec = sum(r["duration"] for r in rows)
        per[sname] = {"cer_resc": round(compute_cer(pr, rf), 5), "cer_ctc": round(compute_cer(pc, rf), 5)}
        tot_s += s_sec
        tot_w += w
    return {
        "macro_cer": round(float(np.mean([v["cer_resc"] for v in per.values()])), 5),
        "macro_ctc": round(float(np.mean([v["cer_ctc"] for v in per.values()])), 5),
        "rtfx": round(tot_s / max(tot_w, 1e-6), 2),
        "splits": per,
    }


def _export_chibi_asr(m, out_dir, *, activation_dtype: str = "f32"):
    from kiri_recipes.chibi.export import export_chibi_asr_bundle

    return export_chibi_asr_bundle(m, out_dir, activation_dtype=activation_dtype)


def _verify_chibi_asr(m, out_dir, *, device: str = "auto"):
    from kiri_recipes.chibi.export import verify_chibi_asr_bundle

    return verify_chibi_asr_bundle(m, out_dir, device=device)


opt = Optimizer(
    name="chibi-asr",
    model=lambda dev: load_chibi_asr("simulacra-inc/chibi-asr", device=dev),
    calib=load_calib,
    polish_calib=load_polish_calib,
    forward=asr_forward,
    loss=asr_loss,
    eval=eval_asr,
    sites=lambda m: extract_chibi_asr_sites(m, min_subspace_ratio=1.0),
    profiles={"near_lossless": near_lossless, "balanced": balanced, "small": small},
    default_profile="balanced",
    protect_fp32_prefixes=("fbank",),
    official_refs={"fp32_mb": 110.94, "gguf_int8_mb": 30.05, "gguf_int4_mb": 17.99},
    export_bundle=_export_chibi_asr,
    verify_bundle=_verify_chibi_asr,
    bundle_bench_kwargs={"function": "encoder"},
)



# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------

from kiri.kit import ModelAdapter, register_adapter


def _is_kiri_ckpt(path: Path) -> bool:
    return path.is_dir() and (path / "kiri_structure.json").is_file()


@register_adapter
class ChibiASRRecipe(ModelAdapter):
    name = "chibi-asr"
    description = "ChibiASR Conformer + attention decoder"
    default_function = "encoder"
    default_ckpt = "simulacra-inc/chibi-asr"

    def optimizer(self):
        return opt

    def load(self, ckpt, **kwargs):
        p = Path(ckpt).expanduser()
        if _is_kiri_ckpt(p):
            return kiri.load(p, device="cpu")
        return load_chibi_asr(ckpt, device="cpu", dtype=torch.float32)

    def export(self, model, out_dir, *, activation_dtype: str = "f32", **kwargs):
        from kiri_recipes.chibi.export import export_chibi_asr_bundle

        return export_chibi_asr_bundle(model, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model, bundle_dir, *, device: str = "auto", **kwargs):
        from kiri_recipes.chibi.export import verify_chibi_asr_bundle

        return verify_chibi_asr_bundle(model, bundle_dir, device=device)

    def evaluate(self, model, **kwargs):
        dev = torch.device(kwargs.get("device", "cpu"))
        return eval_asr(model, load_calib(model, dev), dev)

    def bench_kwargs(self):
        return {"function": "encoder"}


adapter = ChibiASRRecipe()

if __name__ == "__main__":
    kiri.run(opt)
