#!/usr/bin/env python3
"""Optimize simulacra-inc/chibi-tts with KIRI (`kiri.optimizer`).

Run either directly or through the unified CLI:
    python3 kiri_recipes/optimize_chibi_tts.py --profile hero --profile compact --profile nano
    kiri run kiri_recipes/optimize_chibi_tts.py --profile hero --set frozen_code_polish.steps=0 \
        --export-bundle outputs/chibi_tts_bundle --graph-opt O3 --target auto --runtime-device auto --verify-bundle --bench-bundle
    kiri run kiri_recipes/optimize_chibi_tts.py --list-profiles
    kiri run kiri_recipes/optimize_chibi_tts.py --list-stages
    kiri run kiri_recipes/optimize_chibi_tts.py --show-profile hero
"""

from __future__ import annotations

from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

# Allow running both via `python3 kiri_recipes/optimize_chibi_tts.py` and `kiri run ...`
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import kiri
from kiri.optimizer import Optimizer, Profile, Rule
from kiri_recipes.chibi.asr import compute_cer, load_chibi_asr, recognize
from kiri_recipes.chibi.tts import (
    ChibiTTS,
    compute_mel_mcd_stft,
    compute_prosody_metrics,
    extract_chibi_tts_sites,
    load_chibi_tts,
    load_chibi_tts_replay_manifest,
    model_input,
    synthesize,
)
from kiri_recipes.chibi.yomi import NothingToRead, load_chibi_yomi


# ---------------------------------------------------------------------------
# Named-Stage Fluent Profiles (stages always run in canonical 01 -> 12 order)
# ---------------------------------------------------------------------------

_PROTECT_HEADS_ONLY = [
    "vocoder.*",
    "duration.out",
    "duration.norm*",
    "prosody_head",
    "prosody_projection",
    "frame_position",
]

_AUX_COMPACT = {
    "duration.conv1": "w4",
    "duration.conv2": "w4",
    "tokens": "int8",
}

_PURE_E8_BASE = (
    Profile.release()
    .override(
        protect=_PROTECT_HEADS_ONLY,
        contrast_beta=0.0,
        aux=_AUX_COMPACT,
    )
    .stage(
        "quantization",
        group_size=64,
        fwht_block_size="auto",
        scale_quant="uint8_row",
        lrq_rank=0,
        scale_refit_sweeps=2,
        ecvq_lambda=0.02,
        recalibrate_packed=True,
    )
    .stage(
        "frozen_code_polish",
        steps=1200,
        lr=1.0e-3,
        calib_count=1071,
        eval_every=150,
        scale_lr_mult=8.0,
        warmup_steps=60,
        grad_clip=1.0,
    )
)

hero = (
    _PURE_E8_BASE
    .override(
        description=(
            "Pareto Hero (~1.56 MB phys, 11.7x vs FP32, -50% vs int4.gguf): "
            "Pure-E8 (0 LRQ overhead) prosody e8_3p0 / acoustic e8_2p5+2p0 / encoder e8_2p0, "
            "uint8_row scales, W4 duration convs, INT8 tokens + Lifter-weighted Teacher-Forced Polish."
        ),
        rules={
            "prosody_stack.*": Rule(mode="e8_3p0", lrq_rank=0, weight=3.0),
            "acoustic_stack.*.attention.*": Rule(mode="e8_2p5", lrq_rank=0, weight=2.5),
            "acoustic_stack.*.ffn": Rule(mode="e8_2p0", lrq_rank=0, weight=2.5),
            "encoder.*.attention.*": Rule(mode="e8_2p0", lrq_rank=0, weight=1.5),
            "encoder.*.ffn": Rule(mode="e8_2p0", lrq_rank=0, weight=1.0),
        },
    )
    .stage("quantization", ffn="e8_2p0", attn="e8_2p0", lrq_rank=0)
)

compact = (
    _PURE_E8_BASE
    .override(
        description=(
            "Pareto Compact (~1.40 MB phys, 13.0x vs FP32, -55% vs int4.gguf): "
            "Pure-E8 prosody e8_2p5 / acoustic e8_2p0 / encoder e8_2p0+1p5, "
            "uint8_row scales, W4 duration convs, INT8 tokens + Lifter-weighted Teacher-Forced Polish."
        ),
        rules={
            "prosody_stack.*": Rule(mode="e8_2p5", lrq_rank=0, weight=3.0),
            "acoustic_stack.*": Rule(mode="e8_2p0", lrq_rank=0, weight=2.5),
            "encoder.*.attention.*": Rule(mode="e8_2p0", lrq_rank=0, weight=1.5),
            "encoder.*.ffn": Rule(mode="e8_1p5", lrq_rank=0, weight=1.0),
        },
    )
    .stage("quantization", ffn="e8_1p5", attn="e8_2p0", lrq_rank=0)
)

nano = (
    _PURE_E8_BASE
    .override(
        description=(
            "Sub-1MB Nano (~0.97 MB phys, 18.8x vs FP32, -69% vs int4.gguf): "
            "Pure-E8 prosody e8_1p5 / acoustic e8_1p5+1p0 / encoder e8_1p0, "
            "uint8_row scales, W4 duration convs, INT8 tokens + Lifter-weighted Teacher-Forced Polish."
        ),
        rules={
            "prosody_stack.*": Rule(mode="e8_1p5", lrq_rank=0, weight=3.0),
            "acoustic_stack.*.attention.*": Rule(mode="e8_1p5", lrq_rank=0, weight=2.5),
            "acoustic_stack.*.ffn": Rule(mode="e8_1p0", lrq_rank=0, weight=2.5),
            "encoder.*": Rule(mode="e8_1p0", lrq_rank=0, weight=1.0),
        },
    )
    .stage("quantization", ffn="e8_1p0", attn="e8_1p0", lrq_rank=0)
    .stage("frozen_code_polish", steps=800, eval_every=100)
)

# Legacy Plan-A profiles kept for reproducible comparison
near_lossless = (
    Profile.release()
    .override(
        description="Near-lossless Zero-SGD (~2.5 MB): full width, E8 3.0 + LRQ-16, auto block sizes.",
        protect=["vocoder.*", "duration.*", "prosody_head", "prosody_projection", "frame_position"],
    )
    .stage("quantization", ffn="e8_3p0", attn="e8_3p0", group_size="auto", fwht_block_size="auto", lrq_rank=16)
)

balanced = (
    near_lossless
    .override(
        description="Plan A balanced (~2.35 MB): prosody & acoustic protected at E8 3.0+LRQ16, encoder hybrid E8 2.0/2.5+ECVQ.",
        rules={
            "prosody_stack.*": Rule(mode="e8_3p0", lrq_rank=16, weight=3.0),
            "acoustic_stack.*": Rule(mode="e8_3p0", lrq_rank=16, weight=2.5),
            "encoder.*.ffn": Rule(mode="e8_2p0", lrq_rank=8, weight=1.0),
            "encoder.*.attention.*": Rule(mode="e8_2p5", lrq_rank=12, weight=1.5),
        },
    )
    .stage("quantization", ffn="e8_2p0", attn="e8_2p5", lrq_rank=12, ecvq_lambda=0.02, recalibrate_packed=True)
    .stage("frozen_code_polish", steps=1500, lr=5e-4, calib_count=400, eval_every=150)
)

small = balanced.override(
    description="Plan A small (~1.94 MB, LZMA 1.84 MB): prosody kept E8 3.0+LRQ12, acoustic E8 2.0/2.5, encoder E8 1.5/2.0.",
    rules={
        "prosody_stack.*": Rule(mode="e8_3p0", lrq_rank=12, weight=3.0),
        "acoustic_stack.*.ffn": Rule(mode="e8_2p0", lrq_rank=8, weight=2.5),
        "acoustic_stack.*.attention.*": Rule(mode="e8_2p5", lrq_rank=12, weight=2.5),
        "encoder.*.ffn": Rule(mode="e8_1p5", lrq_rank=4, weight=1.0),
        "encoder.*.attention.*": Rule(mode="e8_2p0", lrq_rank=8, weight=1.5),
    },
)


# ---------------------------------------------------------------------------
# Dataset, Teacher-Forced Alignment, Lifter Loss & Evaluation Hooks
# ---------------------------------------------------------------------------

_STATE: Dict[str, Any] = {}


def _ensure_data(teacher: ChibiTTS, device: torch.device, max_per_voice: int = 600) -> None:
    if "eval_items" in _STATE:
        return
    yomi = load_chibi_yomi("simulacra-inc/chibi-yomi", device=device)
    manifest = load_chibi_tts_replay_manifest("simulacra-inc/chibi-tts")
    voice_to_idx = {v: i for i, v in enumerate(teacher.config.voices)}
    counts = {v: 0 for v in teacher.config.voices}
    items: List[Dict[str, Any]] = []
    seen = set()
    for row in manifest:
        v = row.get("voice_id", "")
        text = str(row.get("text", "")).strip()
        if v not in voice_to_idx or not text or text in seen or len(text) > 90:
            continue
        if counts[v] >= max_per_voice:
            if all(c >= max_per_voice for c in counts.values()):
                break
            continue
        try:
            syms, pitch = yomi.read(text)
            _, ids, stress = model_input(syms, pitch)
        except (NothingToRead, ValueError):
            continue
        if not (6 <= len(ids) <= teacher.config.max_tokens - 16):
            continue
        seen.add(text)
        counts[v] += 1
        items.append({"id": row.get("id", f"{v}_{counts[v]}"), "text": text, "voice": v, "voice_idx": voice_to_idx[v], "ids": list(ids), "stress": list(stress)})
    del yomi
    if device.type == "cuda":
        torch.cuda.empty_cache()

    yam = [x for x in items if x["voice"] == "yamato"]
    mio = [x for x in items if x["voice"] == "mio"]
    # Strictly disjoint splits: eval = [64:88] per voice (48 utts), calib/polish = [:64] + [88:]
    _STATE["eval_items"] = yam[64:88] + mio[64:88]
    _STATE["calib_pool"] = yam[:64] + mio[:64] + yam[88:] + mio[88:]

    # Cache SourceFilter lifter weights so distillation directly optimizes perceptual MCD
    c = teacher.config
    h_w = torch.cat([
        teacher.vocoder.causal_lifter.detach().float().cpu(),
        teacher.vocoder.anti_lifter.detach().float().cpu(),
        torch.full((c.hop // c.synth_hop,), 2.0, dtype=torch.float32),
    ])
    n_w = torch.cat([
        teacher.vocoder.noise_lifter.detach().float().cpu(),
        torch.full((c.hop // c.noise_hop,), 2.0, dtype=torch.float32),
    ])
    _STATE["h_lifter_w"] = h_w / h_w.mean()
    _STATE["n_lifter_w"] = n_w / n_w.mean()


def _pack_batches(items: List[Dict[str, Any]], batch_size: int = 4) -> List[Dict[str, torch.Tensor]]:
    batches = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        max_n = max(len(x["ids"]) for x in chunk)
        ids = torch.zeros((len(chunk), max_n), dtype=torch.long)
        stress = torch.zeros((len(chunk), max_n), dtype=torch.long)
        lens = torch.zeros((len(chunk),), dtype=torch.long)
        voices = torch.zeros((len(chunk),), dtype=torch.long)
        for k, x in enumerate(chunk):
            L = len(x["ids"])
            ids[k, :L] = torch.tensor(x["ids"], dtype=torch.long)
            stress[k, :L] = torch.tensor(x["stress"], dtype=torch.long)
            lens[k] = L
            voices[k] = x["voice_idx"]
        batches.append({"ids": ids, "stress": stress, "lengths": lens, "voices": voices})
    return batches


@torch.no_grad()
def _attach_teacher_alignment(
    teacher: ChibiTTS,
    batches: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    """Precompute teacher durations & hard_prosody so distillation is 100% frame-aligned."""
    out = []
    teacher.eval()
    for b in batches:
        ids = b["ids"].to(device)
        stress = b["stress"].to(device)
        lens = b["lengths"].to(device)
        voices = b["voices"].to(device)
        h, mask = teacher.encode(ids, stress, lens, voices)
        durs = teacher.predict_durations(h, mask, ids)
        frames, fmask, _ = teacher.expand(h, durs, mask, voices)
        _, pros = teacher.predict_prosody(frames, fmask)
        hard_p = teacher.hard_prosody(pros)
        nb = dict(b)
        nb["teacher_durations"] = durs.cpu()
        nb["teacher_hard_prosody"] = hard_p.cpu()
        out.append(nb)
    return out


def load_calib(teacher: ChibiTTS, device: torch.device) -> List[Dict[str, torch.Tensor]]:
    _ensure_data(teacher, device)
    # Length-bucketed batches eliminate ~2x padding overhead during Gram collection
    items = sorted(_STATE["calib_pool"][:128], key=lambda x: len(x["ids"]))
    return _attach_teacher_alignment(teacher, _pack_batches(items, batch_size=4), device)


def load_polish_calib(teacher: ChibiTTS, device: torch.device, max_count: int = 1071) -> List[Dict[str, torch.Tensor]]:
    _ensure_data(teacher, device)
    pool = _STATE["calib_pool"]
    n = min(len(pool), max_count if max_count > 0 else len(pool))
    sub = list(pool[:n])
    # Keep deterministic internal val tail (48 utts) separate from shuffled length-bucketed train batches
    n_val_items = min(48, max(8, n // 10))
    train_items = sorted(sub[:-n_val_items], key=lambda x: len(x["ids"]))
    val_items = sorted(sub[-n_val_items:], key=lambda x: len(x["ids"]))
    train_batches = _pack_batches(train_items, batch_size=4)
    random.Random(42).shuffle(train_batches)
    val_batches = _pack_batches(val_items, batch_size=4)[-6:]
    return _attach_teacher_alignment(teacher, train_batches + val_batches, device)


def tts_forward(m: ChibiTTS, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    dev = next(m.parameters()).device
    ids, stress, lens, voices = batch["ids"].to(dev), batch["stress"].to(dev), batch["lengths"].to(dev), batch["voices"].to(dev)
    h, mask = m.encode(ids, stress, lens, voices)
    d_raw = m.duration(h, mask).float()
    durs = batch["teacher_durations"].to(dev) if "teacher_durations" in batch else m.predict_durations(h, mask, ids)
    frames, fmask, _ = m.expand(h, durs, mask, voices)
    ph, pros = m.predict_prosody(frames, fmask)
    cond = batch["teacher_hard_prosody"].to(dev) if "teacher_hard_prosody" in batch else m.hard_prosody(pros)
    ac = m.decode(ph, cond, fmask)
    w_h = m.vocoder.harmonic.weight.dtype
    harm = m.vocoder.harmonic(ac.to(w_h)).float()
    noise = m.vocoder.noise(ac.to(m.vocoder.noise.weight.dtype)).float()
    return {
        "hidden": h.float(),
        "mask": mask,
        "fmask": fmask,
        "dur_raw": d_raw,
        "prosody_hidden": ph.float(),
        "prosody": pros.float(),
        "acoustic": ac.float(),
        "harmonic": harm,
        "noise": noise,
    }


def tts_loss(s_out: Dict[str, torch.Tensor], t_out: Dict[str, torch.Tensor], _batch: Any) -> torch.Tensor:
    dev = s_out["harmonic"].device
    tm = s_out["mask"][..., None].float()
    L = min(s_out["fmask"].shape[1], t_out["fmask"].shape[1])
    fm = (s_out["fmask"][:, :L] & t_out["fmask"][:, :L])[..., None].float()
    tm_den = tm.sum().clamp_min(1.0)
    fm_den = fm.sum().clamp_min(1.0)
    sp, tp = s_out["prosody"][:, :L], t_out["prosody"][:, :L]
    voiced = ((tp[..., 1] > 0) & fm[..., 0].bool()).float()
    f0_loss = ((sp[..., 0] - tp[..., 0]) * voiced).pow(2).sum() / voiced.sum().clamp_min(1.0)
    v_loss = ((sp[..., 1] - tp[..., 1]) * fm[..., 0]).pow(2).sum() / fm_den
    e_loss = ((sp[..., 2] - tp[..., 2]) * fm[..., 0]).pow(2).sum() / fm_den

    h_w = _STATE.get("h_lifter_w")
    n_w = _STATE.get("n_lifter_w")
    h_diff = s_out["harmonic"][:, :L] - t_out["harmonic"][:, :L]
    n_diff = s_out["noise"][:, :L] - t_out["noise"][:, :L]
    if h_w is not None:
        h_diff = h_diff * h_w.to(dev)
    if n_w is not None:
        n_diff = n_diff * n_w.to(dev)

    harm_l1 = (h_diff.abs() * fm).sum() / (fm_den * h_diff.shape[-1])
    harm_l2 = (h_diff.pow(2) * fm).sum() / (fm_den * h_diff.shape[-1])
    noise_l1 = (n_diff.abs() * fm).sum() / (fm_den * n_diff.shape[-1])
    ac_l2 = ((s_out["acoustic"][:, :L] - t_out["acoustic"][:, :L]).pow(2) * fm).sum() / (fm_den * s_out["acoustic"].shape[-1])
    dur_l2 = ((s_out["dur_raw"] - t_out["dur_raw"]).pow(2) * tm).sum() / tm_den
    hid_l2 = ((s_out["hidden"] - t_out["hidden"]).pow(2) * tm).sum() / (tm_den * s_out["hidden"].shape[-1])
    ph_l2 = ((s_out["prosody_hidden"][:, :L] - t_out["prosody_hidden"][:, :L]).pow(2) * fm).sum() / (fm_den * s_out["prosody_hidden"].shape[-1])

    return (
        0.3 * hid_l2
        + 3.0 * dur_l2
        + 0.3 * ph_l2
        + 10.0 * f0_loss
        + 2.0 * v_loss
        + 2.0 * e_loss
        + 1.0 * ac_l2
        + 6.0 * harm_l1
        + 4.0 * harm_l2
        + 3.0 * noise_l1
    )


@torch.no_grad()
def eval_tts(model: ChibiTTS, device: torch.device, tag: str, teacher: ChibiTTS) -> Dict[str, Any]:
    _ensure_data(teacher, device)
    if "asr_eval" not in _STATE:
        _STATE["asr_eval"] = load_chibi_asr("simulacra-inc/chibi-asr", device=device)
    asr = _STATE["asr_eval"]
    eval_items = _STATE["eval_items"]
    sr, hop = model.config.sample_rate, model.config.hop
    wav_dir = Path("outputs/chibi_tts_samples")

    if "refs" not in _STATE:
        refs = []
        for idx, it in enumerate(eval_items):
            o = synthesize(teacher, torch.tensor([it["ids"]], device=device), torch.tensor([it["stress"]], device=device),
                           torch.tensor([it["voice_idx"]], device=device), torch.tensor([len(it["ids"])], device=device), seed=idx)
            w_np = o["wave"][0, : int(o["samples"][0])].float().cpu().numpy()
            w16 = resample_poly(w_np, 2, 3).astype(np.float32)
            pk = float(np.max(np.abs(w16))) if len(w16) else 0.0
            if pk > 1.0:
                w16 = w16 / pk
            refs.append({"out_cpu": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in o.items()}, "wav_np": w_np, "asr_text": recognize(asr, w16, device=device).text})
        _STATE["refs"] = refs
    refs = _STATE["refs"]

    mcds, f0s, durs, preds, ref_txts, gt_txts = [], [], [], [], [], []
    tot_sec, tot_wall = 0.0, 0.0
    for idx, (it, ref) in enumerate(zip(eval_items, refs)):
        ids_d = torch.tensor([it["ids"]], device=device)
        st_d = torch.tensor([it["stress"]], device=device)
        v_d = torch.tensor([it["voice_idx"]], device=device)
        l_d = torch.tensor([len(it["ids"])], device=device)
        t0 = time.perf_counter()
        o_free = synthesize(model, ids_d, st_d, v_d, l_d, seed=idx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tot_wall += time.perf_counter() - t0
        w_free = np.nan_to_num(o_free["wave"][0, : int(o_free["samples"][0])].float().cpu().numpy())
        tot_sec += len(w_free) / sr
        if idx in (0, 1, 2, 24, 25, 26):
            wav_dir.mkdir(parents=True, exist_ok=True)
            pk = float(np.max(np.abs(w_free))) if len(w_free) else 0.0
            sf.write(str(wav_dir / f"{tag}_{it['voice']}_{idx:02d}.wav"), w_free * (0.95 / pk) if pk > 0.95 else w_free, sr)
        pm = compute_prosody_metrics(o_free, ref["out_cpu"], hop=hop, sr=sr)
        durs.append(pm["dur_mae_ms"])
        f0s.append(pm["f0_rmse_cents"])
        o_al = synthesize(model, ids_d, st_d, v_d, l_d, seed=idx, fixed_durations=ref["out_cpu"]["durations"].to(device))
        w_al = np.nan_to_num(o_al["wave"][0, : int(o_al["samples"][0])].float().cpu().numpy())
        mcds.append(compute_mel_mcd_stft(w_al, ref["wav_np"], sr=sr)["mcd_db"])
        w16 = resample_poly(w_free, 2, 3).astype(np.float32)
        pk16 = float(np.max(np.abs(w16))) if len(w16) else 0.0
        if pk16 > 1.0:
            w16 = w16 / pk16
        preds.append(recognize(asr, w16, device=device).text)
        ref_txts.append(ref["asr_text"])
        gt_txts.append(it["text"])

    return {
        "rt_cer_gt": round(compute_cer(preds, gt_txts), 5),
        "rt_cer_base": round(compute_cer(preds, ref_txts), 5),
        "mcd_db": round(float(np.mean(mcds)), 4),
        "f0_cents": round(float(np.mean(f0s)), 2),
        "dur_ms": round(float(np.mean(durs)), 2),
        "rtfx": round(tot_sec / max(tot_wall, 1e-6), 2),
    }


def _export_chibi_tts(m, out_dir, *, activation_dtype: str = "f32"):
    from kiri_recipes.chibi.export import export_chibi_tts_bundle

    return export_chibi_tts_bundle(m, out_dir, activation_dtype=activation_dtype)


def _verify_chibi_tts(m, out_dir, *, device: str = "auto"):
    from kiri_recipes.chibi.export import verify_chibi_tts_bundle

    return verify_chibi_tts_bundle(m, out_dir, device=device)


opt = Optimizer(
    name="chibi-tts",
    model=lambda dev: load_chibi_tts("simulacra-inc/chibi-tts", device=dev),
    calib=load_calib,
    polish_calib=load_polish_calib,
    forward=tts_forward,
    loss=tts_loss,
    eval=eval_tts,
    sites=lambda m: extract_chibi_tts_sites(m, min_subspace_ratio=1.0),
    profiles={
        "hero": hero,
        "compact": compact,
        "nano": nano,
        "near_lossless": near_lossless,
        "balanced": balanced,
        "small": small,
    },
    default_profile="hero",
    official_refs={"fp32_mb": 18.15, "gguf_int8_mb": 5.05, "gguf_int4_mb": 3.10},
    export_bundle=_export_chibi_tts,
    verify_bundle=_verify_chibi_tts,
    bundle_bench_kwargs={"function": "text_encoder"},
)



# ---------------------------------------------------------------------------
# Unified `kiri build` Recipe Registration
# ---------------------------------------------------------------------------

from kiri.kit import ModelAdapter, register_adapter


def _is_kiri_ckpt(path: Path) -> bool:
    return path.is_dir() and (path / "kiri_structure.json").is_file()


@register_adapter
class ChibiTTSRecipe(ModelAdapter):
    name = "chibi-tts"
    description = "ChibiTTS neural backbone (text_encoder, prosody_decoder, acoustic_stack)"
    default_function = "text_encoder"
    default_ckpt = "simulacra-inc/chibi-tts"

    def optimizer(self):
        return opt

    def load(self, ckpt, **kwargs):
        p = Path(ckpt).expanduser()
        if _is_kiri_ckpt(p):
            return kiri.load(p, device="cpu")
        return load_chibi_tts(ckpt, device="cpu", dtype=torch.float32)

    def export(self, model, out_dir, *, activation_dtype: str = "f32", **kwargs):
        from kiri_recipes.chibi.export import export_chibi_tts_bundle

        return export_chibi_tts_bundle(model, out_dir, activation_dtype=activation_dtype, **kwargs)

    def verify(self, model, bundle_dir, *, device: str = "auto", **kwargs):
        from kiri_recipes.chibi.export import verify_chibi_tts_bundle

        return verify_chibi_tts_bundle(model, bundle_dir, device=device)

    def evaluate(self, model, **kwargs):
        dev = torch.device(kwargs.get("device", "cpu"))
        return eval_tts(model, load_calib(model, dev), dev)

    def bench_kwargs(self):
        return {"function": "text_encoder"}


adapter = ChibiTTSRecipe()

if __name__ == "__main__":
    kiri.run(opt)
