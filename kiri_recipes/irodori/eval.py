"""Comprehensive all-feature evaluation harness & dataset builder for Irodori-TTS-v5-Small.

Evaluates ALL 5 v5 capabilities + Duration Predictor + DACVAE Codec with strict held-out splits:
  1. Voice Design (JA & EN voice captions)
  2. Voice Cloning (reference audio -> speaker similarity & CER)
  3. Style Control (calm vs cheerful/energetic style captions, standalone & combined)
  4. Tag Control (free-form `[...]` + scoped `<whisper>`, `<emphasis>`, `<fast>`, `<slow>`)
  5. Continuation (preceding audio prefix -> seamless continuation)
  6. Duration Predictor (frame MAE vs teacher & tag-rate consistency)
  7. Semantic-DACVAE Codec (encode latent fidelity + decode SI-SDR / MCD / STFT)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from kiri_recipes.chibi.asr import ChibiASR, compute_cer, load_chibi_asr, recognize
from kiri_recipes.chibi.tts import compute_mel_mcd_stft
from kiri_recipes.irodori.dacvae import SemanticDACVAE
from kiri_recipes.irodori.model import (
    CfgGuidance,
    Conditions,
    FRAMES_PER_SECOND,
    IrodoriTTSv5,
    has_tags,
    strip_tags,
    trim_tail,
)


# ---------------------------------------------------------------------------
# Lightweight zero-transformers tokenizer wrapper
# ---------------------------------------------------------------------------


class IrodoriTokenizer:
    """Direct `tokenizers.Tokenizer` wrapper matching Irodori-TTS v5 tokenization."""

    def __init__(self, tokenizer_dir: str | Path, *, bos_id: int = 1, pad_id: int = 3) -> None:
        p = Path(tokenizer_dir)
        tok_json = p / "tokenizer.json" if p.is_dir() else p
        self.tok = Tokenizer.from_file(str(tok_json))
        if hasattr(self.tok, "no_padding"):
            self.tok.no_padding()
        else:
            self.tok.padding = None
        if hasattr(self.tok, "no_truncation"):
            self.tok.no_truncation()
        else:
            self.tok.truncation = None
        self.bos_id = int(bos_id)
        self.pad_id = int(pad_id)

    def encode_one(self, text: str, *, add_bos: bool = True) -> List[int]:
        ids = list(self.tok.encode(text, add_special_tokens=False).ids)
        if add_bos:
            ids.insert(0, self.bos_id)
        return ids

    def encode_batch(
        self, texts: Sequence[str], *, device: str | torch.device = "cpu", add_bos: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs = [self.encode_one(t, add_bos=add_bos) for t in texts]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.bool)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = True
        return ids.to(device), mask.to(device)

    def encode_voice(self, captions: Sequence[str], *, device: str | torch.device = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encode_batch([f"Voice: {c}" for c in captions], device=device)

    def encode_style(self, captions: Sequence[str], *, device: str | torch.device = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encode_batch([f"Style: {c}" for c in captions], device=device)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def load_audio_48k(path: str | Path, *, target_sr: int = 48000, normalize_db: float = -16.0) -> torch.Tensor:
    """Load audio file, resample to 48 kHz mono, normalize loudness to -16 dB RMS, return `(1, 1, T)`."""
    wav_np, sr = sf.read(str(path), dtype="float32")
    if wav_np.ndim > 1:
        wav_np = wav_np.mean(axis=-1)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        wav_np = resample_poly(wav_np, int(target_sr) // g, int(sr) // g).astype(np.float32)
    rms = float(np.sqrt(np.mean(wav_np ** 2) + 1e-12))
    target_rms = 10.0 ** (float(normalize_db) / 20.0)
    if rms > 1e-6:
        wav_np = wav_np * (target_rms / rms)
    peak = float(np.max(np.abs(wav_np)) + 1e-12)
    if peak > 1.0:
        wav_np = wav_np / peak
    return torch.from_numpy(np.ascontiguousarray(wav_np, dtype=np.float32)).view(1, 1, -1)


def resample_to_16k(wav_48k: np.ndarray) -> np.ndarray:
    return resample_poly(np.asarray(wav_48k, dtype=np.float32).reshape(-1), 1, 3).astype(np.float32)


def compute_sisdr(pred: torch.Tensor, ref: torch.Tensor) -> float:
    p = pred.detach().float().flatten()
    r = ref.detach().float().flatten()
    n = min(p.numel(), r.numel())
    p, r = p[:n], r[:n]
    p = p - p.mean()
    r = r - r.mean()
    dot = torch.dot(p, r)
    s_target = (dot / (torch.dot(r, r) + 1e-12)) * r
    e_noise = p - s_target
    ratio = (torch.dot(s_target, s_target) + 1e-12) / (torch.dot(e_noise, e_noise) + 1e-12)
    return float(10.0 * torch.log10(ratio).item())


def compute_high_freq_ratio(wav_48k: np.ndarray, sr: int = 48000) -> float:
    """High-frequency (>3 kHz) to total spectral energy ratio (sensitive to whisper/breathy speech)."""
    w = torch.from_numpy(np.asarray(wav_48k, dtype=np.float32).flatten())
    if w.numel() < 2048:
        return 0.0
    spec = torch.stft(w, n_fft=1024, hop_length=256, window=torch.hann_window(1024), return_complex=True).abs().pow(2)
    # bin k corresponds to k * sr / 1024; 3000 Hz -> bin ~64
    hf = float(spec[64:].sum().item())
    tot = float(spec[2:].sum().item()) + 1e-12
    return hf / tot


# ---------------------------------------------------------------------------
# Held-out Evaluation Suite covering ALL 5 features + Duration + Codec
# ---------------------------------------------------------------------------


@dataclass
class EvalCase:
    name: str
    category: str  # design | clone | style | tag | continuation | general
    text: str
    expected_spoken: str  # Clean Japanese text for ASR CER (empty if non-verbal heavy)
    voice_caption: Optional[str] = None
    style_caption: Optional[str] = None
    ref_audio_path: Optional[str] = None
    prefix_audio_path: Optional[str] = None
    prefix_text: Optional[str] = None
    seed: int = 42


def build_eval_suite(
    samples_dir: str | Path = "/models/v5_small/samples",
    bench_dir: str | Path = "/bench",
) -> Tuple[List[EvalCase], List[str]]:
    """Build strictly held-out evaluation suite (all 5 v5 features) + codec test wav paths."""
    sdir = Path(samples_dir)
    bdir = Path(bench_dir)
    ref1 = str(sdir / "clone_ref1.wav")
    ref2 = str(sdir / "clone_ref2.wav")
    cont_pre = str(sdir / "continuation_prefix.wav")

    # Collect held-out real audio from /bench (use tail indices so calibration uses head indices!)
    jvs_refs: List[Tuple[str, str]] = []
    jsut_heldout: List[Tuple[str, str]] = []
    if (bdir / "jvs.jsonl").is_file():
        lines = (bdir / "jvs.jsonl").read_text(encoding="utf-8").splitlines()
        for ln in lines[-12:]:
            row = json.loads(ln)
            ap = bdir / row["audio"]
            if ap.is_file():
                jvs_refs.append((str(ap), row["text"]))
    if (bdir / "jsut.jsonl").is_file():
        lines = (bdir / "jsut.jsonl").read_text(encoding="utf-8").splitlines()
        for ln in lines[-20:]:
            row = json.loads(ln)
            ap = bdir / row["audio"]
            if ap.is_file():
                jsut_heldout.append((str(ap), row["text"]))

    cases: List[EvalCase] = [
        # 1. Voice Design (JA & EN)
        EvalCase(
            name="design_ja_male_calm",
            category="design",
            text="本日はお越しいただき、誠にありがとうございます。どうぞごゆっくりお過ごしください。",
            expected_spoken="本日はお越しいただき誠にありがとうございますどうぞごゆっくりお過ごしください",
            voice_caption="温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。",
            style_caption="落ち着いた丁寧な話し方。一定のペースで、明瞭に語る。",
            seed=101,
        ),
        EvalCase(
            name="design_en_female_cheerful",
            category="design",
            text="本日はお越しいただき、誠にありがとうございます。どうぞごゆっくりお過ごしください。",
            expected_spoken="本日はお越しいただき誠にありがとうございますどうぞごゆっくりお過ごしください",
            voice_caption="A young woman with a bright, clear, slightly high-pitched voice.",
            style_caption="Cheerful and energetic, speaking briskly with crisp articulation.",
            seed=102,
        ),
        EvalCase(
            name="design_ja_male_energetic",
            category="design",
            text="新しいプロジェクトがいよいよ始まります。みんなで力を合わせて頑張りましょう。",
            expected_spoken="新しいプロジェクトがいよいよ始まりますみんなで力を合わせて頑張りましょう",
            voice_caption="温かみのある響きと、滑らかで澄んだ低めの音域を持つ大人の男性の声。",
            style_caption="明るく元気な話し方。テンポはやや速めで、はきはきと発音する。",
            seed=103,
        ),
        # 2. Voice Cloning
        EvalCase(
            name="clone_official_ref1",
            category="clone",
            text="おはようございます。今日も一日、よろしくお願いします。",
            expected_spoken="おはようございます今日も一日よろしくお願いします",
            ref_audio_path=ref1,
            seed=201,
        ),
        EvalCase(
            name="clone_official_ref2",
            category="clone",
            text="おはようございます。今日も一日、よろしくお願いします。",
            expected_spoken="おはようございます今日も一日よろしくお願いします",
            ref_audio_path=ref2,
            seed=202,
        ),
        EvalCase(
            name="clone_with_style",
            category="style",
            text="手続きは以上です。何かあれば、いつでも聞いてくださいね。",
            expected_spoken="手続きは以上です何かあればいつでも聞いてくださいね",
            ref_audio_path=ref1,
            style_caption="優しく穏やかな口調で、ゆっくりと安心感を与えて話す。",
            seed=203,
        ),
        # 3. Tag Control (free-form + scoped: whisper, emphasis, fast, slow)
        EvalCase(
            name="tag_whisper",
            category="tag",
            text="[soft breathy giggle]もう、そんなこと言って。<whisper>ここだけの話だよ。</whisper>",
            expected_spoken="もうそんなこと言ってここだけの話だよ",
            voice_caption="A young woman with a soft, expressive voice.",
            seed=301,
        ),
        EvalCase(
            name="tag_emphasis",
            category="tag",
            text="[stern, commanding]いいか、<emphasis>必ず時間通りに</emphasis>来い。",
            expected_spoken="いいか必ず時間通りに来い",
            voice_caption="落ち着いた低い声の大人の男性。",
            seed=302,
        ),
        EvalCase(
            name="tag_fast",
            category="tag",
            text="<fast>明日の天気は全国的に晴れで、気温も高くなる見込みです。</fast>",
            expected_spoken="明日の天気は全国的に晴れで気温も高くなる見込みです",
            voice_caption="明瞭で聴き取りやすいニュースアナウンサー風の女性の声。",
            seed=303,
        ),
        EvalCase(
            name="tag_slow",
            category="tag",
            text="<slow>明日の天気は全国的に晴れで、気温も高くなる見込みです。</slow>",
            expected_spoken="明日の天気は全国的に晴れで気温も高くなる見込みです",
            voice_caption="明瞭で聴き取りやすいニュースアナウンサー風の女性の声。",
            seed=304,
        ),
        # 4. Continuation (exact official v5 sample!)
        EvalCase(
            name="continuation_official",
            category="continuation",
            text="[amused]机の引き出しを開けたら、小学生のときの日記が出てきたんです。[soft breathy chuckle]<emphasis>全然</emphasis>読めない字で。",
            expected_spoken="机の引き出しを開けたら小学生のときの日記が出てきたんです全然読めない字で",
            prefix_audio_path=cont_pre,
            prefix_text="[relaxed, conversational]この前、久しぶりに実家に帰ったんですよ。[audible inhalation]そしたら、部屋が昔のまま残っていて。",
            seed=401,
        ),
    ]

    # Add held-out JVS cloning & JSUT general utterances
    if len(jvs_refs) >= 2:
        cases.append(
            EvalCase(
                name="clone_jvs_heldout_1",
                category="clone",
                text="図書館の静かな部屋で、古い歴史の本をゆっくりと読み進めた。",
                expected_spoken="図書館の静かな部屋で古い歴史の本をゆっくりと読み進めた",
                ref_audio_path=jvs_refs[0][0],
                seed=211,
            )
        )
        cases.append(
            EvalCase(
                name="clone_jvs_heldout_2",
                category="clone",
                text="春の風が心地よく吹き抜け、桜の花びらが舞い散っている。",
                expected_spoken="春の風が心地よく吹き抜け桜の花びらが舞い散っている",
                ref_audio_path=jvs_refs[1][0],
                seed=212,
            )
        )
    for idx, (_ap, txt) in enumerate(jsut_heldout[:4]):
        cases.append(
            EvalCase(
                name=f"general_jsut_{idx}",
                category="general",
                text=txt,
                expected_spoken=txt,
                ref_audio_path=ref1 if idx % 2 == 0 else ref2,
                seed=500 + idx,
            )
        )

    codec_wavs = [ref1, ref2, cont_pre] + [p for p, _ in jvs_refs[:3]] + [p for p, _ in jsut_heldout[:2]]
    return cases, codec_wavs


@torch.inference_mode()
def synthesize_case(
    model: IrodoriTTSv5,
    dacvae: SemanticDACVAE,
    tokenizer: IrodoriTokenizer,
    case: EvalCase,
    *,
    num_steps: int = 32,
    fixed_frames: Optional[int] = None,
    device: str | torch.device = "cuda",
) -> Dict[str, Any]:
    """Synthesize a single `EvalCase` deterministically from `case.seed`."""
    dev = torch.device(device)
    full_text = f"{case.prefix_text}{case.text}" if case.prefix_text else case.text
    text_ids, text_mask = tokenizer.encode_batch([full_text], device=dev)
    dur_text_ids, dur_text_mask = tokenizer.encode_batch([case.text], device=dev)

    ref_latent = ref_mask = None
    if case.ref_audio_path:
        wav_ref = load_audio_48k(case.ref_audio_path).to(dev)
        ref_latent = dacvae.encode(wav_ref.to(next(dacvae.parameters()).dtype)).float()
        ref_mask = torch.ones(ref_latent.shape[:2], device=dev, dtype=torch.bool)

    voice_ids = voice_mask = None
    if case.voice_caption:
        voice_ids, voice_mask = tokenizer.encode_voice([case.voice_caption], device=dev)

    style_ids = style_mask = None
    if case.style_caption:
        style_ids, style_mask = tokenizer.encode_style([case.style_caption], device=dev)

    prefix_latent = prefix_mask = None
    if case.prefix_audio_path:
        wav_pre = load_audio_48k(case.prefix_audio_path).to(dev)
        prefix_latent = dacvae.encode(wav_pre.to(next(dacvae.parameters()).dtype)).float()
        prefix_mask = torch.ones(prefix_latent.shape[:2], device=dev, dtype=torch.bool)

    cond = model.encode_conditions(
        text_ids=text_ids,
        text_mask=text_mask,
        ref_latent=ref_latent,
        ref_mask=ref_mask,
        voice_ids=voice_ids,
        voice_mask=voice_mask,
        style_ids=style_ids,
        style_mask=style_mask,
        prefix_latent=prefix_latent,
        prefix_mask=prefix_mask,
    )

    # Duration prediction on the target text only
    if case.prefix_text:
        dur_cond = model.encode_conditions(
            text_ids=dur_text_ids,
            text_mask=dur_text_mask,
            ref_latent=ref_latent,
            ref_mask=ref_mask,
            voice_ids=voice_ids,
            voice_mask=voice_mask,
            style_ids=style_ids,
            style_mask=style_mask,
        )
        pred_frames = float(model.predict_duration_frames(dur_cond, dur_text_ids)[0].item())
    else:
        pred_frames = float(model.predict_duration_frames(cond, text_ids)[0].item())

    n_frames = int(fixed_frames) if fixed_frames is not None else max(25, min(600, int(round(pred_frames))))
    latent_mask = torch.ones((1, n_frames), device=dev, dtype=torch.bool)

    untagged_text = None
    if has_tags(full_text):
        plain = strip_tags(full_text)
        if plain:
            u_ids, u_mask = tokenizer.encode_batch([plain], device=dev)
            u_state = model.encode_text(u_ids, u_mask)
            untagged_text = (u_state, u_mask)

    lat = model.sample_rf(
        cond,
        latent_mask,
        guidance=CfgGuidance(),
        num_steps=num_steps,
        seed=case.seed,
        untagged_text=untagged_text,
    )

    # Continuation decodes with last 25 frames (1s) of prefix for seamless boundary, then slices
    if prefix_latent is not None:
        seam_ctx = prefix_latent[:, -min(25, prefix_latent.shape[1]) :, :]
        dec_in = torch.cat([seam_ctx, lat], dim=1)
        wav_full = dacvae.decode(dec_in.to(next(dacvae.parameters()).dtype)).float()
        cut = seam_ctx.shape[1] * dacvae.hop_length
        wav = wav_full[:, :, cut:]
    else:
        lat_trim = trim_tail(lat[0]).unsqueeze(0)
        wav = dacvae.decode(lat_trim.to(next(dacvae.parameters()).dtype)).float()

    return {
        "name": case.name,
        "category": case.category,
        "pred_frames": pred_frames,
        "n_frames": n_frames,
        "latent": lat[0].detach().cpu(),  # (n_frames, 32)
        "wav": wav[0, 0].detach().cpu().numpy(),  # 48 kHz mono float32
        "cond": cond,
        "ref_latent": ref_latent.detach().cpu() if ref_latent is not None else None,
        "prefix_wav_tail": None,
    }


@torch.inference_mode()
def evaluate_full(
    model: IrodoriTTSv5,
    dacvae: SemanticDACVAE,
    tokenizer: IrodoriTokenizer,
    cases: Sequence[EvalCase],
    codec_wavs: Sequence[str],
    *,
    asr_model: Optional[ChibiASR] = None,
    baseline_cache: Optional[Dict[str, Any]] = None,
    teacher_spk_encoder: Optional[IrodoriTTSv5] = None,
    num_steps: int = 32,
    device: str | torch.device = "cuda",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run full all-feature evaluation and return `(metrics_summary, per_case_cache)`."""
    dev = torch.device(device)
    dac_dt = next(dacvae.parameters()).dtype

    # 1. DACVAE Codec roundtrip evaluation
    codec_sisdrs: List[float] = []
    codec_mcds: List[float] = []
    codec_stfts: List[float] = []
    codec_enc_cos: List[float] = []
    codec_ref_cache: Dict[str, Any] = {}
    for wp in codec_wavs:
        wav = load_audio_48k(wp).to(dev)
        # Cap to 4 seconds for fast deterministic evaluation
        wav = wav[:, :, : min(wav.shape[-1], 48000 * 4)]
        z = dacvae.encode(wav.to(dac_dt)).float()
        rec = dacvae.decode(z.to(dac_dt)).float()
        if baseline_cache is not None and wp in baseline_cache.get("codec", {}):
            ref_z = baseline_cache["codec"][wp]["z"].to(dev)
            ref_rec = baseline_cache["codec"][wp]["rec"].to(dev)
            codec_enc_cos.append(float(F.cosine_similarity(z.flatten(), ref_z.flatten(), dim=0).item()))
            codec_sisdrs.append(compute_sisdr(rec, ref_rec))
            m = compute_mel_mcd_stft(rec.cpu(), ref_rec.cpu(), sr=48000)
            codec_mcds.append(m["mcd_db"])
            codec_stfts.append(m["stft_log_l1"])
        else:
            codec_sisdrs.append(compute_sisdr(rec, wav))
            m = compute_mel_mcd_stft(rec.cpu(), wav.cpu(), sr=48000)
            codec_mcds.append(m["mcd_db"])
            codec_stfts.append(m["stft_log_l1"])
        codec_ref_cache[wp] = {"z": z.detach().cpu(), "rec": rec.detach().cpu()}

    # 2. All-feature TTS synthesis evaluation
    per_case: Dict[str, Any] = {}
    cers: List[float] = []
    mcd_vs_base: List[float] = []
    stft_vs_base: List[float] = []
    lat_cos_vs_base: List[float] = []
    dur_maes: List[float] = []
    clone_spk_sims: List[float] = []
    spk_model = teacher_spk_encoder if teacher_spk_encoder is not None else model

    for case in cases:
        fixed_f = None
        if baseline_cache is not None and case.name in baseline_cache.get("cases", {}):
            fixed_f = int(baseline_cache["cases"][case.name]["n_frames"])
        res = synthesize_case(
            model, dacvae, tokenizer, case, num_steps=num_steps, fixed_frames=fixed_f, device=dev
        )
        wav_48k = res["wav"]

        # Roundtrip CER via FP32 chibi-asr
        cer_val = None
        asr_hyp = ""
        if asr_model is not None and case.expected_spoken:
            wav_16k = resample_to_16k(wav_48k)
            hyp = recognize(asr_model, wav_16k, device=dev, use_rescoring=True).text
            asr_hyp = hyp
            cer_val = float(compute_cer([hyp], [case.expected_spoken]))
            cers.append(cer_val)

        # Speaker similarity for cloning cases (using fixed teacher speaker encoder on synthesized audio!)
        spk_sim = None
        if case.category == "clone" and res["ref_latent"] is not None:
            syn_wav_t = torch.from_numpy(wav_48k).view(1, 1, -1).to(dev)
            syn_z = dacvae.encode(syn_wav_t.to(dac_dt)).float()
            ref_z = res["ref_latent"].to(dev)
            s_ref, _ = spk_model.encode_speaker(
                ref_z.to(spk_model.dtype), torch.ones(ref_z.shape[:2], device=dev, dtype=torch.bool)
            )
            s_syn, _ = spk_model.encode_speaker(
                syn_z.to(spk_model.dtype), torch.ones(syn_z.shape[:2], device=dev, dtype=torch.bool)
            )
            spk_sim = float(F.cosine_similarity(s_ref[:, 0].float(), s_syn[:, 0].float(), dim=-1).item())
            clone_spk_sims.append(spk_sim)

        # Acoustic & latent comparison vs FP32 baseline (same seed/noise & frame count!)
        mcd_b = stft_b = lat_cos_b = dur_err = None
        if baseline_cache is not None and case.name in baseline_cache.get("cases", {}):
            bc = baseline_cache["cases"][case.name]
            m = compute_mel_mcd_stft(wav_48k, bc["wav"], sr=48000)
            mcd_b = m["mcd_db"]
            stft_b = m["stft_log_l1"]
            mcd_vs_base.append(mcd_b)
            stft_vs_base.append(stft_b)
            lc = float(F.cosine_similarity(res["latent"].flatten(), bc["latent"].flatten(), dim=0).item())
            lat_cos_b = lc
            lat_cos_vs_base.append(lc)
            dur_err = abs(res["pred_frames"] - float(bc["pred_frames"]))
            dur_maes.append(dur_err)

        per_case[case.name] = {
            "category": case.category,
            "pred_frames": res["pred_frames"],
            "n_frames": res["n_frames"],
            "cer": cer_val,
            "asr_hyp": asr_hyp,
            "spk_sim": spk_sim,
            "hf_ratio": compute_high_freq_ratio(wav_48k),
            "mcd_vs_base": mcd_b,
            "stft_vs_base": stft_b,
            "lat_cos_vs_base": lat_cos_b,
            "dur_err_frames": dur_err,
            "latent": res["latent"],
            "wav": wav_48k,
        }

    # Feature-specific ratios (tag_fast vs tag_slow duration ratio, tag_whisper HF ratio)
    fast_slow_ratio = None
    if "tag_fast" in per_case and "tag_slow" in per_case:
        fast_slow_ratio = per_case["tag_fast"]["pred_frames"] / max(1.0, per_case["tag_slow"]["pred_frames"])

    summary: Dict[str, Any] = {
        "rt_cer_pct": round(100.0 * float(np.mean(cers)), 2) if cers else None,
        "clone_spk_cos": round(float(np.mean(clone_spk_sims)), 4) if clone_spk_sims else None,
        "fast_slow_dur_ratio": round(float(fast_slow_ratio), 4) if fast_slow_ratio is not None else None,
        "whisper_hf_ratio": round(float(per_case["tag_whisper"]["hf_ratio"]), 4) if "tag_whisper" in per_case else None,
        "e2e_mcd_vs_base_db": round(float(np.mean(mcd_vs_base)), 3) if mcd_vs_base else 0.0,
        "e2e_stft_vs_base": round(float(np.mean(stft_vs_base)), 4) if stft_vs_base else 0.0,
        "e2e_lat_cos_vs_base": round(float(np.mean(lat_cos_vs_base)), 4) if lat_cos_vs_base else 1.0,
        "dur_mae_frames": round(float(np.mean(dur_maes)), 2) if dur_maes else 0.0,
        "codec_sisdr_db": round(float(np.mean(codec_sisdrs)), 2) if codec_sisdrs else None,
        "codec_mcd_db": round(float(np.mean(codec_mcds)), 3) if codec_mcds else None,
        "codec_stft_l1": round(float(np.mean(codec_stfts)), 4) if codec_stfts else None,
        "codec_enc_cos": round(float(np.mean(codec_enc_cos)), 5) if codec_enc_cos else 1.0,
        "per_case_summary": {
            k: {
                kk: (round(vv, 4) if isinstance(vv, float) else vv)
                for kk, vv in v.items()
                if kk not in ("latent", "wav")
            }
            for k, v in per_case.items()
        },
    }
    cache = {"cases": per_case, "codec": codec_ref_cache}
    return summary, cache
