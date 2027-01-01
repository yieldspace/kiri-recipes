"""Whisper (AED Transformer) Adapter for Kiri.

Supports openai/whisper-small, whisper-large-v3, whisper-large-v3-turbo, etc.
Maps:
  - Encoder layers 0..L_enc-1:
      * self_attn.{q_proj, k_proj, v_proj, out_proj} -> SubspaceSite (DW-C-SVD)
      * fc1 / fc2 -> NeuronSite (Contrastive Schur-complement + SCC)
  - Decoder layers 0..L_dec-1:
      * self_attn.{q_proj, k_proj, v_proj, out_proj} -> SubspaceSite
      * encoder_attn.{q_proj, k_proj, v_proj, out_proj} -> SubspaceSite
      * fc1 / fc2 -> NeuronSite
  - Tied decoder.embed_tokens + proj_out -> VocabSite (with Japanese + special token guard!)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn

from kiri.sites import CircuitSite, NeuronSite, SubspaceSite, VocabSite


_JA_RE = re.compile(r"[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")
_ASCII_RE = re.compile(r"^[\x00-\x7f]+$")

WHISPER_AR_DECODER_GROUP_WEIGHTS: Dict[str, float] = {
    "dec_ffn": 4.0,
    "dec_self_attn": 4.0,
    "dec_encoder_attn": 4.0,
    "enc_ffn": 1.0,
    "enc_attn": 1.0,
}


def build_whisper_ja_mandatory_tokens(
    tokenizer,
    vocab_size: int,
    include_latin: bool = True,
    include_timestamps: bool = False,
) -> List[int]:
    """Identify mandatory token IDs for lossless Japanese Whisper decoding.

    Keeps:
      - Special tokens (SOT, EOT, <|ja|>, <|en|>, <|transcribe|>, <|translate|>, <|notimestamps|>, <|nospeech|>, etc.)
      - Single-byte tokens (for exact byte fallback on rare Kanji!)
      - Tokens decoding to Japanese kana/kanji/punctuation (or containing partial UTF-8 JA bytes)
      - Optionally ASCII/digits/English punctuation
    """
    keep: Set[int] = set()

    # Always keep control/language/task special tokens (Whisper special range starts around 50257)
    sot = getattr(tokenizer, "sot", 50258)
    eot = getattr(tokenizer, "eot", 50257)
    for tok_id in range(max(0, eot - 2), min(vocab_size, 50365)):
        keep.add(tok_id)
    if include_timestamps:
        for tok_id in range(50365, vocab_size):
            keep.add(tok_id)

    for special_id in getattr(tokenizer, "all_special_ids", []):
        if 0 <= special_id < vocab_size:
            keep.add(int(special_id))

    # Exact token classification WITHOUT relying on tokenizer.byte_decoder (removed in transformers >=4.57)!
    # Keep:
    #   1. All special/control tokens (eot..notimestamps + all_special_ids)
    #   2. All single-byte UTF-8 tokens (exact lossless fallback for ANY rare Kanji or symbol!)
    #   3. All Japanese tokens encodable in cp932 (ALL 6,355 JIS Level 1+2 Kanji, Kana, JP punct!)
    #   4. Short ASCII tokens (digits/letters/punct, len <= 2) for acronyms/numbers/English loanwords
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for _tok_str, tok_id in vocab.items():
        tid = int(tok_id)
        if tid < 0 or tid >= vocab_size or tid >= 50257:
            continue
        decoded = tokenizer.decode([tid])
        if len(decoded) == 0:
            # Byte-level partial UTF-8 token (e.g., 1-byte fallback building block) — keep!
            keep.add(tid)
            continue
        if "\ufffd" in decoded:
            # Partial UTF-8 byte token; keep ONLY short 1-2 byte sequences used by Japanese UTF-8
            if len(decoded) <= 1:
                keep.add(tid)
            continue
        if _JA_RE.search(decoded) and len(decoded) <= 8:
            try:
                decoded.encode("cp932")
                keep.add(tid)
            except UnicodeEncodeError:
                pass
        elif include_latin and _ASCII_RE.match(decoded) and len(decoded.strip()) <= 2 and len(decoded) <= 2:
            keep.add(tid)

    # Guarantee at least eot/sot
    for tid in (eot, sot):
        if 0 <= tid < vocab_size:
            keep.add(int(tid))
    return sorted(keep)


def extract_whisper_sites(
    model: nn.Module,
    include_subspaces: bool = True,
    include_vocab: bool = False,
    mandatory_vocab_ids: Optional[List[int]] = None,
    min_neuron_ratio: float = 0.08,
    min_subspace_ratio: float = 0.12,
    carve_encoder_subspaces: bool = True,
    carve_decoder_subspaces: bool = True,
) -> List[CircuitSite]:
    """Extract ordered typed CircuitSites from a HF WhisperForConditionalGeneration model."""
    sites: List[CircuitSite] = []
    enc = model.model.encoder
    dec = model.model.decoder
    stage = 0

    for i, layer in enumerate(enc.layers):
        if not (hasattr(layer, "self_attn") and hasattr(layer, "fc1") and hasattr(layer, "fc2")):
            continue
        if include_subspaces and carve_encoder_subspaces:
            for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                mod = getattr(layer.self_attn, proj_name)
                sites.append(
                    SubspaceSite(
                        name=f"enc.{i}.self_attn.{proj_name}",
                        stage=stage,
                        group="enc_attn",
                        module=mod,
                        path=f"model.encoder.layers.{i}.self_attn.{proj_name}",
                        min_keep_ratio=min_subspace_ratio,
                    )
                )
        sites.append(
            NeuronSite(
                name=f"enc.{i}.fc",
                stage=stage,
                group="enc_ffn",
                up_module=layer.fc1,
                down_module=layer.fc2,
                up_path=f"model.encoder.layers.{i}.fc1",
                down_path=f"model.encoder.layers.{i}.fc2",
                min_keep_ratio=min_neuron_ratio,
            )
        )
        stage += 1

    for i, layer in enumerate(dec.layers):
        if not (hasattr(layer, "self_attn") and hasattr(layer, "fc1") and hasattr(layer, "fc2")):
            continue
        if include_subspaces and carve_decoder_subspaces:
            for attn_name in ("self_attn", "encoder_attn"):
                attn_mod = getattr(layer, attn_name)
                for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    mod = getattr(attn_mod, proj_name)
                    sites.append(
                        SubspaceSite(
                            name=f"dec.{i}.{attn_name}.{proj_name}",
                            stage=stage,
                            group=f"dec_{attn_name}",
                            module=mod,
                            path=f"model.decoder.layers.{i}.{attn_name}.{proj_name}",
                            min_keep_ratio=min_subspace_ratio,
                        )
                    )
        sites.append(
            NeuronSite(
                name=f"dec.{i}.fc",
                stage=stage,
                group="dec_ffn",
                up_module=layer.fc1,
                down_module=layer.fc2,
                up_path=f"model.decoder.layers.{i}.fc1",
                down_path=f"model.decoder.layers.{i}.fc2",
                min_keep_ratio=min_neuron_ratio,
            )
        )
        stage += 1

    if include_vocab and hasattr(model, "proj_out"):
        sites.append(
            VocabSite(
                name="vocab.shared",
                stage=stage,
                group="vocab",
                embed_module=dec.embed_tokens,
                lm_head_module=model.proj_out,
                embed_path="model.decoder.embed_tokens",
                lm_head_path="proj_out",
                tied=True,
                mandatory_ids=mandatory_vocab_ids or [],
                expand_output=True,
            )
        )

    return sites


def make_whisper_profile(
    processor=None,
    lang: str = "ja",
    use_graph: bool = False,
    include_subspaces: bool = True,
    include_vocab: bool = False,
    min_neuron_ratio: float = 0.08,
    min_subspace_ratio: float = 0.12,
    carve_encoder_subspaces: bool = True,
    carve_decoder_subspaces: bool = True,
    include_latin: bool = True,
    include_timestamps: bool = False,
):
    """Build a `ModelProfile` specializing KIRI's unified pipeline for Whisper AED models."""
    from kiri.profiles import ModelProfile

    def _run_fn(model: nn.Module, batch):
        if isinstance(batch, dict):
            model_keys = {"input_features", "attention_mask", "decoder_input_ids", "decoder_attention_mask", "labels"}
            kw = {k: v for k, v in batch.items() if k in model_keys}
            return model(**kw)
        if isinstance(batch, (tuple, list)):
            return model(*batch)
        return model(batch)

    def _active_lengths_fn(_model: nn.Module, batch, sites: Sequence[CircuitSite]):
        if not isinstance(batch, dict):
            return None
        enc_lens = batch.get("enc_lens")
        dec_lens = batch.get("dec_lens")
        if enc_lens is None and dec_lens is None:
            return None
        lens_map = {}
        for s in sites:
            nm = s.name
            if "encoder_attn.k_proj" in nm or "encoder_attn.v_proj" in nm:
                if enc_lens is not None:
                    lens_map[nm] = enc_lens
            elif nm.startswith("enc.") or "model.encoder" in nm:
                if enc_lens is not None:
                    lens_map[nm] = enc_lens
            elif nm.startswith("dec.") or "model.decoder" in nm:
                if dec_lens is not None:
                    lens_map[nm] = dec_lens
        return lens_map if lens_map else None

    def _batch_utterances_fn(batch) -> int:
        if isinstance(batch, dict):
            for k in ("input_features", "decoder_input_ids", "labels"):
                t = batch.get(k)
                if isinstance(t, torch.Tensor) and t.ndim >= 1:
                    return int(t.shape[0])
        elif isinstance(batch, (tuple, list)) and batch and isinstance(batch[0], torch.Tensor):
            return int(batch[0].shape[0])
        return 1

    def _mandatory_vocab_fn(model: nn.Module) -> List[int]:
        if processor is None:
            return []
        tok = getattr(processor, "tokenizer", processor)
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", 51865)
        if lang == "ja":
            return build_whisper_ja_mandatory_tokens(
                tok, int(vocab_size), include_latin=include_latin, include_timestamps=include_timestamps
            )
        return sorted({int(i) for i in getattr(tok, "all_special_ids", []) if 0 <= int(i) < int(vocab_size)})

    def _discover_sites_fn(model: nn.Module, _batches):
        mand = _mandatory_vocab_fn(model) if include_vocab else None
        s = extract_whisper_sites(
            model,
            include_subspaces=include_subspaces,
            include_vocab=include_vocab,
            mandatory_vocab_ids=mand,
            min_neuron_ratio=min_neuron_ratio,
            min_subspace_ratio=min_subspace_ratio,
            carve_encoder_subspaces=carve_encoder_subspaces,
            carve_decoder_subspaces=carve_decoder_subspaces,
        )
        return s, []

    def _polish_forward_fn(model: nn.Module, batch):
        out = _run_fn(model, batch)
        logits = out.logits if hasattr(out, "logits") else out
        if isinstance(batch, dict):
            mask = batch.get("decoder_attention_mask")
            if mask is not None:
                return logits, mask
        return logits

    return ModelProfile(
        name="whisper",
        run_fn=_run_fn,
        active_lengths_fn=_active_lengths_fn,
        batch_utterances_fn=_batch_utterances_fn,
        discover_sites_fn=(None if use_graph else _discover_sites_fn),
        mandatory_vocab_fn=_mandatory_vocab_fn if processor is not None else None,
        activation_for_site_fn=lambda _s: "gelu",
        polish_forward_fn=_polish_forward_fn,
    )


def make_whisper_hybrid_site_spec_fn(
    enc_ffn: str = "e8_2p0",
    enc_attn: str = "e8_3p0",
    dec_ffn: str = "w4",
    dec_attn: str = "w8",
    dec_cross_attn: str = "w8",
):
    """Build an asymmetric Whisper site-quantization policy (aggressive encoder, protected AR decoder)."""
    from kiri.pipeline import make_role_site_spec_fn

    return make_role_site_spec_fn(
        {
            "enc_ffn": enc_ffn,
            "enc_attn": enc_attn,
            "dec_ffn": dec_ffn,
            "dec_self_attn": dec_attn,
            "dec_encoder_attn": dec_cross_attn,
        },
        default_ffn=dec_ffn,
        default_attn=dec_attn,
    )


def get_whisper_prenorm_groups(
    model: nn.Module,
) -> List[Tuple[nn.Module, List[Tuple[str, nn.Module, str]]]]:
    """Return safe Pre-Norm smoothing consumer groups for Whisper encoder & decoder layers.

    For decoder cross-attention, ONLY `q_proj` reads `encoder_attn_layer_norm` (NEVER k_proj/v_proj).
    """
    groups: List[Tuple[nn.Module, List[Tuple[str, nn.Module, str]]]] = []
    for i, layer in enumerate(model.model.encoder.layers):
        if not (hasattr(layer, "self_attn_layer_norm") and hasattr(layer, "self_attn") and hasattr(layer, "fc1")):
            continue
        groups.append(
            (
                layer.self_attn_layer_norm,
                [
                    (f"enc.{i}.self_attn.q_proj", layer.self_attn.q_proj, "cov_ss"),
                    (f"enc.{i}.self_attn.k_proj", layer.self_attn.k_proj, "cov_ss"),
                    (f"enc.{i}.self_attn.v_proj", layer.self_attn.v_proj, "cov_ss"),
                ],
            )
        )
        groups.append(
            (
                layer.final_layer_norm,
                [(f"enc.{i}.fc", layer.fc1, "cov_in")],
            )
        )
    for i, layer in enumerate(model.model.decoder.layers):
        if not (hasattr(layer, "self_attn_layer_norm") and hasattr(layer, "self_attn") and hasattr(layer, "fc1")):
            continue
        groups.append(
            (
                layer.self_attn_layer_norm,
                [
                    (f"dec.{i}.self_attn.q_proj", layer.self_attn.q_proj, "cov_ss"),
                    (f"dec.{i}.self_attn.k_proj", layer.self_attn.k_proj, "cov_ss"),
                    (f"dec.{i}.self_attn.v_proj", layer.self_attn.v_proj, "cov_ss"),
                ],
            )
        )
        groups.append(
            (
                layer.encoder_attn_layer_norm,
                [(f"dec.{i}.encoder_attn.q_proj", layer.encoder_attn.q_proj, "cov_ss")],
            )
        )
        groups.append(
            (
                layer.final_layer_norm,
                [(f"dec.{i}.fc", layer.fc1, "cov_in")],
            )
        )
    return groups
