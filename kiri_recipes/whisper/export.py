"""Multi-Function Graph IR v2 Exporter for Whisper (`WhisperForConditionalGeneration` & compatible models).

Exports encoder + KV-cached autoregressive decoder into a single `kiri_graph.json` (v2) +
single `model.safetensors` bundle with `pipeline.type = "autoregressive"`, ready for
Python `BundleSession` and Browser WebGPU/WASM `KiriBundleSession`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.kit import (
    ConstTensor,
    OneHotStepTable,
    TraceableResidualBypass,
    bundle_runtime_summary,
    extract_anchor_1,
    import_kiri_runtime,
    is_residual_bypass_block,
    is_sub_block_bypass,
    make_sub_block_const,
    normalize_activation_dtype,
)


def _resolve_whisper_parts(model: nn.Module) -> Tuple[nn.Module, nn.Module, Optional[nn.Module], Any]:
    inner = getattr(model, "model", model)
    encoder = getattr(inner, "encoder")
    decoder = getattr(inner, "decoder")
    proj_out = getattr(model, "proj_out", getattr(inner, "proj_out", None))
    cfg = getattr(model, "config", getattr(inner, "config", None))
    return encoder, decoder, proj_out, cfg


def _get_activation_name(layer: nn.Module, cfg: Any) -> str:
    act = getattr(cfg, "activation_function", None) if cfg is not None else None
    if act:
        return str(act).lower()
    fn = getattr(layer, "activation_fn", None)
    if fn is F.silu or isinstance(fn, nn.SiLU):
        return "silu"
    if fn is F.relu or isinstance(fn, nn.ReLU):
        return "relu"
    return "gelu"


def _apply_act(x: torch.Tensor, act_name: str) -> torch.Tensor:
    if act_name == "silu":
        return F.silu(x)
    if act_name == "relu":
        return F.relu(x)
    return F.gelu(x)


def _prepare_cpu_f32_whisper(model: nn.Module) -> nn.Module:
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


def _infer_attn_heads(attn: nn.Module, d_model: int, cfg: Any, is_decoder: bool) -> Tuple[int, int]:
    num_heads = getattr(attn, "num_heads", None)
    if num_heads is None and cfg is not None:
        attr = "decoder_attention_heads" if is_decoder else "encoder_attention_heads"
        num_heads = getattr(cfg, attr, getattr(cfg, "num_attention_heads", None))
    if num_heads is None:
        raise ValueError("Could not determine attention num_heads for Whisper model")
    h = int(num_heads)
    head_dim = int(getattr(attn, "head_dim", d_model // h))
    return h, head_dim


class _TraceableWhisperEncoderLayer(nn.Module):
    def __init__(self, layer: nn.Module, d_model: int, cfg: Any) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.act_name = _get_activation_name(layer, cfg)
        self.self_attn_layer_norm = layer.self_attn_layer_norm
        self.attn_bypass = is_sub_block_bypass(layer.self_attn)
        self.attn_const = make_sub_block_const(layer.self_attn) if self.attn_bypass else None
        if not self.attn_bypass:
            self.h, self.head_dim = _infer_attn_heads(layer.self_attn, d_model, cfg, is_decoder=False)
            self.q_proj = layer.self_attn.q_proj
            self.k_proj = layer.self_attn.k_proj
            self.v_proj = layer.self_attn.v_proj
            self.out_proj = layer.self_attn.out_proj

        self.final_layer_norm = layer.final_layer_norm
        self.fc1 = getattr(layer, "fc1", None)
        self.fc2 = getattr(layer, "fc2", None)
        self.ffn_mod = getattr(layer, "ffn", None)

    def forward(self, x: torch.Tensor, anchor_1: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        if not self.attn_bypass:
            h_in = self.self_attn_layer_norm(x)
            q = self.q_proj(h_in).reshape(b, t, self.h, self.head_dim).transpose(1, 2)
            k = self.k_proj(h_in).reshape(b, t, self.h, self.head_dim).transpose(1, 2)
            v = self.v_proj(h_in).reshape(b, t, self.h, self.head_dim).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.out_proj(a.transpose(1, 2).reshape(b, t, self.d_model))
        elif self.attn_const is not None:
            x = x + self.attn_const(anchor_1)

        h_ff = self.final_layer_norm(x)
        if self.ffn_mod is not None:
            x = x + self.ffn_mod(h_ff)
        elif self.fc1 is not None and self.fc2 is not None:
            x = x + self.fc2(_apply_act(self.fc1(h_ff), self.act_name))
        return x


class WhisperEncoderWrapper(nn.Module):
    """Traceable Whisper encoder (`input_features: [1, n_mels, T_mel] -> enc_hidden: [1, T_enc, d_model]`)."""

    def __init__(self, model: nn.Module, *, n_frames: Optional[int] = None) -> None:
        super().__init__()
        encoder, _dec, _proj, cfg = _resolve_whisper_parts(model)
        self.conv1 = encoder.conv1
        self.conv2 = encoder.conv2
        pos_w = encoder.embed_positions.weight.detach().float()
        self.max_source_positions = int(n_frames) if n_frames is not None else int(pos_w.shape[0])
        self.d_model = int(pos_w.shape[1])
        self.pos_emb_const = ConstTensor(pos_w[: self.max_source_positions].unsqueeze(0))

        layers: List[nn.Module] = []
        self._is_bypass: List[bool] = []
        for layer in encoder.layers:
            if is_residual_bypass_block(layer):
                layers.append(TraceableResidualBypass(layer))
                self._is_bypass.append(True)
            else:
                layers.append(_TraceableWhisperEncoderLayer(layer, self.d_model, cfg))
                self._is_bypass.append(False)
        self.layers = nn.ModuleList(layers)
        self.layer_norm = encoder.layer_norm

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        anchor_1 = extract_anchor_1(input_features)
        x = F.gelu(self.conv1(input_features))
        x = F.gelu(self.conv2(x))
        x = x.transpose(1, 2)
        x = x + self.pos_emb_const(anchor_1)
        for layer in self.layers:
            x = layer(x, anchor_1)
        return self.layer_norm(x)


class _TraceableWhisperDecoderLayer(nn.Module):
    def __init__(
        self,
        layer: nn.Module,
        layer_idx: int,
        d_model: int,
        max_target_positions: int,
        cfg: Any,
    ) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.d_model = int(d_model)
        self.act_name = _get_activation_name(layer, cfg)

        self.self_attn_layer_norm = layer.self_attn_layer_norm
        self.self_h, self.self_hd = _infer_attn_heads(layer.self_attn, d_model, cfg, is_decoder=True)
        self.self_q = layer.self_attn.q_proj
        self.self_k = layer.self_attn.k_proj
        self.self_v = layer.self_attn.v_proj
        self.self_out = layer.self_attn.out_proj
        self.kv_k = kr.KVCacheUpdate(max_len=int(max_target_positions), axis=2, slot=f"dec.{layer_idx}.self_k")
        self.kv_v = kr.KVCacheUpdate(max_len=int(max_target_positions), axis=2, slot=f"dec.{layer_idx}.self_v")

        self.encoder_attn_layer_norm = layer.encoder_attn_layer_norm
        self.cross_h, self.cross_hd = _infer_attn_heads(layer.encoder_attn, d_model, cfg, is_decoder=True)
        self.cross_q = layer.encoder_attn.q_proj
        self.cross_k = layer.encoder_attn.k_proj
        self.cross_v = layer.encoder_attn.v_proj
        self.cross_out = layer.encoder_attn.out_proj

        self.final_layer_norm = layer.final_layer_norm
        self.fc1 = getattr(layer, "fc1", None)
        self.fc2 = getattr(layer, "fc2", None)
        self.ffn_mod = getattr(layer, "ffn", None)

    def reset_state(self) -> None:
        self.kv_k.reset_state()
        self.kv_v.reset_state()

    def forward(self, x: torch.Tensor, enc_hidden: torch.Tensor) -> torch.Tensor:
        b = 1
        t_q = int(x.shape[1])
        t_enc = int(enc_hidden.shape[1])

        # 1. KV-cached causal self-attention (for single-step S=1, kv_k/kv_v hold 0..pos so causal=False is exact!)
        h1 = self.self_attn_layer_norm(x)
        q = self.self_q(h1).reshape(b, t_q, self.self_h, self.self_hd).transpose(1, 2)
        k = self.self_k(h1).reshape(b, t_q, self.self_h, self.self_hd).transpose(1, 2)
        v = self.self_v(h1).reshape(b, t_q, self.self_h, self.self_hd).transpose(1, 2)
        k_all = self.kv_k(k)
        v_all = self.kv_v(v)
        a_self = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(t_q > 1))
        x = x + self.self_out(a_self.transpose(1, 2).reshape(b, t_q, self.d_model))

        # 2. Cross-attention over encoder hidden states
        h2 = self.encoder_attn_layer_norm(x)
        cq = self.cross_q(h2).reshape(b, t_q, self.cross_h, self.cross_hd).transpose(1, 2)
        ck = self.cross_k(enc_hidden).reshape(b, t_enc, self.cross_h, self.cross_hd).transpose(1, 2)
        cv = self.cross_v(enc_hidden).reshape(b, t_enc, self.cross_h, self.cross_hd).transpose(1, 2)
        a_cross = F.scaled_dot_product_attention(cq, ck, cv, is_causal=False)
        x = x + self.cross_out(a_cross.transpose(1, 2).reshape(b, t_q, self.d_model))

        # 3. FFN
        h3 = self.final_layer_norm(x)
        if self.ffn_mod is not None:
            x = x + self.ffn_mod(h3)
        elif self.fc1 is not None and self.fc2 is not None:
            x = x + self.fc2(_apply_act(self.fc1(h3), self.act_name))
        return x


class WhisperDecodeStepWrapper(nn.Module):
    """Traceable single-step KV-cached Whisper decoder with exact positional embedding tracking.

    Inputs: `(input_ids: [1, 1] int64, enc_hidden: [1, T_enc, d_model], pos_state: [1, max_pos])`
    Outputs: `(logits: [1, 1, vocab], new_pos_state: [1, max_pos])`
    """

    def __init__(self, model: nn.Module, *, max_target_positions: Optional[int] = None) -> None:
        super().__init__()
        _enc, decoder, proj_out, cfg = _resolve_whisper_parts(model)
        self.embed_tokens = decoder.embed_tokens
        pos_w = decoder.embed_positions.weight.detach().float()
        self.max_target_positions = (
            min(int(max_target_positions), int(pos_w.shape[0]))
            if max_target_positions is not None
            else int(pos_w.shape[0])
        )
        self.d_model = int(pos_w.shape[1])
        self.pos_table = OneHotStepTable(pos_w[: self.max_target_positions])

        layers: List[nn.Module] = []
        self._is_bypass: List[bool] = []
        for idx, layer in enumerate(decoder.layers):
            if is_residual_bypass_block(layer):
                layers.append(TraceableResidualBypass(layer))
                self._is_bypass.append(True)
            else:
                layers.append(
                    _TraceableWhisperDecoderLayer(
                        layer, idx, self.d_model, self.max_target_positions, cfg
                    )
                )
                self._is_bypass.append(False)
        self.layers = nn.ModuleList(layers)
        self.layer_norm = decoder.layer_norm
        self.proj_out = proj_out
        if self.proj_out is None:
            w = (
                self.embed_tokens.dequantize_weight(dtype=torch.float32)
                if hasattr(self.embed_tokens, "dequantize_weight")
                else self.embed_tokens.weight.detach().float()
            )
            self.tied_head = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=False)
            with torch.no_grad():
                self.tied_head.weight.copy_(w)
        else:
            self.tied_head = None

    def reset_state(self) -> None:
        for lyr in self.layers:
            if hasattr(lyr, "reset_state"):
                lyr.reset_state()

    def forward(
        self,
        input_ids: torch.Tensor,
        enc_hidden: torch.Tensor,
        pos_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        anchor_1 = extract_anchor_1(pos_state)
        pos_emb, new_pos_state, _ = self.pos_table.advance(pos_state)
        x = self.embed_tokens(input_ids) + pos_emb.unsqueeze(1)
        for layer, is_bp in zip(self.layers, self._is_bypass):
            if is_bp:
                x = layer(x, anchor_1)
            else:
                x = layer(x, enc_hidden)
        x = self.layer_norm(x)
        logits = self.proj_out(x) if self.proj_out is not None else self.tied_head(x)
        return logits, new_pos_state


def export_whisper_bundle(
    model: nn.Module,
    out_dir: Union[str, Path],
    *,
    activation_dtype: str = "f32",
    max_target_positions: Optional[int] = None,
    max_tokens: Optional[int] = None,
    decoder_backend: str = "cpu",
    name: Optional[str] = None,
    extra_files: Optional[Dict[str, Union[bytes, str]]] = None,
) -> Dict[str, Any]:
    """Export a Whisper encoder-decoder model to a Multi-Function Graph IR v2 bundle."""
    kr = import_kiri_runtime()
    act_dt = normalize_activation_dtype(activation_dtype)
    cpu_model = _prepare_cpu_f32_whisper(model)
    encoder, decoder, _proj_out, cfg = _resolve_whisper_parts(cpu_model)

    n_mels = int(encoder.conv1.in_channels)
    t_enc = int(encoder.embed_positions.weight.shape[0])
    t_mel = t_enc * 2
    d_model = int(encoder.embed_positions.weight.shape[1])
    vocab_size = int(
        getattr(cfg, "vocab_size", None)
        or getattr(decoder.embed_tokens, "num_embeddings", None)
        or decoder.embed_tokens.weight.shape[0]
    )
    eff_max_pos = (
        min(int(max_target_positions), int(decoder.embed_positions.weight.shape[0]))
        if max_target_positions is not None
        else int(decoder.embed_positions.weight.shape[0])
    )
    bos_id = int(getattr(cfg, "decoder_start_token_id", getattr(cfg, "bos_token_id", 50258 % vocab_size)))
    eos_id = int(getattr(cfg, "eos_token_id", 50257 % vocab_size))
    eff_max_tokens = int(max_tokens) if max_tokens is not None else min(128, max(1, eff_max_pos - 4))

    enc_wrap = WhisperEncoderWrapper(cpu_model, n_frames=t_enc).eval()
    dec_wrap = WhisperDecodeStepWrapper(cpu_model, max_target_positions=eff_max_pos).eval()

    functions = {
        "encoder": {
            "model": enc_wrap,
            "example_inputs": torch.randn(1, n_mels, t_mel, dtype=torch.float32),
            "input_names": ["input_features"],
            "output_names": ["enc_hidden"],
            "activation_dtype": act_dt,
            "fold_bn": True,
            "preferred_backend": "webgpu",
        },
        "decode_step": {
            "model": dec_wrap,
            "example_inputs": (
                torch.tensor([[bos_id]], dtype=torch.int64),
                torch.zeros(1, t_enc, d_model, dtype=torch.float32),
                torch.zeros(1, eff_max_pos, dtype=torch.float32),
            ),
            "input_names": ["input_ids", "enc_hidden", "pos_state"],
            "output_names": ["logits", "new_pos_state"],
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": str(decoder_backend),
        },
    }
    pipeline = {
        "type": "autoregressive",
        "step_function": "decode_step",
        "token_input": "input_ids",
        "logits_output": "logits",
        "bos_id": bos_id,
        "eos_id": eos_id,
        "max_tokens": eff_max_tokens,
        "state_pairs": [["pos_state", "new_pos_state"]],
    }
    metadata = {
        "arch": "whisper",
        "n_mels": n_mels,
        "t_mel": t_mel,
        "t_enc": t_enc,
        "d_model": d_model,
        "vocab_size": vocab_size,
        "encoder_layers": len(encoder.layers),
        "decoder_layers": len(decoder.layers),
        "max_target_positions": eff_max_pos,
        "bos_id": bos_id,
        "eos_id": eos_id,
    }
    return kr.export_kiri_bundle(
        functions,
        out_dir,
        name=name or "whisper",
        default_function="encoder",
        pipeline=pipeline,
        metadata=metadata,
        extra_files=extra_files,
    )


@torch.no_grad()
def verify_whisper_bundle(
    model: nn.Module,
    bundle_dir: Union[str, Path],
    *,
    prompt_ids: Optional[Sequence[int]] = None,
    max_new_tokens: int = 8,
    seed: int = 1234,
    atol: float = 1e-3,
    device: str = "auto",
) -> Dict[str, Any]:
    """Verify an exported Whisper v2 bundle against PyTorch via `BundleSession`."""
    kr = import_kiri_runtime()
    cpu_model = _prepare_cpu_f32_whisper(model)
    gen = torch.Generator().manual_seed(int(seed))

    with kr.BundleSession.load(bundle_dir, device=device) as bs:
        meta = bs.metadata
        n_mels = int(meta["n_mels"])
        t_mel = int(meta["t_mel"])
        bos_id = int(meta["bos_id"])
        eos_id = int(meta["eos_id"])
        prompt = [int(t) for t in (prompt_ids if prompt_ids is not None else [bos_id])]

        mel = torch.randn(1, n_mels, t_mel, generator=gen, dtype=torch.float32)

        # PyTorch reference encoder + autoregressive greedy decode (full causal forward)
        enc_wrap_ref = WhisperEncoderWrapper(cpu_model, n_frames=int(meta["t_enc"])).eval()
        ref_enc = enc_wrap_ref(mel)

        dec_wrap_ref = WhisperDecodeStepWrapper(
            cpu_model, max_target_positions=int(meta["max_target_positions"])
        ).eval()
        dec_wrap_ref.reset_state()
        pos_state = torch.zeros(1, int(meta["max_target_positions"]), dtype=torch.float32)
        fed_seq: List[int] = list(prompt)
        last_ref_logits = None
        for tok in prompt:
            last_ref_logits, pos_state = dec_wrap_ref(
                torch.tensor([[tok]], dtype=torch.int64), ref_enc, pos_state
            )
        assert last_ref_logits is not None
        next_tok = int(last_ref_logits[0, -1].argmax().item())
        ref_tokens: List[int] = []
        while len(ref_tokens) < int(max_new_tokens):
            if next_tok == eos_id:
                break
            ref_tokens.append(next_tok)
            if len(ref_tokens) >= int(max_new_tokens):
                break
            fed_seq.append(next_tok)
            last_ref_logits, pos_state = dec_wrap_ref(
                torch.tensor([[next_tok]], dtype=torch.int64), ref_enc, pos_state
            )
            next_tok = int(last_ref_logits[0, -1].argmax().item())

        # Also cross-check against native model(input_features, decoder_input_ids) if callable
        full_seq = torch.tensor([fed_seq], dtype=torch.long)
        model_ref_diff = None
        try:
            native_out = cpu_model(input_features=mel, decoder_input_ids=full_seq)
            native_logits = native_out.logits if hasattr(native_out, "logits") else native_out
            model_ref_diff = float(
                (native_logits[:, -1:, :].float() - last_ref_logits.float()).abs().max().item()
            )
        except Exception:
            model_ref_diff = None

        # BundleSession execution
        enc_res = bs.call("encoder", {"input_features": mel.numpy()})
        got_enc = enc_res["enc_hidden"]
        enc_max_diff = float(np.max(np.abs(got_enc - ref_enc.numpy())))

        ar_res = bs.run_pipeline(
            {"enc_hidden": got_enc, "input_ids": np.array([prompt], dtype=np.int64)},
            max_tokens=int(max_new_tokens),
        )
        got_tokens = list(ar_res["tokens"])
        logits_max_diff = float(np.max(np.abs(ar_res["logits"] - last_ref_logits.numpy())))

        return {
            "enc_max_diff": enc_max_diff,
            "logits_max_diff": logits_max_diff,
            "native_model_logits_diff": model_ref_diff,
            "exact_tokens": bool(got_tokens == ref_tokens),
            "ref_tokens": ref_tokens,
            "got_tokens": got_tokens,
            "within_atol": bool(enc_max_diff < atol and logits_max_diff < atol),
            **bundle_runtime_summary(bs),
        }


__all__ = [
    "WhisperEncoderWrapper",
    "WhisperDecodeStepWrapper",
    "export_whisper_bundle",
    "verify_whisper_bundle",
]
