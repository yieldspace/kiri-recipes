"""Multi-Function Graph IR v2 Exporters for `ChibiASR` and `ChibiTTS`.

  - `export_chibi_asr_bundle`: `encoder` (webgpu) + KV-cached `decode_step` (cpu)
    with `pipeline.type = "autoregressive"`, exporting `kana_tokens` & `text_tokens` in `metadata`.
  - `export_chibi_tts_bundle`: `text_encoder` + `prosody_decoder` + `acoustic_stack`
    (all `preferred_backend="webgpu"`) as a v2 bundle (`pipeline.type = "single"`)
    with full voice/mel/vocoder config in `metadata`.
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
    choose_safe_trace_len,
    extract_anchor_1,
    import_kiri_runtime,
    is_residual_bypass_block,
    is_sub_block_bypass,
    make_sub_block_const,
    normalize_activation_dtype,
)
from kiri_recipes.chibi.asr import ChibiASR, subsampled
from kiri_recipes.chibi.tts import SYMBOLS, ChibiTTS, Stack


def _prepare_cpu_f32(model: nn.Module) -> nn.Module:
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


# ---------------------------------------------------------------------------
# ChibiASR Traceable Wrappers
# ---------------------------------------------------------------------------


class _TraceableChibiASRBlock(nn.Module):
    def __init__(self, block: nn.Module, d: int, heads: int, rope_base: float) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads

        self.ff1_bypass = is_sub_block_bypass(block.ff1)
        self.ff1_const = make_sub_block_const(block.ff1, scale=0.5) if self.ff1_bypass else None
        self.ff1 = None if self.ff1_bypass else block.ff1

        self.attn_bypass = is_sub_block_bypass(block.attn)
        self.attn_const = make_sub_block_const(block.attn) if self.attn_bypass else None
        if not self.attn_bypass:
            self.attn_norm = block.attn.norm
            self.attn_qkv = block.attn.qkv
            self.attn_out = block.attn.out
            self.rope = kr.RoPE(self.dh, base=float(rope_base), interleaved=False)

        self.conv_bypass = is_sub_block_bypass(block.conv)
        self.conv_const = make_sub_block_const(block.conv) if self.conv_bypass else None
        if not self.conv_bypass:
            self.conv_norm = block.conv.norm
            self.conv_up = block.conv.up
            self.conv_dw = block.conv.depthwise
            self.conv_norm2 = block.conv.norm2
            self.conv_down = block.conv.down
            self.conv_kernel = int(block.conv.kernel)
            self.conv_left_pad = (
                ConstTensor(torch.zeros(1, self.d, self.conv_kernel - 1, dtype=torch.float32))
                if self.conv_kernel > 1
                else None
            )

        self.ff2_bypass = is_sub_block_bypass(block.ff2)
        self.ff2_const = make_sub_block_const(block.ff2, scale=0.5) if self.ff2_bypass else None
        self.ff2 = None if self.ff2_bypass else block.ff2

    def forward(self, x: torch.Tensor, anchor_1: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape

        if not self.ff1_bypass and self.ff1 is not None:
            x = x + 0.5 * self.ff1(x)
        elif self.ff1_const is not None:
            x = x + self.ff1_const(anchor_1)

        if not self.attn_bypass:
            qkv = self.attn_qkv(self.attn_norm(x))
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = self.rope(q.reshape(b, t, self.heads, self.dh).transpose(1, 2))
            k = self.rope(k.reshape(b, t, self.heads, self.dh).transpose(1, 2))
            v = v.reshape(b, t, self.heads, self.dh).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.attn_out(a.transpose(1, 2).reshape(b, t, d))
        elif self.attn_const is not None:
            x = x + self.attn_const(anchor_1)

        if not self.conv_bypass:
            y = F.glu(self.conv_up(self.conv_norm(x)), dim=-1)
            y_t = y.transpose(1, 2)
            if self.conv_left_pad is not None:
                y_t = torch.cat([self.conv_left_pad(anchor_1), y_t], dim=2)
            y = self.conv_dw(y_t).transpose(1, 2)
            x = x + self.conv_down(F.silu(self.conv_norm2(y)))
        elif self.conv_const is not None:
            x = x + self.conv_const(anchor_1)

        if not self.ff2_bypass and self.ff2 is not None:
            x = x + 0.5 * self.ff2(x)
        elif self.ff2_const is not None:
            x = x + self.ff2_const(anchor_1)

        return x


class ChibiASREncoderWrapper(nn.Module):
    """Traceable `ChibiASR` encoder outputting `(memory, kana_log_probs, text_log_probs)`."""

    def __init__(self, model: ChibiASR) -> None:
        super().__init__()
        net = model.config.network
        self.conv1 = model.subsample.conv1
        self.conv2 = model.subsample.conv2
        self.sub_out = model.subsample.out
        blocks: List[nn.Module] = []
        for blk in model.blocks:
            if is_residual_bypass_block(blk):
                blocks.append(TraceableResidualBypass(blk))
            else:
                blocks.append(_TraceableChibiASRBlock(blk, net.d, net.heads, net.rope_base))
        self.blocks = nn.ModuleList(blocks)
        self.norm = model.norm
        self.head = model.head
        self.text_head = model.text_head

    def forward(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor_1 = extract_anchor_1(feats)
        x = F.gelu(self.conv2(F.gelu(self.conv1(feats.unsqueeze(1)))))
        b, c, t, f = x.shape
        x = self.sub_out(x.transpose(1, 2).reshape(b, t, c * f))
        for blk in self.blocks:
            x = blk(x, anchor_1)
        memory = self.norm(x)
        kana_lp = F.log_softmax(self.head(memory), dim=-1)
        text_lp = F.log_softmax(self.text_head(memory), dim=-1)
        return memory, kana_lp, text_lp


class _TraceableChibiASRDecoderLayer(nn.Module):
    def __init__(
        self,
        layer: nn.Module,
        layer_idx: int,
        d: int,
        heads: int,
        max_decode_len: int,
    ) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.norm1 = layer.norm1
        self.qkv = layer.qkv
        self.self_out = layer.self_out
        self.self_q_norm = layer.self_q_norm
        self.self_k_norm = layer.self_k_norm
        self.kv_k = kr.KVCacheUpdate(max_len=int(max_decode_len), axis=2, slot=f"chibi_dec.{layer_idx}.k")
        self.kv_v = kr.KVCacheUpdate(max_len=int(max_decode_len), axis=2, slot=f"chibi_dec.{layer_idx}.v")

        self.norm2 = layer.norm2
        self.q = layer.q
        self.kv = layer.kv
        self.cross_out = layer.cross_out
        self.cross_q_norm = layer.cross_q_norm
        self.cross_k_norm = layer.cross_k_norm
        self.ff = layer.ff

    def reset_state(self) -> None:
        self.kv_k.reset_state()
        self.kv_v.reset_state()

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
    ) -> torch.Tensor:
        b = 1
        u = 1
        t_mem = memory.shape[1]

        # 1. QK-norm + step-indexed RoPE + KV-cached causal self-attention
        qkv = self.qkv(self.norm1(y))
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self.self_q_norm(q.reshape(b, u, self.heads, self.dh).transpose(1, 2))
        k = self.self_k_norm(k.reshape(b, u, self.heads, self.dh).transpose(1, 2))
        v = v.reshape(b, u, self.heads, self.dh).transpose(1, 2)

        q1, q2 = torch.chunk(q, 2, dim=-1)
        q_rot = torch.cat([q1 * cos_k - q2 * sin_k, q1 * sin_k + q2 * cos_k], dim=-1)
        k1, k2 = torch.chunk(k, 2, dim=-1)
        k_rot = torch.cat([k1 * cos_k - k2 * sin_k, k1 * sin_k + k2 * cos_k], dim=-1)

        k_all = self.kv_k(k_rot)
        v_all = self.kv_v(v)
        a_self = F.scaled_dot_product_attention(q_rot, k_all, v_all, is_causal=False)
        y = y + self.self_out(a_self.transpose(1, 2).reshape(b, u, self.d))

        # 2. QK-norm cross-attention over encoder memory
        cq = self.cross_q_norm(self.q(self.norm2(y)).reshape(b, u, self.heads, self.dh).transpose(1, 2))
        kv_mem = self.kv(memory)
        ck, cv = torch.chunk(kv_mem, 2, dim=-1)
        ck = self.cross_k_norm(ck.reshape(b, t_mem, self.heads, self.dh).transpose(1, 2))
        cv = cv.reshape(b, t_mem, self.heads, self.dh).transpose(1, 2)
        a_cross = F.scaled_dot_product_attention(cq, ck, cv, is_causal=False)
        y = y + self.cross_out(a_cross.transpose(1, 2).reshape(b, u, self.d))

        return y + self.ff(y)


class ChibiASRDecodeStepWrapper(nn.Module):
    """Traceable single-step KV-cached `ChibiASR` decoder with exact step-indexed RoPE."""

    def __init__(self, model: ChibiASR, *, max_decode_len: int = 128) -> None:
        super().__init__()
        net = model.config.network
        self.d = int(net.d)
        self.heads = int(net.heads)
        self.dh = self.d // self.heads
        self.half = self.dh // 2
        self.max_decode_len = int(max_decode_len)

        freqs = 1.0 / (float(net.rope_base) ** (torch.arange(self.half, dtype=torch.float32) / float(self.half)))
        angles = torch.arange(self.max_decode_len, dtype=torch.float32)[:, None] * freqs[None, :]
        cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1)  # [max_decode_len, dh]
        self.rope_table = OneHotStepTable(cos_sin)

        self.embed = model.decoder.embed
        self.layers = nn.ModuleList(
            [
                _TraceableChibiASRDecoderLayer(layer, idx, self.d, self.heads, self.max_decode_len)
                for idx, layer in enumerate(model.decoder.layers)
            ]
        )
        self.norm = model.decoder.norm

        emb_w = (
            self.embed.dequantize_weight(dtype=torch.float32)
            if hasattr(self.embed, "dequantize_weight")
            else self.embed.weight.detach().float()
        )
        self.tied_head = nn.Linear(int(emb_w.shape[1]), int(emb_w.shape[0]), bias=False)
        with torch.no_grad():
            self.tied_head.weight.copy_(emb_w)

    def reset_state(self) -> None:
        for lyr in self.layers:
            lyr.reset_state()

    def forward(
        self,
        input_ids: torch.Tensor,
        memory: torch.Tensor,
        pos_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cs_row, new_pos_state, _ = self.rope_table.advance(pos_state)  # [1, dh]
        cos_k, sin_k = torch.chunk(cs_row, 2, dim=-1)  # each [1, half]
        cos_k = cos_k.reshape(1, 1, 1, self.half)
        sin_k = sin_k.reshape(1, 1, 1, self.half)

        y = self.embed(input_ids)
        for layer in self.layers:
            y = layer(y, memory, cos_k, sin_k)
        h = self.norm(y)
        logits = self.tied_head(h)
        return logits, new_pos_state


def export_chibi_asr_bundle(
    model: ChibiASR,
    out_dir: Union[str, Path],
    *,
    activation_dtype: str = "f32",
    max_mel_frames: int = 1600,
    max_decode_len: int = 128,
    decoder_backend: str = "cpu",
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Export `ChibiASR` to a Multi-Function Graph IR v2 bundle (`encoder` + `decode_step`)."""
    kr = import_kiri_runtime()
    act_dt = normalize_activation_dtype(activation_dtype)
    cpu_model = _prepare_cpu_f32(model)
    cfg = cpu_model.config
    net = cfg.network
    n_mels = int(cfg.audio.n_mels)

    max_enc_frames = max(1, int(subsampled(torch.tensor([int(max_mel_frames)], dtype=torch.long))[0].item()))
    dh = int(net.d) // int(net.heads)
    safe_enc_t = choose_safe_trace_len(
        11,
        avoid=(int(net.heads), dh, int(net.d), n_mels, int(net.subsample_channels)),
        min_len=5,
        max_len=max_enc_frames,
    )
    # 2x Conv2d(k=3, s=2, p=0): T_enc = ((T_mel - 3)//2 + 1 - 3)//2 + 1 => T_mel = 4*T_enc + 3
    trace_mel = min(int(max_mel_frames), max(15, 4 * safe_enc_t + 3))
    trace_enc = max(1, int(subsampled(torch.tensor([trace_mel], dtype=torch.long))[0].item()))

    enc_wrap = ChibiASREncoderWrapper(cpu_model).eval()
    dec_wrap = ChibiASRDecodeStepWrapper(cpu_model, max_decode_len=int(max_decode_len)).eval()

    functions = {
        "encoder": {
            "model": enc_wrap,
            "example_inputs": torch.randn(1, trace_mel, n_mels, dtype=torch.float32),
            "input_names": ["feats"],
            "output_names": ["memory", "kana_log_probs", "text_log_probs"],
            "dynamic_axes": {"feats": {1: "T_mel"}},
            "max_dims": {"T_mel": int(max_mel_frames)},
            "activation_dtype": act_dt,
            "fold_bn": True,
            "preferred_backend": "webgpu",
        },
        "decode_step": {
            "model": dec_wrap,
            "example_inputs": (
                torch.tensor([[0]], dtype=torch.int64),
                torch.zeros(1, trace_enc, int(net.d), dtype=torch.float32),
                torch.zeros(1, int(max_decode_len), dtype=torch.float32),
            ),
            "input_names": ["input_ids", "memory", "pos_state"],
            "output_names": ["logits", "new_pos_state"],
            "dynamic_axes": {"memory": {1: "T_enc"}},
            "max_dims": {"T_enc": int(max_enc_frames)},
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
        "bos_id": 0,
        "eos_id": 0,
        "max_tokens": int(max_decode_len),
        "state_pairs": [["pos_state", "new_pos_state"]],
    }
    metadata: Dict[str, Any] = {
        "arch": "chibi_asr",
        "config": cfg.to_dict(),
        "kana_tokens": list(cfg.kana_tokens),
        "text_tokens": list(cfg.text_tokens),
        "unknown": str(cfg.unknown),
        "max_mel_frames": int(max_mel_frames),
        "max_enc_frames": int(max_enc_frames),
        "max_decode_len": int(max_decode_len),
    }
    return kr.export_kiri_bundle(
        functions,
        out_dir,
        name=name or "chibi_asr",
        default_function="encoder",
        pipeline=pipeline,
        metadata=metadata,
    )


@torch.no_grad()
def verify_chibi_asr_bundle(
    model: ChibiASR,
    bundle_dir: Union[str, Path],
    *,
    mel_frames: int = 47,
    max_new_tokens: int = 8,
    seed: int = 1234,
    atol: float = 1e-3,
    device: str = "auto",
) -> Dict[str, Any]:
    """Verify exported `ChibiASR` v2 bundle against PyTorch via `BundleSession`."""
    kr = import_kiri_runtime()
    cpu_model = _prepare_cpu_f32(model)
    n_mels = int(cpu_model.config.audio.n_mels)
    gen = torch.Generator().manual_seed(int(seed))

    with kr.BundleSession.load(bundle_dir, device=device) as bs:
        meta = bs.metadata
        t_mel = min(int(mel_frames), int(meta["max_mel_frames"]))
        feats = torch.randn(1, t_mel, n_mels, generator=gen, dtype=torch.float32)
        n_in = torch.tensor([t_mel], dtype=torch.long)

        # PyTorch reference encoder + full autoregressive greedy decode
        ref_mem, ref_n, _ = cpu_model.encode(feats, n_in)
        ref_kana_lp = cpu_model.kana_log_probs(ref_mem)
        ref_text_lp = cpu_model.text_log_probs(ref_mem)

        tokens_pt = torch.tensor([[0]], dtype=torch.long)
        ref_tokens: List[int] = []
        last_ref_logits = None
        for _ in range(int(max_new_tokens)):
            lg = cpu_model.decoder(tokens_pt, ref_mem, ref_n)[:, -1:, :]
            last_ref_logits = lg
            nxt = int(lg[0, 0].argmax().item())
            if nxt == 0:
                break
            ref_tokens.append(nxt)
            tokens_pt = torch.cat([tokens_pt, torch.tensor([[nxt]], dtype=torch.long)], dim=1)

        # BundleSession encoder + autoregressive pipeline
        enc_out = bs.call("encoder", {"feats": feats.numpy()})
        mem_diff = float(np.max(np.abs(enc_out["memory"] - ref_mem.numpy())))
        kana_diff = float(np.max(np.abs(enc_out["kana_log_probs"] - ref_kana_lp.numpy())))
        text_diff = float(np.max(np.abs(enc_out["text_log_probs"] - ref_text_lp.numpy())))

        ar_res = bs.run_pipeline(
            {"memory": enc_out["memory"]},
            max_tokens=int(max_new_tokens),
        )
        got_tokens = list(ar_res["tokens"])
        logits_diff = (
            float(np.max(np.abs(ar_res["logits"] - last_ref_logits.numpy())))
            if last_ref_logits is not None and len(got_tokens) == len(ref_tokens)
            else 0.0
        )
        return {
            "memory_max_diff": mem_diff,
            "kana_lp_max_diff": kana_diff,
            "text_lp_max_diff": text_diff,
            "logits_max_diff": logits_diff,
            "exact_tokens": bool(got_tokens == ref_tokens),
            "ref_tokens": ref_tokens,
            "got_tokens": got_tokens,
            "within_atol": bool(mem_diff < atol and kana_diff < atol and text_diff < atol),
            **bundle_runtime_summary(bs),
        }


# ---------------------------------------------------------------------------
# ChibiTTS Traceable Wrappers
# ---------------------------------------------------------------------------


class _TraceableChibiTTSBlock(nn.Module):
    def __init__(self, block: nn.Module, channels: int, heads: int) -> None:
        super().__init__()
        kr = import_kiri_runtime()
        self.channels = int(channels)
        self.heads = int(heads)
        self.dh = self.channels // self.heads

        self.norm1 = block.norm1
        self.qkv = block.attention.qkv
        self.out = block.attention.out
        # ChibiTTS uses interleaved rotary pairs (0::2, 1::2) with base 10000
        self.rope = kr.RoPE(self.dh, base=10000.0, interleaved=True)

        self.norm2 = block.norm2
        self.depthwise = block.depthwise
        self.expand = block.expand
        self.project = block.project

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(self.norm1(x))
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self.rope(q.reshape(b, t, self.heads, self.dh).transpose(1, 2))
        k = self.rope(k.reshape(b, t, self.heads, self.dh).transpose(1, 2))
        v = v.reshape(b, t, self.heads, self.dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, c))

        y = self.depthwise(self.norm2(x).transpose(1, 2)).transpose(1, 2)
        y = self.project(F.gelu(self.expand(y)))
        return x + y


class _TraceableChibiTTSStack(nn.Module):
    def __init__(self, stack: Stack, channels: int, heads: int) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        self._is_bypass: List[bool] = []
        for blk in stack.blocks:
            if is_residual_bypass_block(blk):
                blocks.append(TraceableResidualBypass(blk))
                self._is_bypass.append(True)
            else:
                blocks.append(_TraceableChibiTTSBlock(blk, channels, heads))
                self._is_bypass.append(False)
        self.blocks = nn.ModuleList(blocks)
        self.norm = stack.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        anchor_1 = extract_anchor_1(x)
        for blk, is_bp in zip(self.blocks, self._is_bypass):
            x = blk(x, anchor_1) if is_bp else blk(x)
        return self.norm(x)


class _TraceableChibiTTSPredictor(nn.Module):
    def __init__(self, pred: nn.Module) -> None:
        super().__init__()
        self.conv1 = pred.conv1
        self.conv2 = pred.conv2
        self.norm1 = pred.norm1
        self.norm2 = pred.norm2
        self.out = pred.out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm1(F.gelu(h))
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm2(F.gelu(h))
        return self.out(h)


class ChibiTTSTextEncoderWrapper(nn.Module):
    """Traceable `ChibiTTS` text encoder + duration predictor.

    Inputs: `(tokens: [1, T_tok] int64, stress: [1, T_tok] int64, voice_id: [1] int64)`
    Outputs: `(hidden: [1, T_tok, C], dur_out: [1, T_tok, 2])`
    """

    def __init__(self, model: ChibiTTS) -> None:
        super().__init__()
        c = model.config
        self.tokens = model.tokens
        self.stress = model.stress
        self.voices = model.voices
        self.encoder = _TraceableChibiTTSStack(model.encoder, c.channels, c.heads)
        self.duration = _TraceableChibiTTSPredictor(model.duration)

    def forward(
        self,
        tokens: torch.Tensor,
        stress: torch.Tensor,
        voice_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens(tokens) + self.stress(stress) + self.voices(voice_id).unsqueeze(1)
        hidden = self.encoder(x)
        dur_out = self.duration(hidden)
        return hidden, dur_out


class ChibiTTSProsodyWrapper(nn.Module):
    """Traceable `ChibiTTS` frame-position/voice conditioning + prosody stack + prosody head."""

    def __init__(self, model: ChibiTTS) -> None:
        super().__init__()
        c = model.config
        self.frame_position = model.frame_position
        self.frame_voices = model.frame_voices
        self.prosody_stack = _TraceableChibiTTSStack(model.prosody_stack, c.channels, c.heads)
        self.prosody_head = model.prosody_head

    def forward(
        self,
        expanded_frames: torch.Tensor,
        frame_pos_feats: torch.Tensor,
        voice_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        frames = (
            expanded_frames
            + self.frame_position(frame_pos_feats)
            + self.frame_voices(voice_id).unsqueeze(1)
        )
        prosody_hidden = self.prosody_stack(frames)
        prosody_pred = self.prosody_head(prosody_hidden)
        return prosody_hidden, prosody_pred


class ChibiTTSAcousticWrapper(nn.Module):
    """Traceable `ChibiTTS` acoustic stack + vocoder harmonic/noise cepstral heads."""

    def __init__(self, model: ChibiTTS) -> None:
        super().__init__()
        c = model.config
        self.prosody_projection = model.prosody_projection
        self.acoustic_stack = _TraceableChibiTTSStack(model.acoustic_stack, c.channels, c.heads)
        self.vocoder_harmonic = model.vocoder.harmonic
        self.vocoder_noise = model.vocoder.noise

    def forward(
        self,
        prosody_hidden: torch.Tensor,
        condition: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        acoustic_hidden = self.acoustic_stack(prosody_hidden + self.prosody_projection(condition))
        harmonic_params = self.vocoder_harmonic(acoustic_hidden)
        noise_params = self.vocoder_noise(acoustic_hidden)
        return acoustic_hidden, harmonic_params, noise_params


def export_chibi_tts_bundle(
    model: ChibiTTS,
    out_dir: Union[str, Path],
    *,
    activation_dtype: str = "f32",
    max_tokens: Optional[int] = None,
    max_frames: Optional[int] = None,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Export `ChibiTTS` neural backbone (`text_encoder` + `prosody_decoder` + `acoustic_stack`) to v2 bundle."""
    kr = import_kiri_runtime()
    act_dt = normalize_activation_dtype(activation_dtype)
    cpu_model = _prepare_cpu_f32(model)
    c = cpu_model.config
    eff_max_tokens = int(max_tokens) if max_tokens is not None else int(c.max_tokens)
    eff_max_frames = int(max_frames) if max_frames is not None else int(c.max_frames)
    dh = int(c.channels) // int(c.heads)

    trace_tok = choose_safe_trace_len(
        11,
        avoid=(int(c.heads), dh, int(c.channels), int(c.predictor_channels), 3),
        min_len=5,
        max_len=eff_max_tokens,
    )
    trace_frm = choose_safe_trace_len(
        17,
        avoid=(int(c.heads), dh, int(c.channels), 3),
        min_len=5,
        max_len=eff_max_frames,
    )

    text_wrap = ChibiTTSTextEncoderWrapper(cpu_model).eval()
    prosody_wrap = ChibiTTSProsodyWrapper(cpu_model).eval()
    acoustic_wrap = ChibiTTSAcousticWrapper(cpu_model).eval()

    functions = {
        "text_encoder": {
            "model": text_wrap,
            "example_inputs": (
                torch.ones(1, trace_tok, dtype=torch.int64),
                torch.zeros(1, trace_tok, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int64),
            ),
            "input_names": ["tokens", "stress", "voice_id"],
            "output_names": ["hidden", "dur_out"],
            "dynamic_axes": {"tokens": {1: "T_tok"}, "stress": {1: "T_tok"}},
            "max_dims": {"T_tok": eff_max_tokens},
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": "webgpu",
        },
        "prosody_decoder": {
            "model": prosody_wrap,
            "example_inputs": (
                torch.randn(1, trace_frm, int(c.channels), dtype=torch.float32),
                torch.randn(1, trace_frm, 3, dtype=torch.float32),
                torch.zeros(1, dtype=torch.int64),
            ),
            "input_names": ["expanded_frames", "frame_pos_feats", "voice_id"],
            "output_names": ["prosody_hidden", "prosody_pred"],
            "dynamic_axes": {
                "expanded_frames": {1: "T_frm"},
                "frame_pos_feats": {1: "T_frm"},
            },
            "max_dims": {"T_frm": eff_max_frames},
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": "webgpu",
        },
        "acoustic_stack": {
            "model": acoustic_wrap,
            "example_inputs": (
                torch.randn(1, trace_frm, int(c.channels), dtype=torch.float32),
                torch.randn(1, trace_frm, 3, dtype=torch.float32),
            ),
            "input_names": ["prosody_hidden", "condition"],
            "output_names": ["acoustic_hidden", "harmonic_params", "noise_params"],
            "dynamic_axes": {
                "prosody_hidden": {1: "T_frm"},
                "condition": {1: "T_frm"},
            },
            "max_dims": {"T_frm": eff_max_frames},
            "activation_dtype": act_dt,
            "fold_bn": False,
            "preferred_backend": "webgpu",
        },
    }
    metadata: Dict[str, Any] = {
        "arch": "chibi_tts",
        "config": c.to_dict(),
        "symbols": list(SYMBOLS),
        "voices": list(c.voices),
        "max_tokens": eff_max_tokens,
        "max_frames": eff_max_frames,
    }
    return kr.export_kiri_bundle(
        functions,
        out_dir,
        name=name or "chibi_tts",
        default_function="text_encoder",
        pipeline={"type": "single", "function": "text_encoder"},
        metadata=metadata,
    )


@torch.no_grad()
def verify_chibi_tts_bundle(
    model: ChibiTTS,
    bundle_dir: Union[str, Path],
    *,
    num_tokens: int = 12,
    seed: int = 1234,
    atol: float = 1e-3,
    device: str = "auto",
) -> Dict[str, Any]:
    """Verify exported `ChibiTTS` v2 bundle against PyTorch via `BundleSession`."""
    kr = import_kiri_runtime()
    cpu_model = _prepare_cpu_f32(model)
    gen = torch.Generator().manual_seed(int(seed))

    toks = torch.randint(1, len(SYMBOLS), (1, int(num_tokens)), generator=gen, dtype=torch.long)
    stress = torch.randint(0, 4, (1, int(num_tokens)), generator=gen, dtype=torch.long)
    voice_id = torch.tensor([0], dtype=torch.long)
    lengths = torch.tensor([int(num_tokens)], dtype=torch.long)

    ref_hidden, mask = cpu_model.encode(toks, stress, lengths, voice_id)
    ref_dur_out = cpu_model.duration(ref_hidden, mask)
    durs = torch.full((1, int(num_tokens)), 2, dtype=torch.long)
    ref_exp, frame_mask, _ = cpu_model.expand(ref_hidden, durs, mask, voice_id)
    ref_pros_h, ref_pros_pred = cpu_model.predict_prosody(ref_exp, frame_mask)
    cond = cpu_model.hard_prosody(ref_pros_pred)
    ref_ac = cpu_model.decode(ref_pros_h, cond, frame_mask)
    ref_harm = cpu_model.vocoder.harmonic(ref_ac)
    ref_noise = cpu_model.vocoder.noise(ref_ac)

    # Recompute exact frame_pos_feats + raw expanded hidden for prosody_decoder parity check
    size = int(durs.sum(1).max().item())
    ends = durs.cumsum(1)
    frame = torch.arange(size)[None].expand(1, size).contiguous()
    index = torch.searchsorted(ends, frame, right=True).clamp(max=durs.shape[1] - 1)
    owned = durs.gather(1, index).clamp_min(1)
    offset = frame - (ends.gather(1, index) - durs.gather(1, index))
    relative = (offset.float() + 0.5) / owned
    pos_feats = torch.stack((relative, 1.0 - relative, torch.log1p(owned.float()) / 4.0), dim=-1)
    raw_exp = ref_hidden.gather(1, index[..., None].expand(-1, -1, ref_hidden.shape[-1]))

    with kr.BundleSession.load(bundle_dir, device=device) as bs:
        te_out = bs.run_pipeline(
            {"tokens": toks.numpy(), "stress": stress.numpy(), "voice_id": voice_id.numpy()}
        )
        pr_out = bs.call(
            "prosody_decoder",
            {
                "expanded_frames": raw_exp.numpy(),
                "frame_pos_feats": pos_feats.numpy(),
                "voice_id": voice_id.numpy(),
            },
        )
        ac_out = bs.call(
            "acoustic_stack",
            {"prosody_hidden": pr_out["prosody_hidden"], "condition": cond.numpy()},
        )

        hidden_diff = float(np.max(np.abs(te_out["hidden"] - ref_hidden.numpy())))
        dur_diff = float(np.max(np.abs(te_out["dur_out"] - ref_dur_out.numpy())))
        pros_diff = float(np.max(np.abs(pr_out["prosody_pred"] - ref_pros_pred.numpy())))
        ac_diff = float(np.max(np.abs(ac_out["acoustic_hidden"] - ref_ac.numpy())))
        harm_diff = float(np.max(np.abs(ac_out["harmonic_params"] - ref_harm.numpy())))
        noise_diff = float(np.max(np.abs(ac_out["noise_params"] - ref_noise.numpy())))

        max_all = max(hidden_diff, dur_diff, pros_diff, ac_diff, harm_diff, noise_diff)
        return {
            "hidden_max_diff": hidden_diff,
            "dur_out_max_diff": dur_diff,
            "prosody_max_diff": pros_diff,
            "acoustic_max_diff": ac_diff,
            "harmonic_max_diff": harm_diff,
            "noise_max_diff": noise_diff,
            "within_atol": bool(max_all < atol),
            **bundle_runtime_summary(bs),
        }


__all__ = [
    "ChibiASREncoderWrapper",
    "ChibiASRDecodeStepWrapper",
    "ChibiTTSTextEncoderWrapper",
    "ChibiTTSProsodyWrapper",
    "ChibiTTSAcousticWrapper",
    "export_chibi_asr_bundle",
    "verify_chibi_asr_bundle",
    "export_chibi_tts_bundle",
    "verify_chibi_tts_bundle",
]
