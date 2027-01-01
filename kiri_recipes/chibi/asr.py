"""Standalone pure-PyTorch adapter for simulacra-inc/chibi-asr (~27.7M params).

Matches official `simulacra-inc/chibi-asr` (Apache-2.0) `config.json` and
`model.safetensors` state dict 1:1 (`strict=True`), with:
  - Exact log-mel `Fbank` front end
  - Conformer encoder (12 blocks, RoPE, causal depthwise Conv1d) + kana/display CTC heads
  - 6-layer U2-style Attention Decoder with QK-norm and tied `decoder.embed`
    (supporting KIRI `QuantizedEmbedding.dequantize_weight()` transparently)
  - Full official `recognize()` / `stream()` / `ctc_greedy()` / `prefix_beam()` / `decoder_beam()`
  - Typed KIRI `CircuitSite` extractor, `ModelProfile` (`"chibi_asr"`), and CER helpers
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.sites import CircuitSite, NeuronSite, SubspaceSite


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FORMAT = 2
MODEL_NAME = "chibi-asr"


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    hop: int = 160
    window: int = 400
    n_mels: int = 80
    f_min: float = 20.0
    f_max: float = 8000.0
    log_floor: float = 1e-6


@dataclass(frozen=True)
class NetworkConfig:
    d: int = 256
    heads: int = 4
    ff: int = 1024
    kernel: int = 15
    subsample_channels: int = 128
    encoder_layers: int = 12
    decoder_layers: int = 6
    rope_base: float = 10000.0
    norm_eps: float = 1e-5


@dataclass(frozen=True)
class StreamConfig:
    chunk: int = 16
    left: int = 4


@dataclass(frozen=True)
class DecodingConfig:
    pad: float = 0.5
    beam: int = 4
    length_ratio: float = 0.4
    min_length: int = 10
    ctc_beam: int = 8
    ctc_top: int = 8
    blank_skip: float = 0.999
    w_ctc: float = 0.7
    b_len: float = -0.5
    unaligned_ctc: float = -1e9


@dataclass(frozen=True)
class ChibiASRConfig:
    format: int
    model: str
    name: str
    version: str
    license: str
    source: dict
    data: list
    audio: AudioConfig
    network: NetworkConfig
    kana_tokens: list
    text_tokens: list
    unknown: str
    stream: StreamConfig
    decoding: DecodingConfig

    @property
    def text_shown(self) -> List[str]:
        return ["", self.unknown] + list(self.text_tokens[2:])

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ChibiASRConfig":
        parts_map = {
            "audio": AudioConfig,
            "network": NetworkConfig,
            "stream": StreamConfig,
            "decoding": DecodingConfig,
        }
        kwargs = dict(d)
        for key, part_cls in parts_map.items():
            kwargs[key] = part_cls(**d[key])
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def make_tiny_chibi_asr_config(
    d: int = 64,
    heads: int = 4,
    ff: int = 128,
    kernel: int = 7,
    subsample_channels: int = 16,
    encoder_layers: int = 2,
    decoder_layers: int = 1,
    n_kana: int = 32,
    n_text: int = 64,
) -> ChibiASRConfig:
    """Create a small synthetic config for unit tests."""
    return ChibiASRConfig(
        format=FORMAT,
        model=MODEL_NAME,
        name="chibi-asr-tiny",
        version="0.0.0",
        license="Apache-2.0",
        source={},
        data=[],
        audio=AudioConfig(),
        network=NetworkConfig(
            d=d,
            heads=heads,
            ff=ff,
            kernel=kernel,
            subsample_channels=subsample_channels,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
        ),
        kana_tokens=["<blank>"] + [f"k{i}" for i in range(n_kana - 1)],
        text_tokens=["<blank>", "<unk>"] + [chr(0x3042 + i) for i in range(n_text - 2)],
        unknown="□",
        stream=StreamConfig(),
        decoding=DecodingConfig(beam=2, ctc_beam=4, ctc_top=4, min_length=4),
    )


# ---------------------------------------------------------------------------
# Audio front end
# ---------------------------------------------------------------------------

def mel_filters(audio: AudioConfig) -> torch.Tensor:
    hz_to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    freqs = np.linspace(0, audio.sample_rate / 2, audio.n_fft // 2 + 1)
    points = mel_to_hz(np.linspace(hz_to_mel(audio.f_min), hz_to_mel(audio.f_max), audio.n_mels + 2))
    fb = np.zeros((audio.n_fft // 2 + 1, audio.n_mels), np.float32)
    for m in range(audio.n_mels):
        lo, mid, hi = points[m : m + 3]
        fb[:, m] = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return torch.from_numpy(fb)


def frames_of(samples: torch.Tensor, audio: AudioConfig) -> torch.Tensor:
    return torch.clamp((samples - audio.window) // audio.hop + 1, min=0)


def log_mel(wav: torch.Tensor, window: torch.Tensor, filters: torch.Tensor, audio: AudioConfig) -> torch.Tensor:
    with torch.autocast(wav.device.type, enabled=False):
        spec = torch.fft.rfft(
            wav.float().unfold(1, audio.window, audio.hop) * window.float(),
            n=audio.n_fft,
        )
        return torch.log((spec.real ** 2 + spec.imag ** 2) @ filters.float() + audio.log_floor)


# ---------------------------------------------------------------------------
# Model architecture (1:1 keys with simulacra-inc/chibi-asr)
# ---------------------------------------------------------------------------

def subsampled(frames: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((frames - 3) // 2 + 1, min=0)
    return torch.clamp((t - 3) // 2 + 1, min=0)


def rope(x: torch.Tensor, base: float) -> torch.Tensor:
    half = x.shape[-1] // 2
    freqs = 1.0 / (base ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    angles = torch.arange(x.shape[2], device=x.device, dtype=torch.float32)[:, None] * freqs
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).type_as(x)


def attention_mask(n: torch.Tensor, t: int, chunk: int = 0, left: int = 0) -> torch.Tensor:
    idx = torch.arange(t, device=n.device)
    valid = idx[None, :] < n[:, None]
    if chunk > 0:
        c = idx // chunk
        allowed = c[None, :] <= c[:, None]
        if left > 0:
            allowed = allowed & (c[None, :] >= c[:, None] - left)
    else:
        allowed = torch.ones(t, t, dtype=torch.bool, device=n.device)
    mask = (allowed[None] & valid[:, None, :]) | torch.eye(t, dtype=torch.bool, device=n.device)[None]
    return mask[:, None]


def valid_frames(n: torch.Tensor, t: int, dtype: torch.dtype) -> torch.Tensor:
    return (torch.arange(t, device=n.device)[None, :] < n[:, None]).unsqueeze(-1).to(dtype)


def _norm_cast(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = getattr(norm, "weight", None)
    if w is not None and x.dtype != w.dtype and w.is_floating_point():
        return norm(x.to(w.dtype))
    return norm(x)


def _linear_cast(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = getattr(mod, "weight", None)
    if isinstance(mod, nn.Linear) and w is not None and x.dtype != w.dtype and w.is_floating_point():
        return mod(x.to(w.dtype))
    return mod(x)


class Fbank(nn.Module):
    def __init__(self, audio: AudioConfig):
        super().__init__()
        self.audio = audio
        self.register_buffer("window", torch.hann_window(audio.window), persistent=False)
        self.register_buffer("filters", mel_filters(audio), persistent=False)
        self.register_buffer("mean", torch.zeros(audio.n_mels))
        self.register_buffer("std", torch.ones(audio.n_mels))

    def raw(self, wav: torch.Tensor) -> torch.Tensor:
        return log_mel(wav, self.window, self.filters, self.audio)

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = (self.raw(wav) - self.mean.float()) / self.std.float()
        return feat, frames_of(lengths, self.audio)


class Subsample(nn.Module):
    def __init__(self, n_mels: int, d: int, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2)
        f = ((n_mels - 3) // 2 + 1 - 3) // 2 + 1
        self.out = nn.Linear(channels * f, d)

    def forward(self, x: torch.Tensor, n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.conv1.weight.is_floating_point() and x.dtype != self.conv1.weight.dtype:
            x = x.to(self.conv1.weight.dtype)
        x = F.gelu(self.conv2(F.gelu(self.conv1(x.unsqueeze(1)))))
        b, c, t, f = x.shape
        y = x.transpose(1, 2).reshape(b, t, c * f)
        return _linear_cast(self.out, y), subsampled(n)


class FeedForward(nn.Module):
    def __init__(self, d: int, ff: int, dropout: float, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, ff)
        self.down = nn.Linear(ff, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _norm_cast(self.norm, x)
        h = _linear_cast(self.up, h)
        h = self.drop(F.silu(h))
        return self.drop(_linear_cast(self.down, h))


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, eps: float, base: float):
        super().__init__()
        self.heads, self.base, self.dropout = heads, base, dropout
        self.norm = nn.LayerNorm(d, eps=eps)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = _norm_cast(self.norm, x)
        qkv = _linear_cast(self.qkv, h)
        q, k, v = qkv.view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rope(q, self.base),
            rope(k, self.base),
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.drop(_linear_cast(self.out, y.transpose(1, 2).reshape(b, t, d)))


class ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, dropout: float, eps: float):
        super().__init__()
        self.kernel = kernel
        self.norm = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, 2 * d)
        self.depthwise = nn.Conv1d(d, d, kernel, groups=d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.down = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        y = F.glu(_linear_cast(self.up, _norm_cast(self.norm, x)), dim=-1) * valid.to(x.dtype)
        y_t = F.pad(y.transpose(1, 2), (self.kernel - 1, 0))
        if self.depthwise.weight.is_floating_point() and y_t.dtype != self.depthwise.weight.dtype:
            y_t = y_t.to(self.depthwise.weight.dtype)
        y = self.depthwise(y_t).transpose(1, 2)
        return self.drop(_linear_cast(self.down, F.silu(_norm_cast(self.norm2, y))))


class Block(nn.Module):
    def __init__(self, net: NetworkConfig, dropout: float):
        super().__init__()
        d, eps = net.d, net.norm_eps
        self.ff1 = FeedForward(d, net.ff, dropout, eps)
        self.attn = Attention(d, net.heads, dropout, eps, net.rope_base)
        self.conv = ConvModule(d, net.kernel, dropout, eps)
        self.ff2 = FeedForward(d, net.ff, dropout, eps)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x).to(x.dtype)
        x = x + self.attn(x, mask).to(x.dtype)
        x = x + self.conv(x, valid).to(x.dtype)
        return x + 0.5 * self.ff2(x).to(x.dtype)


class DecoderLayer(nn.Module):
    def __init__(self, net: NetworkConfig, dropout: float):
        super().__init__()
        d, eps, dh = net.d, net.norm_eps, net.d // net.heads
        self.heads, self.base, self.dropout = net.heads, net.rope_base, dropout
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.qkv = nn.Linear(d, 3 * d)
        self.self_out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.cross_out = nn.Linear(d, d)
        self.ff = FeedForward(d, net.ff, dropout, eps)
        self.drop = nn.Dropout(dropout)
        self.self_q_norm = nn.LayerNorm(dh, eps=eps)
        self.self_k_norm = nn.LayerNorm(dh, eps=eps)
        self.cross_q_norm = nn.LayerNorm(dh, eps=eps)
        self.cross_k_norm = nn.LayerNorm(dh, eps=eps)

    def forward(self, y: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        b, u, d = y.shape
        h, dh = self.heads, d // self.heads
        p = self.dropout if self.training else 0.0
        qkv = _linear_cast(self.qkv, _norm_cast(self.norm1, y))
        q, k, v = qkv.view(b, u, 3, h, dh).permute(2, 0, 3, 1, 4)
        q, k = _norm_cast(self.self_q_norm, q), _norm_cast(self.self_k_norm, k)
        v = v.to(q.dtype)
        a = F.scaled_dot_product_attention(
            rope(q, self.base), rope(k, self.base), v, is_causal=True, dropout_p=p
        )
        y = y + self.drop(_linear_cast(self.self_out, a.transpose(1, 2).reshape(b, u, d))).to(y.dtype)

        q = _linear_cast(self.q, _norm_cast(self.norm2, y)).view(b, u, h, dh).transpose(1, 2)
        kv = _linear_cast(self.kv, memory)
        k, v = kv.view(b, memory.shape[1], 2, h, dh).permute(2, 0, 3, 1, 4)
        q, k = _norm_cast(self.cross_q_norm, q), _norm_cast(self.cross_k_norm, k)
        v = v.to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=memory_mask, dropout_p=p)
        y = y + self.drop(_linear_cast(self.cross_out, a.transpose(1, 2).reshape(b, u, d))).to(y.dtype)
        return y + self.ff(y).to(y.dtype)


class Decoder(nn.Module):
    def __init__(self, n_text: int, net: NetworkConfig, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(n_text, net.d)
        nn.init.normal_(self.embed.weight, std=net.d ** -0.5)
        self.layers = nn.ModuleList(DecoderLayer(net, dropout) for _ in range(net.decoder_layers))
        self.norm = nn.LayerNorm(net.d, eps=net.norm_eps)
        self.drop = nn.Dropout(dropout)

    def _tied_logits(self, h: torch.Tensor) -> torch.Tensor:
        if hasattr(self.embed, "dequantize_weight"):
            emb_w = self.embed.dequantize_weight(dtype=h.dtype)
        else:
            emb_w = self.embed.weight.to(dtype=h.dtype)
        return h @ emb_w.t()

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        memory_mask = (
            torch.arange(memory.shape[1], device=memory.device)[None, :] < n[:, None]
        )[:, None, None, :]
        y = self.drop(self.embed(tokens))
        if y.dtype != memory.dtype and memory.is_floating_point():
            memory = memory.to(y.dtype)
        for layer in self.layers:
            y = layer(y, memory, memory_mask)
        h = _norm_cast(self.norm, y)
        return self._tied_logits(h)


class ChibiASR(nn.Module):
    def __init__(self, config: ChibiASRConfig, dropout: float = 0.0):
        super().__init__()
        self.config = config
        net = config.network
        self.fbank = Fbank(config.audio)
        self.subsample = Subsample(config.audio.n_mels, net.d, net.subsample_channels)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(net, dropout) for _ in range(net.encoder_layers))
        self.norm = nn.LayerNorm(net.d, eps=net.norm_eps)
        self.head = nn.Linear(net.d, len(config.kana_tokens))
        self.text_head = nn.Linear(net.d, len(config.text_tokens))
        self.decoder = Decoder(len(config.text_tokens), net, dropout)

    def encode(
        self,
        feats: torch.Tensor,
        n: torch.Tensor,
        chunk: int = 0,
        left: int = 0,
        inter: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x, n = self.subsample(feats, n)
        x = self.drop(x)
        mask = attention_mask(n, x.shape[1], chunk, left)
        valid = valid_frames(n, x.shape[1], x.dtype)
        middle = None
        for k, block in enumerate(self.blocks, 1):
            x = block(x, mask, valid)
            if k == inter:
                middle = _norm_cast(self.norm, x)
        return _norm_cast(self.norm, x), n, middle

    def kana_log_probs(self, x: torch.Tensor) -> torch.Tensor:
        return _linear_cast(self.head, x).float().log_softmax(-1)

    def text_log_probs(self, x: torch.Tensor) -> torch.Tensor:
        return _linear_cast(self.text_head, x).float().log_softmax(-1)


# ---------------------------------------------------------------------------
# Loading & FP16 residual casting
# ---------------------------------------------------------------------------

def _resolve_repo_files(repo_or_dir: str | Path, filenames: Sequence[str]) -> Dict[str, Path]:
    p = Path(repo_or_dir)
    if p.is_dir():
        return {f: p / f for f in filenames}
    from huggingface_hub import hf_hub_download

    return {f: Path(hf_hub_download(str(repo_or_dir), f)) for f in filenames}


def load_chibi_asr(
    repo_or_dir: str | Path = "simulacra-inc/chibi-asr",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ChibiASR:
    """Load `simulacra-inc/chibi-asr` with exact `strict=True` state dict match."""
    from safetensors.torch import load_file

    files = _resolve_repo_files(repo_or_dir, ("config.json", "model.safetensors"))
    cfg = ChibiASRConfig.from_dict(json.loads(files["config.json"].read_text(encoding="utf-8")))
    state = load_file(str(files["model.safetensors"]))
    model = ChibiASR(cfg)
    model.load_state_dict(state, strict=True)
    model = model.to(device=device, dtype=dtype).eval()
    # Keep Fbank normalization buffers in float32 for numerical accuracy.
    model.fbank.float()
    return model


def cast_unquantized_params_fp16(model: nn.Module) -> nn.Module:
    """Cast remaining FP32 floating-point parameters to FP16 without touching quantized buffers."""
    for mod_name, mod in model.named_modules():
        if mod_name == "fbank" or mod_name.startswith("fbank."):
            continue
        for pname, p in list(mod.named_parameters(recurse=False)):
            if p is not None and p.is_floating_point() and p.dtype == torch.float32:
                p.data = p.data.to(torch.float16)
    return model


# ---------------------------------------------------------------------------
# Decoding & Inference (matching simulacra-inc/chibi-asr infer.py)
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    tokens: List[int]
    text: str
    decoder: float
    ctc: float
    sources: str


@dataclass
class Result:
    kana: str
    ctc: str
    beams: List[Tuple[str, float]]
    prefix: List[Tuple[Tuple[int, ...], float]]
    candidates: List[Candidate]
    text: str
    frames: int


@dataclass
class Streamed:
    kana: str
    ctc: str
    frames: int


def ctc_greedy(log_probs: torch.Tensor) -> List[int]:
    best = log_probs.argmax(-1).tolist()
    return [c for i, c in enumerate(best) if c != 0 and (i == 0 or c != best[i - 1])]


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def prefix_beam(log_probs: np.ndarray, beam: int, top: int, blank_skip: float) -> List[Tuple[Tuple[int, ...], float]]:
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}
    skip = math.log(blank_skip)
    for t in range(log_probs.shape[0]):
        row = log_probs[t]
        if row[0] > skip:
            beams = {p: (_logaddexp(pb, pnb) + float(row[0]), -math.inf) for p, (pb, pnb) in beams.items()}
            continue
        k = min(top, len(row) - 1)
        cand = set(np.argpartition(-row, k)[:k].tolist()) | {0}
        nxt: Dict[Tuple[int, ...], Tuple[float, float]] = {}
        for prefix, (pb, pnb) in beams.items():
            total = _logaddexp(pb, pnb)
            for c in cand:
                c = int(c)
                p = float(row[c])
                if c == 0:
                    b0, n0 = nxt.get(prefix, (-math.inf, -math.inf))
                    nxt[prefix] = (_logaddexp(b0, total + p), n0)
                    continue
                ext = prefix + (c,)
                b0, n0 = nxt.get(ext, (-math.inf, -math.inf))
                if prefix and prefix[-1] == c:
                    nxt[ext] = (b0, _logaddexp(n0, pb + p))
                    b1, n1 = nxt.get(prefix, (-math.inf, -math.inf))
                    nxt[prefix] = (b1, _logaddexp(n1, pnb + p))
                else:
                    nxt[ext] = (b0, _logaddexp(n0, total + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: -_logaddexp(*kv[1]))[:beam])
    return sorted(((p, _logaddexp(*s)) for p, s in beams.items()), key=lambda x: -x[1])


@torch.no_grad()
def decoder_beam(model: ChibiASR, x: torch.Tensor, n: torch.Tensor, decoding: DecodingConfig) -> List[Tuple[List[int], float]]:
    beam = decoding.beam
    limit = int((n.float() * decoding.length_ratio).long().clamp(min=decoding.min_length)[0])
    xk, nk = x.repeat_interleave(beam, 0), n.repeat_interleave(beam)
    tokens = torch.zeros(beam, 1, dtype=torch.long, device=x.device)
    scores = torch.full((beam,), -math.inf, device=x.device)
    scores[0] = 0.0
    finished: List[Tuple[List[int], float]] = []
    for step in range(limit):
        lp = F.log_softmax(model.decoder(tokens, xk, nk)[:, -1].float(), -1)
        v = lp.shape[1]
        top, idx = (scores[:, None] + lp).view(1, beam * v).topk(2 * beam, -1)
        rows = tokens.new_zeros(beam, tokens.shape[1] + 1)
        new_scores = torch.full((beam,), -math.inf, device=x.device)
        k = 0
        for sc, j in zip(top[0].tolist(), idx[0].tolist()):
            if sc == -math.inf:
                break
            src, tok = divmod(j, v)
            prev = tokens[src, 1:].tolist()
            if tok == 0 or step + 1 >= limit:
                finished.append((prev if tok == 0 else prev + [tok], sc))
                continue
            if k < beam:
                rows[k, :-1] = tokens[src]
                rows[k, -1] = tok
                new_scores[k] = sc
                k += 1
        best_done = max((s / (len(q) + 1) for q, s in finished), default=-math.inf)
        if k == 0 or (len(finished) >= beam and new_scores[0].item() / (step + 2) < best_done):
            break
        tokens, scores = rows, new_scores
    return sorted(finished, key=lambda t: -t[1] / (len(t[0]) + 1))[:beam]


@torch.no_grad()
def decoder_scores(model: ChibiASR, x: torch.Tensor, n: torch.Tensor, candidates: Sequence[Sequence[int]]) -> List[float]:
    k = len(candidates)
    u = max(len(c) for c in candidates) + 1
    inp = torch.zeros(k, u, dtype=torch.long, device=x.device)
    tgt = torch.full((k, u), -100, dtype=torch.long, device=x.device)
    for i, c in enumerate(candidates):
        if c:
            inp[i, 1 : len(c) + 1] = torch.tensor(c, device=x.device)
            tgt[i, : len(c)] = torch.tensor(c, device=x.device)
        tgt[i, len(c)] = 0
    lp = F.log_softmax(model.decoder(inp, x.expand(k, -1, -1), n.expand(k)).float(), -1)
    picked = lp.gather(-1, tgt.clamp(min=0)[..., None])[..., 0] * (tgt >= 0)
    return picked.sum(1).tolist()


def ctc_scores(log_probs: torch.Tensor, candidates: Sequence[Sequence[int]], unaligned: float) -> List[float]:
    t, k = log_probs.shape[0], len(candidates)
    flat = [c for q in candidates for c in q] or [0]
    target = torch.tensor(flat, dtype=torch.long)
    out = (
        -F.ctc_loss(
            log_probs[:, None].expand(t, k, -1),
            target,
            torch.full((k,), t, dtype=torch.long),
            torch.tensor([len(q) for q in candidates], dtype=torch.long),
            reduction="none",
        )
    ).tolist()
    return [c if math.isfinite(c) else unaligned for c in out]


@torch.no_grad()
def recognize(
    model: ChibiASR,
    samples: np.ndarray | torch.Tensor,
    device: Optional[str | torch.device] = None,
    use_rescoring: bool = True,
) -> Result:
    """Transcribe a single 16 kHz mono waveform in [-1, 1] using official decoding."""
    cfg = model.config
    if device is None:
        device = next(model.parameters()).device
    dev = torch.device(device)
    if isinstance(samples, torch.Tensor):
        wav_np = samples.detach().float().cpu().numpy()
    else:
        wav_np = np.asarray(samples, dtype=np.float32)

    silence = np.zeros(round(cfg.decoding.pad * cfg.audio.sample_rate), np.float32)
    padded = np.concatenate([silence, wav_np, silence])
    mel_frames = (len(padded) - cfg.audio.window) // cfg.audio.hop + 1
    enc_frames = int(subsampled(torch.tensor(max(mel_frames, 0))))
    if enc_frames == 0:
        return Result("", "", [], [], [], "", 0)

    wav = torch.as_tensor(padded, dtype=torch.float32, device=dev)[None]
    feats, n = model.fbank(wav, torch.tensor([wav.shape[1]], device=dev))
    x, n_enc, _ = model.encode(feats, n)
    x0 = x[0]
    kana_shown = list(cfg.kana_tokens)
    text_shown = cfg.text_shown
    kana = "".join(kana_shown[c] for c in ctc_greedy(model.kana_log_probs(x0[None])[0]))
    text_lp = model.text_log_probs(x0[None])[0]
    ctc_ids = ctc_greedy(text_lp)
    ctc_str = "".join(text_shown[c] for c in ctc_ids)

    if not use_rescoring:
        return Result(kana=kana, ctc=ctc_str, beams=[], prefix=[], candidates=[], text=ctc_str, frames=int(x0.shape[0]))

    beams = decoder_beam(model, x0[None], torch.tensor([x0.shape[0]], device=dev), cfg.decoding)
    d = cfg.decoding
    prefix = prefix_beam(text_lp.cpu().numpy(), d.ctc_beam, d.ctc_top, d.blank_skip)
    listed: List[Tuple[List[int], str]] = [(q, f"attb{j}") for j, (q, _) in enumerate(beams)] + [(ctc_ids, "ctc")]
    listed += [(list(p), f"ctcb{j}") for j, (p, _) in enumerate(prefix)]
    seqs: List[List[int]] = []
    sources: List[str] = []
    for q, src in listed:
        if q in seqs:
            sources[seqs.index(q)] += "+" + src
        else:
            seqs.append(q)
            sources.append(src)
    dec_sc = decoder_scores(model, x0[None], torch.tensor([x0.shape[0]], device=dev), seqs)
    ctc_sc = ctc_scores(text_lp.cpu(), seqs, d.unaligned_ctc)
    cands = [Candidate(q, "".join(text_shown[c] for c in q), ds, cs, s) for q, ds, cs, s in zip(seqs, dec_sc, ctc_sc, sources)]
    best = max(range(len(cands)), key=lambda j: cands[j].decoder + d.w_ctc * cands[j].ctc + d.b_len * len(cands[j].tokens))
    return Result(
        kana=kana,
        ctc=ctc_str,
        beams=[("".join(text_shown[c] for c in q), s) for q, s in beams],
        prefix=prefix,
        candidates=cands,
        text=cands[best].text,
        frames=int(x0.shape[0]),
    )


def text_to_ids(text: str, config: ChibiASRConfig) -> List[int]:
    """Encode display text into token IDs (matching `config.text_tokens`)."""
    t2i = {tok: i for i, tok in enumerate(config.text_tokens)}
    unk_id = t2i.get("<unk>", 1)
    s = display_target(text)
    return [t2i.get(ch, unk_id) for ch in s]


# ---------------------------------------------------------------------------
# Text normalization & CER (matching simulacra-inc/chibi-asr text.py / evaluate.py)
# ---------------------------------------------------------------------------

_PUNCT = "、。？！"
_OPEN_CLOSE_DROP = re.compile(r"[（(][^（）()]*[）)]")
_BRACKETS = set("［］[]「」『』〈〉《》【】〔〕｛｝{}＜＞<>“”\"‘’'")
_PUNCT_MAP = {",": "、", "、": "、", "，": "、", ".": "。", "。": "。", "．": "。", "?": "？", "？": "？", "!": "！", "！": "！"}
_DIGITS = "〇一二三四五六七八九"


def display_target(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _OPEN_CLOSE_DROP.sub("", text)
    out: List[str] = []
    for i, c in enumerate(text):
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if c in ",." and prev.isdigit() and nxt.isdigit():
            if c == ".":
                out.append(".")
            continue
        if c in _PUNCT_MAP:
            p = _PUNCT_MAP[c]
            if out and out[-1] in _PUNCT:
                if p in "。？！" or out[-1] == "、":
                    out[-1] = p
                continue
            if out:
                out.append(p)
            continue
        if c == "%":
            out.append("%")
            continue
        if c.isspace():
            if out and out[-1].isascii() and out[-1].isalpha() and nxt.isascii() and nxt.isalpha():
                out.append(" ")
            continue
        if c in _BRACKETS or unicodedata.category(c)[0] not in "LN":
            continue
        out.append(c)
    return "".join(out).strip()


def _small_num(n: int) -> str:
    s = ""
    for unit, value in (("千", 1000), ("百", 100), ("十", 10)):
        d, n = divmod(n, value)
        if d:
            s += ("" if d == 1 else _DIGITS[d]) + unit
    return s + (_DIGITS[n] if n else "")


def kanji_number(digits: str) -> str:
    whole, _, frac = digits.partition(".")
    n = int(whole) if whole else 0
    if n == 0:
        s = "零"
    else:
        s, groups = "", []
        while n:
            n, g = divmod(n, 10000)
            groups.append(g)
        for g, unit in reversed(list(zip(groups, ["", "万", "億", "兆", "京", "垓"]))):
            if g:
                s += _small_num(g) + unit
    if frac:
        s += "点" + "".join(_DIGITS[int(d)] for d in frac)
    return s


def eval_form(text: str) -> str:
    text = display_target(text).lower().replace("%", "パーセント")
    text = re.sub(r"\d+(?:\.\d+)?", lambda m: kanji_number(m.group()), text)
    return "".join(c for c in text if unicodedata.category(c)[0] in "LN")


def kana_only(s: str) -> str:
    return s.replace("_", "").replace("？", "")


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def compute_cer(preds: Sequence[str], refs: Sequence[str], normalize_display: bool = True) -> float:
    """Micro-averaged Character Error Rate matching official chibi-asr evaluation."""
    pairs = [
        (eval_form(p), eval_form(r)) if normalize_display else (kana_only(p), kana_only(r))
        for p, r in zip(preds, refs)
    ]
    denom = max(1, sum(len(r) for _, r in pairs))
    return float(sum(edit_distance(h, r) for h, r in pairs) / denom)


# ---------------------------------------------------------------------------
# KIRI site extraction & ModelProfile
# ---------------------------------------------------------------------------

CHIBI_ASR_AUX_MODULES: Tuple[str, ...] = (
    "subsample.out",
    "text_head",
    "decoder.embed",
)


def extract_chibi_asr_sites(
    model: ChibiASR,
    include_subspaces: bool = True,
    min_neuron_ratio: float = 0.10,
    min_subspace_ratio: float = 0.25,
) -> List[CircuitSite]:
    """Extract ordered typed `CircuitSite`s from `ChibiASR`."""
    sites: List[CircuitSite] = []
    stage = 0
    for i, blk in enumerate(model.blocks):
        sites.append(
            NeuronSite(
                name=f"blocks.{i}.ff1",
                stage=stage,
                group="enc_ffn",
                min_keep_ratio=min_neuron_ratio,
                up_module=blk.ff1.up,
                down_module=blk.ff1.down,
                up_path=f"blocks.{i}.ff1.up",
                down_path=f"blocks.{i}.ff1.down",
                output_scale=0.5,
                metadata={"activation": "silu"},
            )
        )
        if include_subspaces:
            for attr in ("qkv", "out"):
                sites.append(
                    SubspaceSite(
                        name=f"blocks.{i}.attn.{attr}",
                        stage=stage,
                        group="enc_attn",
                        min_keep_ratio=min_subspace_ratio,
                        module=getattr(blk.attn, attr),
                        path=f"blocks.{i}.attn.{attr}",
                    )
                )
            for attr in ("up", "down"):
                sites.append(
                    SubspaceSite(
                        name=f"blocks.{i}.conv.{attr}",
                        stage=stage,
                        group="enc_conv",
                        min_keep_ratio=min_subspace_ratio,
                        module=getattr(blk.conv, attr),
                        path=f"blocks.{i}.conv.{attr}",
                    )
                )
        sites.append(
            NeuronSite(
                name=f"blocks.{i}.ff2",
                stage=stage,
                group="enc_ffn_macaron",
                min_keep_ratio=min_neuron_ratio,
                up_module=blk.ff2.up,
                down_module=blk.ff2.down,
                up_path=f"blocks.{i}.ff2.up",
                down_path=f"blocks.{i}.ff2.down",
                output_scale=0.5,
                metadata={"activation": "silu"},
            )
        )
        stage += 1

    for i, layer in enumerate(model.decoder.layers):
        if include_subspaces:
            for attr in ("qkv", "self_out", "q", "kv", "cross_out"):
                sites.append(
                    SubspaceSite(
                        name=f"decoder.layers.{i}.{attr}",
                        stage=stage,
                        group="dec_attn",
                        min_keep_ratio=min_subspace_ratio,
                        module=getattr(layer, attr),
                        path=f"decoder.layers.{i}.{attr}",
                    )
                )
        sites.append(
            NeuronSite(
                name=f"decoder.layers.{i}.ff",
                stage=stage,
                group="dec_ffn",
                min_keep_ratio=min_neuron_ratio,
                up_module=layer.ff.up,
                down_module=layer.ff.down,
                up_path=f"decoder.layers.{i}.ff.up",
                down_path=f"decoder.layers.{i}.ff.down",
                output_scale=1.0,
                metadata={"activation": "silu"},
            )
        )
        stage += 1
    return sites


CHIBI_ASR_DEFAULT_GROUP_WEIGHTS: Dict[str, float] = {
    "enc_ffn": 1.0,
    "enc_ffn_macaron": 1.0,
    "enc_attn": 1.5,
    "enc_conv": 1.5,
    "dec_attn": 4.0,
    "dec_ffn": 4.0,
}


def make_chibi_asr_profile(
    model: ChibiASR,
    *,
    include_subspaces: bool = True,
    min_neuron_ratio: float = 0.10,
    min_subspace_ratio: float = 0.25,
    run_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
    task_loss_fn: Optional[Callable[..., torch.Tensor]] = None,
) -> Any:
    """Deprecated legacy helper (use `kiri.optimizer.compile_torch_model` / `kiri-opt`)."""

    def _discover(m: nn.Module, _sample_batches: Sequence[Any]) -> Tuple[List[CircuitSite], List[Any]]:
        return (
            extract_chibi_asr_sites(
                m,  # type: ignore[arg-type]
                include_subspaces=include_subspaces,
                min_neuron_ratio=min_neuron_ratio,
                min_subspace_ratio=min_subspace_ratio,
            ),
            [],
        )

    def _model_device(m: nn.Module) -> torch.device:
        for t in m.parameters():
            return t.device
        for t in m.buffers():
            return t.device
        return torch.device("cpu")

    def _default_run(m: nn.Module, batch: Any) -> Any:
        dev = _model_device(m)
        wav = batch["wav"].to(dev)
        lengths = batch["lengths"].to(dev)
        feats, n = m.fbank(wav, lengths)
        enc_out, n_enc, _ = m.encode(feats, n)
        kana_lp = m.kana_log_probs(enc_out)
        text_lp = m.text_log_probs(enc_out)
        dec_logits = None
        if "dec_tokens" in batch and batch["dec_tokens"] is not None:
            dec_logits = m.decoder(batch["dec_tokens"].to(dev), enc_out, n_enc)
        return {
            "enc_out": enc_out,
            "n_enc": n_enc,
            "kana_lp": kana_lp,
            "text_lp": text_lp,
            "dec_logits": dec_logits,
        }

    def _default_loss(m: nn.Module, batch: Any, out: Any) -> torch.Tensor:
        dev = out["enc_out"].device
        loss = torch.zeros((), device=dev, dtype=torch.float32)
        if "ref_kana_lp" in batch:
            ref_k = batch["ref_kana_lp"].to(dev)
            p_k = out["kana_lp"].float()
            loss = loss + F.kl_div(p_k, ref_k.exp(), reduction="batchmean")
        if "ref_text_lp" in batch:
            ref_t = batch["ref_text_lp"].to(dev)
            p_t = out["text_lp"].float()
            loss = loss + F.kl_div(p_t, ref_t.exp(), reduction="batchmean")
        if out["dec_logits"] is not None and "ref_dec_logits" in batch:
            log_p = F.log_softmax(out["dec_logits"].float(), dim=-1)
            ref_p = F.softmax(batch["ref_dec_logits"].to(dev).float(), dim=-1)
            loss = loss + 2.0 * F.kl_div(log_p, ref_p, reduction="batchmean")
        if loss.item() == 0.0 and not loss.requires_grad:
            loss = out["enc_out"].float().pow(2).mean()
        return loss

    def _batch_utts(batch: Any) -> int:
        if isinstance(batch, dict) and "wav" in batch:
            return int(batch["wav"].shape[0])
        return 1

    return None
