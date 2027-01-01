"""Standalone pure-PyTorch adapter for simulacra-inc/chibi-asr-v2 (~25.0M params).

Matches official `simulacra-inc/chibi-asr-v2` (Apache-2.0) `config.json` and
`model.safetensors` state dict 1:1 (`strict=True`), with:
  - Exact log-mel `Frontend` front end (16 kHz, 80-mel, 100 Hz)
  - Conv2d + ConvNeXt subsampling `Embed` (100 Hz -> 50 Hz)
  - 6-stack streaming & full-context `Zipformer` encoder (12 layers total, 50 Hz -> 25 Hz)
  - Stateless conv `Predictor` (context=2) + `Joiner` (Transducer / RNN-T)
  - Official `Greedy` / `Beam` search, `Dictionary` hotword biasing, `without_fillers`,
    whole-utterance `recognize()` and 320 ms chunked `stream()`
  - Transparent support for KIRI quantized/compressed layers (`SeedVQLinear`,
    `QuantizedLinear`, `LRQLinear`, `QuantizedEmbedding`, `AffineBypassFFN`,
    `SubBlockBypass`, `ResidualBypassBlock`, FP16 weights)
  - Typed KIRI `CircuitSite` extractor (`extract_chibi_asr_v2_sites`)
"""

from __future__ import annotations

from collections import deque
import dataclasses
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.sites import CircuitSite, NeuronSite, SubspaceSite
from kiri_recipes.chibi.asr import compute_cer, edit_distance, eval_form


# ---------------------------------------------------------------------------
# Configuration (matches simulacra-inc/chibi-asr-v2 config.json 1:1)
# ---------------------------------------------------------------------------

FORMAT = 1
MODEL_NAME = "chibi-asr-v2"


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
class SwooshConfig:
    """log(1 + exp(x - shift)) - slope * x - offset"""

    shift: float = 4.0
    slope: float = 0.08
    offset: float = 0.035


@dataclass(frozen=True)
class StackConfig:
    dim: int = 192
    downsample: int = 1
    layers: int = 2
    heads: int = 4
    feedforward: List[int] = dataclasses.field(default_factory=lambda: [384, 512, 640])
    nonlin_attention: int = 144
    kernel: int = 31


@dataclass(frozen=True)
class NetworkConfig:
    embed_channels: List[int]
    convnext_hidden: int
    convnext_kernel: int
    stacks: List[StackConfig]
    query_head_dim: int
    value_head_dim: int
    pos_head_dim: int
    pos_dim: int
    output_downsample: int
    predictor_dim: int
    predictor_context: int
    predictor_group: int
    joiner_dim: int
    swoosh_l: SwooshConfig
    swoosh_r: SwooshConfig


@dataclass(frozen=True)
class StreamConfig:
    chunk: int = 16
    left: int = 128


@dataclass(frozen=True)
class PenaltyConfig:
    stream: float = 0.75
    full: float = 0.0


@dataclass(frozen=True)
class SearchConfig:
    beam: int = 8
    blank_penalty: PenaltyConfig = dataclasses.field(default_factory=PenaltyConfig)
    word_score: Optional[float] = 1.5


@dataclass(frozen=True)
class DecodingConfig:
    tail: int = 43
    padding: int = 8
    beam: int = 8
    searches: List[SearchConfig] = dataclasses.field(default_factory=list)
    write_fillers: bool = True


@dataclass(frozen=True)
class ChibiASRv2Config:
    format: int
    model: str
    name: str
    version: str
    license: str
    source: dict
    data: list
    audio: AudioConfig
    network: NetworkConfig
    stream: StreamConfig
    decoding: DecodingConfig
    fillers: List[str]
    filler_before: str
    tokens: List[str]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ChibiASRv2Config":
        audio = AudioConfig(**d["audio"])
        nd = dict(d["network"])
        nd["stacks"] = [StackConfig(**s) for s in nd["stacks"]]
        nd["swoosh_l"] = SwooshConfig(**nd["swoosh_l"])
        nd["swoosh_r"] = SwooshConfig(**nd["swoosh_r"])
        network = NetworkConfig(**nd)
        stream = StreamConfig(**d["stream"])
        dd = dict(d["decoding"])
        dd["searches"] = [
            SearchConfig(
                beam=int(s["beam"]),
                blank_penalty=PenaltyConfig(**s["blank_penalty"]),
                word_score=s.get("word_score"),
            )
            for s in dd["searches"]
        ]
        decoding = DecodingConfig(**dd)
        return cls(
            format=int(d["format"]),
            model=str(d["model"]),
            name=str(d["name"]),
            version=str(d["version"]),
            license=str(d["license"]),
            source=dict(d.get("source") or {}),
            data=list(d.get("data") or []),
            audio=audio,
            network=network,
            stream=stream,
            decoding=decoding,
            fillers=list(d.get("fillers") or []),
            filler_before=str(d.get("filler_before") or ""),
            tokens=list(d["tokens"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def make_tiny_chibi_asr_v2_config(
    vocab_size: int = 64,
    dim0: int = 32,
    dim1: int = 32,
    heads: int = 2,
    kernel: int = 7,
) -> ChibiASRv2Config:
    """Create a tiny synthetic config for fast unit and export tests."""
    stacks = [
        StackConfig(
            dim=dim0,
            downsample=1,
            layers=1,
            heads=heads,
            feedforward=[dim0 * 2, dim0 * 2, dim0 * 2],
            nonlin_attention=dim0,
            kernel=kernel,
        ),
        StackConfig(
            dim=dim1,
            downsample=2,
            layers=1,
            heads=heads,
            feedforward=[dim1 * 2, dim1 * 2, dim1 * 2],
            nonlin_attention=dim1,
            kernel=kernel,
        ),
    ]
    net = NetworkConfig(
        embed_channels=[4, 8, 16],
        convnext_hidden=32,
        convnext_kernel=5,
        stacks=stacks,
        query_head_dim=8,
        value_head_dim=8,
        pos_head_dim=4,
        pos_dim=16,
        output_downsample=2,
        predictor_dim=32,
        predictor_context=2,
        predictor_group=4,
        joiner_dim=32,
        swoosh_l=SwooshConfig(shift=4.0, slope=0.08, offset=0.035),
        swoosh_r=SwooshConfig(shift=1.0, slope=0.08, offset=0.313261687),
    )
    fillers = ["えー、"]
    tokens = ["<blank>", "<unk>"] + [chr(0x3042 + i) for i in range(max(1, vocab_size - 3))] + fillers
    return ChibiASRv2Config(
        format=FORMAT,
        model=MODEL_NAME,
        name="chibi-asr-v2-tiny",
        version="0.1.0",
        license="Apache-2.0",
        source={},
        data=[],
        audio=AudioConfig(),
        network=net,
        stream=StreamConfig(chunk=8, left=16),
        decoding=DecodingConfig(
            tail=12,
            padding=8,
            beam=4,
            searches=[
                SearchConfig(beam=1, blank_penalty=PenaltyConfig(stream=2.0, full=0.5), word_score=None),
                SearchConfig(beam=4, blank_penalty=PenaltyConfig(stream=1.5, full=0.25), word_score=1.0),
            ],
            write_fillers=True,
        ),
        fillers=fillers,
        filler_before="、。？！",
        tokens=tokens,
    )


# ---------------------------------------------------------------------------
# Dtype / Device helpers (KIRI quantized-module safe)
# ---------------------------------------------------------------------------


def _module_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


def _linear_cast(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = getattr(mod, "weight", None)
    if isinstance(mod, nn.Linear) and isinstance(w, torch.Tensor) and w.is_floating_point() and x.dtype != w.dtype:
        return mod(x.to(w.dtype)).to(x.dtype)
    out = mod(x)
    if isinstance(out, torch.Tensor) and out.is_floating_point() and out.dtype != x.dtype:
        return out.to(x.dtype)
    return out


def _conv_cast(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_floating_point() and x.dtype != w.dtype:
        return mod(x.to(w.dtype)).to(x.dtype)
    out = mod(x)
    if isinstance(out, torch.Tensor) and out.is_floating_point() and out.dtype != x.dtype:
        return out.to(x.dtype)
    return out


# ---------------------------------------------------------------------------
# Audio Front End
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


class Frontend(nn.Module):
    """Samples in -1..1 -> normalised log-mel (T, n_mels)."""

    def __init__(self, audio: AudioConfig):
        super().__init__()
        self.audio = audio
        self.register_buffer("window", torch.hann_window(audio.window), persistent=False)
        self.register_buffer("filters", mel_filters(audio), persistent=False)
        self.register_buffer("mean", torch.zeros(audio.n_mels))
        self.register_buffer("std", torch.ones(audio.n_mels))

    def frames_of(self, samples: int) -> int:
        return max(0, (int(samples) - self.audio.window) // self.audio.hop + 1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        a = self.audio
        with torch.autocast(wav.device.type, enabled=False):
            spec = torch.fft.rfft(wav.float().unfold(0, a.window, a.hop) * self.window.float(), n=a.n_fft)
            logmel = torch.log((spec.real ** 2 + spec.imag ** 2) @ self.filters.float() + a.log_floor)
            return (logmel - self.mean.float()) / self.std.float()


# ---------------------------------------------------------------------------
# Zipformer2 Building Blocks (1:1 state_dict keys with simulacra-inc/chibi-asr-v2)
# ---------------------------------------------------------------------------


class Left:
    """Sliding left-context buffer kept between streaming chunks."""

    def __init__(self, keep: int, frames: Optional[torch.Tensor] = None, dim: int = 0):
        self.keep = int(keep)
        self.frames = frames
        self.dim = int(dim)

    def __len__(self) -> int:
        return 0 if self.frames is None else int(self.frames.shape[self.dim])

    def join(self, x: torch.Tensor) -> torch.Tensor:
        if self.frames is None:
            joined = x
        else:
            joined = torch.cat([self.frames.to(device=x.device, dtype=x.dtype), x], self.dim)
        keep = min(self.keep, int(joined.shape[self.dim]))
        self.frames = joined.narrow(self.dim, int(joined.shape[self.dim]) - keep, keep)
        return joined


@dataclass
class LayerState:
    key: Left
    nonlin: Left
    value1: Left
    value2: Left
    conv1: Left
    conv2: Left


@dataclass
class State:
    convnext: Left
    stacks: List[List[LayerState]]


@dataclass
class Encoded:
    embed: torch.Tensor
    stacks: List[torch.Tensor]
    out: torch.Tensor


class Swoosh(nn.Module):
    def __init__(self, c: SwooshConfig):
        super().__init__()
        self.c = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = F.softplus(xf - self.c.shift) - self.c.slope * xf - self.c.offset
        return y.to(x.dtype)


class BiasNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        denom = ((xf - self.bias.float()) ** 2).mean(-1, keepdim=True) ** -0.5
        return (xf * (denom * self.log_scale.float().exp())).to(x.dtype)


class Bypass(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.bypass_scale = nn.Parameter(torch.full((dim,), 0.5))

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        s = self.bypass_scale.to(device=before.device, dtype=before.dtype)
        return before + (after.to(before.dtype) - before) * s


def positions(dim: int, first: int, last: int, device: torch.device) -> torch.Tensor:
    """CompactRelPositionalEncoding of offsets first..last -> (last - first + 1, dim)."""
    x = torch.arange(first, last + 1, device=device, dtype=torch.float32)[:, None]
    squeeze = dim ** 0.5
    x = squeeze * x.sign() * ((x.abs() + squeeze).log() - math.log(squeeze))
    angle = (x / (dim / (2 * math.pi))).atan() * torch.arange(1, dim // 2 + 1, device=device, dtype=torch.float32)
    out = torch.stack([angle.cos(), angle.sin()], -1).flatten(1)
    out[:, -1] = 1.0
    return out


class AttentionWeights(nn.Module):
    def __init__(self, net: NetworkConfig, stack: StackConfig):
        super().__init__()
        self.heads = stack.heads
        self.sizes = [stack.heads * d for d in (net.query_head_dim, net.query_head_dim, net.pos_head_dim)]
        self.in_proj = nn.Linear(stack.dim, sum(self.sizes))
        self.linear_pos = nn.Linear(net.pos_dim, stack.heads * net.pos_head_dim, bias=False)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(len(x), self.heads, -1).transpose(0, 1)

    def forward(
        self,
        x: torch.Tensor,
        offsets: torch.Tensor,
        left: Left,
        valid: Optional[int] = None,
    ) -> torch.Tensor:
        query, key, by_position = _linear_cast(self.in_proj, x).split(self.sizes, -1)
        key = left.join(key)
        t, s = len(x), len(key)
        scores = self.split_heads(query).float() @ self.split_heads(key).float().mT
        pos_proj = _linear_cast(self.linear_pos, offsets.to(x.dtype))
        by_offset = self.split_heads(by_position).float() @ self.split_heads(pos_proj).float().mT
        column = torch.arange(s, device=x.device) + torch.arange(t - 1, -1, -1, device=x.device)[:, None]
        scores = scores + by_offset.gather(2, column.expand(self.heads, t, s))
        if valid is not None:
            scores[..., s - t + valid :] = float("-inf")
        return scores.softmax(-1).to(x.dtype)


class SelfAttention(nn.Module):
    def __init__(self, net: NetworkConfig, stack: StackConfig):
        super().__init__()
        hidden = stack.heads * net.value_head_dim
        self.in_proj = nn.Linear(stack.dim, hidden)
        self.out_proj = nn.Linear(hidden, stack.dim)

    def forward(self, x: torch.Tensor, weights: torch.Tensor, left: Left) -> torch.Tensor:
        value = left.join(_linear_cast(self.in_proj, x))
        value = value.reshape(len(value), len(weights), -1).transpose(0, 1)
        ctx = (weights.float() @ value.float()).to(x.dtype).transpose(0, 1).flatten(1)
        return _linear_cast(self.out_proj, ctx)


class NonlinAttention(nn.Module):
    def __init__(self, stack: StackConfig):
        super().__init__()
        self.in_proj = nn.Linear(stack.dim, 3 * stack.nonlin_attention)
        self.out_proj = nn.Linear(stack.nonlin_attention, stack.dim)

    def forward(self, x: torch.Tensor, weights: torch.Tensor, left: Left) -> torch.Tensor:
        gate, val, out = _linear_cast(self.in_proj, x).chunk(3, -1)
        mixed = (weights.float() @ left.join(val * gate.tanh()).float()).to(x.dtype) * out
        return _linear_cast(self.out_proj, mixed)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, swoosh_l: Swoosh):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.activation = swoosh_l
        self.out_proj = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _linear_cast(self.out_proj, self.activation(_linear_cast(self.in_proj, x)))


class ChunkCausalConv(nn.Module):
    """Causal depthwise convolution + chunk-local depthwise convolution with edge scaling."""

    def __init__(self, dim: int, kernel: int):
        super().__init__()
        self.kernel = int(kernel)
        self.causal_conv = nn.Conv1d(dim, dim, kernel // 2 + 1, groups=dim)
        self.chunkwise_conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.chunkwise_conv_scale = nn.Parameter(torch.zeros(2, dim, kernel))

    def edge_scale(self, t: int, dtype: torch.dtype) -> torch.Tensor:
        n = min(t, self.kernel)
        first, last = self.chunkwise_conv_scale.to(dtype)
        return 1.0 + F.pad(first[:, :n], (0, t - n)) + F.pad(last[:, -n:], (t - n, 0))

    def forward(self, x: torch.Tensor, left: Left) -> torch.Tensor:
        t = len(x)
        xc = left.join(x).T
        c1 = _conv_cast(self.causal_conv, xc)
        c2 = _conv_cast(self.chunkwise_conv, xc[:, -t:]) * self.edge_scale(t, x.dtype)
        return (c1 + c2).T


class ConvModule(nn.Module):
    def __init__(self, dim: int, kernel: int, swoosh_r: Swoosh):
        super().__init__()
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = ChunkCausalConv(dim, kernel)
        self.activation = swoosh_r
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, left: Left, valid: Optional[int] = None) -> torch.Tensor:
        x, gate = _linear_cast(self.in_proj, x).chunk(2, -1)
        x = x * gate.sigmoid()
        if valid is not None and valid < len(x):
            mask = (torch.arange(len(x), device=x.device) < valid).to(x.dtype).unsqueeze(-1)
            x = x * mask
        return _linear_cast(self.out_proj, self.activation(self.depthwise_conv(x, left)))


class Layer(nn.Module):
    def __init__(self, net: NetworkConfig, stack: StackConfig):
        super().__init__()
        dim = stack.dim
        swoosh_l = Swoosh(net.swoosh_l)
        swoosh_r = Swoosh(net.swoosh_r)
        self.stack = stack
        self.self_attn_weights = AttentionWeights(net, stack)
        self.self_attn1 = SelfAttention(net, stack)
        self.self_attn2 = SelfAttention(net, stack)
        self.feed_forward1, self.feed_forward2, self.feed_forward3 = (
            FeedForward(dim, hidden, swoosh_l) for hidden in stack.feedforward
        )
        self.nonlin_attention = NonlinAttention(stack)
        self.conv_module1 = ConvModule(dim, stack.kernel, swoosh_r)
        self.conv_module2 = ConvModule(dim, stack.kernel, swoosh_r)
        self.norm = BiasNorm(dim)
        self.bypass = Bypass(dim)
        self.bypass_mid = Bypass(dim)

    def start(self, left: int) -> LayerState:
        before = self.stack.kernel // 2
        dev = _module_device(self)
        silence = torch.zeros(before, self.stack.dim, device=dev, dtype=torch.float32)
        return LayerState(
            key=Left(left),
            nonlin=Left(left),
            value1=Left(left),
            value2=Left(left),
            conv1=Left(before, silence),
            conv2=Left(before, silence),
        )

    def forward(
        self,
        x: torch.Tensor,
        offsets: torch.Tensor,
        state: LayerState,
        valid: Optional[int] = None,
    ) -> torch.Tensor:
        before = x
        weights = self.self_attn_weights(x, offsets, state.key, valid)
        x = x + self.feed_forward1(x).to(x.dtype)
        x = x + self.nonlin_attention(x, weights[0], state.nonlin).to(x.dtype)
        x = x + self.self_attn1(x, weights, state.value1).to(x.dtype)
        x = x + self.conv_module1(x, state.conv1, valid).to(x.dtype)
        x = x + self.feed_forward2(x).to(x.dtype)
        x = self.bypass_mid(before, x)
        x = x + self.self_attn2(x, weights, state.value2).to(x.dtype)
        x = x + self.conv_module2(x, state.conv2, valid).to(x.dtype)
        x = x + self.feed_forward3(x).to(x.dtype)
        return self.bypass(before, self.norm(x))


class Layers(nn.Module):
    def __init__(self, net: NetworkConfig, stack: StackConfig):
        super().__init__()
        self.pos_dim = net.pos_dim
        self.layers = nn.ModuleList(Layer(net, stack) for _ in range(stack.layers))

    def start(self, left: int) -> List[LayerState]:
        return [layer.start(left) for layer in self.layers]

    def forward(self, x: torch.Tensor, states: List[LayerState], valid: Optional[int] = None) -> torch.Tensor:
        offsets = positions(self.pos_dim, -(len(states[0].key) + len(x) - 1), len(x) - 1, x.device)
        for layer, state in zip(self.layers, states, strict=True):
            x = layer(x, offsets, state, valid)
        return x


class Downsample(nn.Module):
    """Weighted mean of every `factor` frames; last frame repeats to fill the last group."""

    def __init__(self, factor: int):
        super().__init__()
        self.factor = int(factor)
        self.bias = nn.Parameter(torch.zeros(factor))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rem = (-len(x)) % self.factor
        if rem > 0:
            x = torch.cat([x, x[-1:].expand(rem, -1)], dim=0)
        w = self.bias.float().softmax(0).to(x.dtype)[:, None]
        return (x.unflatten(0, (-1, self.factor)) * w).sum(1)


class DownsampledLayers(nn.Module):
    def __init__(self, net: NetworkConfig, stack: StackConfig):
        super().__init__()
        self.factor = int(stack.downsample)
        self.downsample = Downsample(stack.downsample)
        self.encoder = Layers(net, stack)
        self.out_combiner = Bypass(stack.dim)

    def start(self, left: int) -> List[LayerState]:
        return self.encoder.start(left // self.factor)

    def forward(self, x: torch.Tensor, states: List[LayerState], valid: Optional[int] = None) -> torch.Tensor:
        sub_valid = None if valid is None else -(-valid // self.factor)
        y = self.encoder(self.downsample(x), states, sub_valid)
        return self.out_combiner(x, y.repeat_interleave(self.factor, 0)[: len(x)])


class Zipformer(nn.Module):
    def __init__(self, net: NetworkConfig):
        super().__init__()
        if net.stacks[-1].dim != max(s.dim for s in net.stacks):
            raise ValueError("The last stack must be the widest: its output is the encoder's")
        self.dims = [s.dim for s in net.stacks]
        self.encoders = nn.ModuleList(
            (Layers if s.downsample == 1 else DownsampledLayers)(net, s) for s in net.stacks
        )
        self.downsample_output = Downsample(net.output_downsample)

    def start(self, left: int) -> List[List[LayerState]]:
        return [encoder.start(left) for encoder in self.encoders]

    def forward(
        self,
        x: torch.Tensor,
        states: List[List[LayerState]],
        valid: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        outputs = []
        for dim, encoder, state in zip(self.dims, self.encoders, states, strict=True):
            if dim != x.shape[-1]:
                x = F.pad(x, (0, dim - x.shape[-1]))
            x = encoder(x, state, valid)
            outputs.append(x)
        return outputs, self.downsample_output(x)


class ConvNeXt(nn.Module):
    def __init__(self, channels: int, net: NetworkConfig):
        super().__init__()
        self.ahead = net.convnext_kernel // 2
        self.depthwise_conv = nn.Conv2d(
            channels, channels, net.convnext_kernel, padding=(0, self.ahead), groups=channels
        )
        self.pointwise_conv1 = nn.Conv2d(channels, net.convnext_hidden, 1)
        self.activation = Swoosh(net.swoosh_l)
        self.pointwise_conv2 = nn.Conv2d(net.convnext_hidden, channels, 1)

    def forward(self, x: torch.Tensor, left: Left) -> torch.Tensor:
        x_cur, ahead = x[:, : -self.ahead], x[:, -self.ahead :]
        y = _conv_cast(self.depthwise_conv, torch.cat([left.join(x_cur), ahead], 1))
        y = _conv_cast(self.pointwise_conv1, y)
        y = self.activation(y)
        y = _conv_cast(self.pointwise_conv2, y)
        return x_cur + y


class Embed(nn.Module):
    """Log-mel (100 Hz) -> (frames, dim) at 50 Hz."""

    def __init__(self, n_mels: int, net: NetworkConfig):
        super().__init__()
        a, b, c = net.embed_channels
        self.conv = nn.ModuleDict(
            {
                "0": nn.Conv2d(1, a, 3, padding=(0, 1)),
                "4": nn.Conv2d(a, b, 3, stride=2),
                "7": nn.Conv2d(b, c, 3, stride=(1, 2)),
            }
        )
        self.activation = Swoosh(net.swoosh_r)
        self.convnext = ConvNeXt(c, net)
        self.bands = ((n_mels - 1) // 2 - 1) // 2
        self.channels = c
        self.out = nn.Linear(c * self.bands, net.stacks[0].dim)
        self.out_norm = BiasNorm(net.stacks[0].dim)

    @property
    def ahead(self) -> int:
        return 7 + 2 * self.convnext.ahead

    def start(self) -> Left:
        ahead = self.convnext.ahead
        dev = _module_device(self)
        return Left(ahead, torch.zeros(self.channels, ahead, self.bands, device=dev, dtype=torch.float32), dim=1)

    def forward(self, x: torch.Tensor, left: Left, ends: bool) -> torch.Tensor:
        x = x[None]
        for conv in self.conv.values():
            x = self.activation(_conv_cast(conv, x))
        if ends:
            x = F.pad(x, (0, 0, 0, self.convnext.ahead))
        x = self.convnext(x, left)
        return self.out_norm(_linear_cast(self.out, x.transpose(0, 1).flatten(1)))


class Predictor(nn.Module):
    def __init__(self, vocab: int, net: NetworkConfig):
        super().__init__()
        d = net.predictor_dim
        self.context = net.predictor_context
        self.embedding = nn.Embedding(vocab, d)
        self.conv = nn.Conv1d(d, d, net.predictor_context, groups=d // net.predictor_group, bias=False)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        x = self.embedding(history.clamp(min=0))
        mask = (history >= 0)[..., None].to(x.dtype)
        x = x * mask
        return F.relu(_conv_cast(self.conv, x.mT))[..., 0]


class Joiner(nn.Module):
    def __init__(self, vocab: int, net: NetworkConfig):
        super().__init__()
        self.encoder_proj = nn.Linear(net.stacks[-1].dim, net.joiner_dim)
        self.decoder_proj = nn.Linear(net.predictor_dim, net.joiner_dim)
        self.output_linear = nn.Linear(net.joiner_dim, vocab)

    def forward(self, encoded: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
        return _linear_cast(self.output_linear, torch.tanh(encoded + predicted))


class ChibiASRv2(nn.Module):
    """Full `simulacra-inc/chibi-asr-v2` model with 1:1 parameter names."""

    def __init__(self, config: ChibiASRv2Config):
        super().__init__()
        self.config = config
        net, vocab = config.network, len(config.tokens)
        self.frontend = Frontend(config.audio)
        self.encoder_embed = Embed(config.audio.n_mels, net)
        self.encoder = Zipformer(net)
        self.decoder = Predictor(vocab, net)
        self.joiner = Joiner(vocab, net)

    def start(self, left: int) -> State:
        return State(self.encoder_embed.start(), self.encoder.start(left))

    def encode(self, feats: torch.Tensor, state: State, ends: bool = False, padding: int = 0) -> Encoded:
        x = self.encoder_embed(feats, state.convnext, ends)
        if not padding:
            stacks, out = self.encoder(x, state.stacks)
            return Encoded(x, stacks, out)
        if not ends:
            raise ValueError("Only a whole utterance is read with padding")
        valid = (len(feats) - padding - 7) // 2
        stacks, out = self.encoder(x, state.stacks, valid)
        return Encoded(x[:valid], [s[:valid] for s in stacks], out[: -(-valid // self.encoder.downsample_output.factor)])

    def silence_frame(self, device: Optional[torch.device] = None) -> torch.Tensor:
        dev = device or _module_device(self.frontend)
        return self.frontend(torch.zeros(self.config.audio.window, device=dev, dtype=torch.float32))

    def encode_full(self, feats: torch.Tensor) -> Encoded:
        padding = self.config.decoding.padding
        sil = self.silence_frame(feats.device).to(feats.dtype)
        padded = torch.cat([feats, sil.expand(padding, -1)], dim=0)
        return self.encode(padded, self.start(0), ends=True, padding=padding)


# ---------------------------------------------------------------------------
# Loading helper (HF Hub, local folder, or KIRI standalone checkpoint)
# ---------------------------------------------------------------------------


def load_chibi_asr_v2(
    source: Union[str, Path] = "simulacra-inc/chibi-asr-v2",
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ChibiASRv2:
    """Load `ChibiASRv2` from a HF repo ID, local checkpoint folder, or KIRI checkpoint."""
    from safetensors.torch import load_file

    p = Path(str(source)).expanduser()
    if p.is_dir() and (p / "kiri_structure.json").is_file():
        import kiri

        return kiri.load(p, device=device)

    if p.is_dir() and (p / "config.json").is_file() and (p / "model.safetensors").is_file():
        cfg_path = p / "config.json"
        wt_path = p / "model.safetensors"
    else:
        from huggingface_hub import hf_hub_download

        cfg_path = Path(hf_hub_download(str(source), "config.json"))
        wt_path = Path(hf_hub_download(str(source), "model.safetensors"))

    cfg = ChibiASRv2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    model = ChibiASRv2(cfg)
    state = load_file(str(wt_path), device="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(device=device, dtype=dtype)
    model.frontend.to(dtype=torch.float32)
    return model.eval()


# ---------------------------------------------------------------------------
# Decoding, Hotword Biasing & Streaming (matches official chibi-asr-v2)
# ---------------------------------------------------------------------------


def token_ids(word: str, tokens: Sequence[str]) -> List[int]:
    index = {t: i for i, t in enumerate(tokens)}
    out: List[int] = []
    for c in word:
        for d in (c if c in index else unicodedata.normalize("NFKC", c)):
            if d not in index:
                raise ValueError(f"{word!r} has {d!r}, which the vocabulary cannot write")
            out.append(index[d])
    if not out:
        raise ValueError("An empty word cannot be registered")
    return out


class Dictionary:
    """Aho-Corasick hotword biasing automaton matching official chibi-asr-v2."""

    def __init__(self, words: Sequence[str], tokens: Sequence[str], score: float):
        self.vocab = len(tokens)
        self.next: List[Dict[int, int]] = [{}]
        self.held: List[float] = [0.0]
        self.finished: List[float] = [0.0]
        for word in words:
            state = 0
            for tok in token_ids(word, tokens):
                if tok not in self.next[state]:
                    self.next[state][tok] = len(self.next)
                    self.next.append({})
                    self.held.append(self.held[state] + score)
                    self.finished.append(0.0)
                state = self.next[state][tok]
            self.finished[state] = self.held[state]
        self.fail = [0] * len(self.next)
        queue: deque[int] = deque([0])
        while queue:
            state = queue.popleft()
            for tok, after in self.next[state].items():
                if state != 0:
                    self.fail[after] = self.step(self.fail[state], tok)
                self.finished[after] += self.finished[self.fail[after]]
                queue.append(after)
        self._bonuses: Dict[int, torch.Tensor] = {}

    def step(self, state: int, token: int) -> int:
        if token == 0:
            return state
        while token not in self.next[state]:
            if state == 0:
                return 0
            state = self.fail[state]
        return self.next[state][token]

    def _row(self, state: int) -> torch.Tensor:
        row = torch.full((self.vocab,), -self.held[state])
        suffix = state
        while True:
            for tok in self.next[suffix]:
                after = self.step(state, tok)
                row[tok] = self.held[after] - self.held[state] + self.finished[after]
            if suffix == 0:
                break
            suffix = self.fail[suffix]
        row[0] = 0.0
        return row

    def bonuses(self, states: Sequence[int], device: torch.device) -> torch.Tensor:
        for s in set(states) - set(self._bonuses):
            self._bonuses[s] = self._row(s).to(device)
        return torch.stack([self._bonuses[s] for s in states])

    def final(self, state: int) -> float:
        return -self.held[state]


def history(tokens: Sequence[int], context: int) -> List[int]:
    return ([-1] * (context - 1) + [0] + list(tokens))[-context:]


class Greedy:
    def __init__(self, model: ChibiASRv2, blank_penalty: float):
        self.model = model
        self.blank_penalty = float(blank_penalty)
        self.tokens: List[int] = []
        self.predicted = self.predict()

    def predict(self) -> torch.Tensor:
        device = _module_device(self.model.joiner)
        last = torch.tensor([history(self.tokens, self.model.decoder.context)], device=device)
        return _linear_cast(self.model.joiner.decoder_proj, self.model.decoder(last))

    def advance(self, frames: torch.Tensor) -> None:
        proj = _linear_cast(self.model.joiner.encoder_proj, frames)
        for frame in proj:
            logits = self.model.joiner(frame, self.predicted)[0].float()
            logits[0] -= self.blank_penalty
            tok = int(logits.argmax())
            if tok != 0:
                self.tokens.append(tok)
                self.predicted = self.predict()


@dataclass
class Hypothesis:
    tokens: List[int]
    score: float
    word: int


class Beam:
    def __init__(
        self,
        model: ChibiASRv2,
        beam: int,
        blank_penalty: float,
        dictionary: Optional[Dictionary] = None,
    ):
        self.model = model
        self.beam = int(beam)
        self.blank_penalty = float(blank_penalty)
        self.dictionary = dictionary
        self.hypotheses: List[Hypothesis] = [Hypothesis([], 0.0, 0)]

    def advance(self, frames: torch.Tensor) -> None:
        proj = _linear_cast(self.model.joiner.encoder_proj, frames)
        for frame in proj:
            self.step(frame)

    def step(self, frame: torch.Tensor) -> None:
        joiner, hyps, device = self.model.joiner, self.hypotheses, frame.device
        last = torch.tensor([history(h.tokens, self.model.decoder.context) for h in hyps], device=device)
        dec_proj = _linear_cast(joiner.decoder_proj, self.model.decoder(last))
        logits = joiner(frame, dec_proj).float()
        logits[:, 0] -= self.blank_penalty
        scores = logits.log_softmax(-1) + torch.tensor([h.score for h in hyps], device=device, dtype=torch.float32)[:, None]
        if self.dictionary is not None:
            scores = scores + self.dictionary.bonuses([h.word for h in hyps], device)
        best, where = scores.flatten().topk(min(self.beam, scores.numel()))
        merged: Dict[Tuple[int, ...], Hypothesis] = {}
        vocab = scores.shape[1]
        for score, i in zip(best.tolist(), where.tolist()):
            source, tok = divmod(i, vocab)
            h = hyps[source]
            tokens = h.tokens if tok == 0 else h.tokens + [tok]
            key = tuple(tokens)
            same = merged.get(key)
            if same is not None:
                a = same.score
                same.score = max(a, score) + math.log1p(math.exp(-abs(a - score)))
            else:
                word = 0 if self.dictionary is None else self.dictionary.step(h.word, tok)
                merged[key] = Hypothesis(tokens, score, word)
        self.hypotheses = list(merged.values())

    @property
    def tokens(self) -> List[int]:
        ctx = self.model.decoder.context

        def mean(h: Hypothesis) -> float:
            unfinished = 0.0 if self.dictionary is None else self.dictionary.final(h.word)
            return (h.score + unfinished) / (len(h.tokens) + ctx)

        return max(self.hypotheses, key=mean).tokens


DROPPED = "\0"


def without_fillers(shown: Sequence[str], fillers: Sequence[str], before: str) -> str:
    text = "".join(DROPPED if s in fillers else s for s in shown)
    if not fillers:
        return text.replace(DROPPED, "")
    spelled = "|".join(re.escape(f) for f in sorted(fillers, key=len, reverse=True))
    return re.sub(f"(?:^|(?<=[{re.escape(before)}{DROPPED}]))(?:{spelled})+", "", text).replace(DROPPED, "")


@dataclass
class RecognitionResult:
    text: str
    tokens: List[int]


def decode_tokens(config: ChibiASRv2Config, tokens: Sequence[int], fillers: Optional[bool] = None) -> str:
    write_fillers = config.decoding.write_fillers if fillers is None else bool(fillers)
    shown = [config.tokens[t] for t in tokens]
    if write_fillers:
        return "".join(shown)
    return without_fillers(shown, config.fillers, config.filler_before)


def _make_search(
    model: ChibiASRv2,
    mode: str,
    beam: Optional[int] = None,
    blank_penalty: Optional[float] = None,
    words: Sequence[str] = (),
    word_score: Optional[float] = None,
) -> Union[Greedy, Beam]:
    cfg = model.config
    eff_beam = cfg.decoding.beam if beam is None else int(beam)
    chosen = next((s for s in cfg.decoding.searches if s.beam == eff_beam), None)
    if blank_penalty is None:
        if chosen is None:
            raise ValueError(f"config has no blank_penalty for beam={eff_beam}")
        blank_penalty = float(getattr(chosen.blank_penalty, mode))
    if not words:
        return Greedy(model, blank_penalty) if eff_beam == 1 else Beam(model, eff_beam, blank_penalty)
    if word_score is None:
        if chosen is None or chosen.word_score is None:
            raise ValueError(f"config has no word_score for beam={eff_beam}")
        word_score = float(chosen.word_score)
    return Beam(model, eff_beam, blank_penalty, Dictionary(words, cfg.tokens, word_score))


@torch.no_grad()
def recognize(
    model: ChibiASRv2,
    samples: Union[np.ndarray, torch.Tensor],
    *,
    device: Optional[Union[str, torch.device]] = None,
    beam: Optional[int] = None,
    blank_penalty: Optional[float] = None,
    words: Sequence[str] = (),
    word_score: Optional[float] = None,
    fillers: Optional[bool] = None,
) -> RecognitionResult:
    """Whole-utterance full-context recognition matching official chibi-asr-v2."""
    dev = torch.device(device) if device is not None else _module_device(model)
    wav = torch.as_tensor(samples, dtype=torch.float32, device=dev)
    if wav.ndim != 1:
        wav = wav.reshape(-1)
    tail = wav.new_zeros(model.config.decoding.tail * model.config.audio.hop)
    feats = model.frontend(torch.cat([wav, tail], dim=0))
    enc = model.encode_full(feats)
    search = _make_search(model, "full", beam=beam, blank_penalty=blank_penalty, words=words, word_score=word_score)
    search.advance(enc.out)
    toks = list(search.tokens)
    return RecognitionResult(decode_tokens(model.config, toks, fillers), toks)


@torch.no_grad()
def recognize_streaming(
    model: ChibiASRv2,
    samples: Union[np.ndarray, torch.Tensor],
    *,
    device: Optional[Union[str, torch.device]] = None,
    beam: Optional[int] = None,
    blank_penalty: Optional[float] = None,
    words: Sequence[str] = (),
    word_score: Optional[float] = None,
    fillers: Optional[bool] = None,
) -> RecognitionResult:
    """320 ms chunked streaming recognition matching official chibi-asr-v2 `Stream`."""
    dev = torch.device(device) if device is not None else _module_device(model)
    wav = torch.as_tensor(samples, dtype=torch.float32, device=dev)
    if wav.ndim != 1:
        wav = wav.reshape(-1)
    cfg = model.config
    chunk = 2 * cfg.stream.chunk
    ahead = model.encoder_embed.ahead
    silence = model.silence_frame(dev)
    tail = cfg.decoding.tail
    state = model.start(cfg.stream.left)
    search = _make_search(model, "stream", beam=beam, blank_penalty=blank_penalty, words=words, word_score=word_score)

    feats = model.frontend(wav) if model.frontend.frames_of(len(wav)) > 0 else silence[:0]
    buf = feats
    while len(buf) >= chunk + ahead:
        enc = model.encode(buf[: chunk + ahead], state)
        search.advance(enc.out)
        buf = buf[chunk:]

    rem_chunks = math.ceil((len(buf) + tail) / chunk)
    pad_n = rem_chunks * chunk + ahead - len(buf)
    if pad_n > 0:
        buf = torch.cat([buf, silence.expand(pad_n, -1)], dim=0)
    while len(buf) >= chunk + ahead:
        enc = model.encode(buf[: chunk + ahead], state)
        search.advance(enc.out)
        buf = buf[chunk:]

    toks = list(search.tokens)
    return RecognitionResult(decode_tokens(cfg, toks, fillers), toks)


# ---------------------------------------------------------------------------
# KIRI CircuitSite Extraction
# ---------------------------------------------------------------------------


CHIBI_ASR_V2_AUX_MODULES: Tuple[str, ...] = (
    "encoder_embed.out",
    "decoder.embedding",
    "joiner.encoder_proj",
    "joiner.decoder_proj",
    "joiner.output_linear",
)


def extract_chibi_asr_v2_sites(
    model: ChibiASRv2,
    include_subspaces: bool = True,
    min_neuron_ratio: float = 0.25,
    min_subspace_ratio: float = 1.0,
) -> List[CircuitSite]:
    """Extract ordered typed `CircuitSite`s from `ChibiASRv2` Zipformer + Joiner."""
    sites: List[CircuitSite] = []
    stage = 0
    for s_idx, stack_mod in enumerate(model.encoder.encoders):
        if isinstance(stack_mod, DownsampledLayers):
            layers = stack_mod.encoder.layers
            prefix = f"encoder.encoders.{s_idx}.encoder.layers"
        else:
            layers = stack_mod.layers
            prefix = f"encoder.encoders.{s_idx}.layers"

        for l_idx, layer in enumerate(layers):
            lp = f"{prefix}.{l_idx}"
            for ff_name in ("feed_forward1", "feed_forward2", "feed_forward3"):
                ff = getattr(layer, ff_name)
                sites.append(
                    NeuronSite(
                        name=f"{lp}.{ff_name}",
                        stage=stage,
                        group="enc_ffn",
                        min_keep_ratio=min_neuron_ratio,
                        up_module=ff.in_proj,
                        down_module=ff.out_proj,
                        up_path=f"{lp}.{ff_name}.in_proj",
                        down_path=f"{lp}.{ff_name}.out_proj",
                        output_scale=1.0,
                        metadata={"activation": "swoosh_l", "stack": s_idx, "layer": l_idx},
                    )
                )
            if include_subspaces:
                sites.append(
                    SubspaceSite(
                        name=f"{lp}.self_attn_weights.in_proj",
                        stage=stage,
                        group="enc_attn",
                        min_keep_ratio=min_subspace_ratio,
                        module=layer.self_attn_weights.in_proj,
                        path=f"{lp}.self_attn_weights.in_proj",
                    )
                )
                for attn_name in ("self_attn1", "self_attn2"):
                    am = getattr(layer, attn_name)
                    for attr in ("in_proj", "out_proj"):
                        sites.append(
                            SubspaceSite(
                                name=f"{lp}.{attn_name}.{attr}",
                                stage=stage,
                                group="enc_attn",
                                min_keep_ratio=min_subspace_ratio,
                                module=getattr(am, attr),
                                path=f"{lp}.{attn_name}.{attr}",
                            )
                        )
                for attr in ("in_proj", "out_proj"):
                    sites.append(
                        SubspaceSite(
                            name=f"{lp}.nonlin_attention.{attr}",
                            stage=stage,
                            group="enc_nonlin_attn",
                            min_keep_ratio=min_subspace_ratio,
                            module=getattr(layer.nonlin_attention, attr),
                            path=f"{lp}.nonlin_attention.{attr}",
                        )
                    )
                for conv_name in ("conv_module1", "conv_module2"):
                    cm = getattr(layer, conv_name)
                    for attr in ("in_proj", "out_proj"):
                        sites.append(
                            SubspaceSite(
                                name=f"{lp}.{conv_name}.{attr}",
                                stage=stage,
                                group="enc_conv",
                                min_keep_ratio=min_subspace_ratio,
                                module=getattr(cm, attr),
                                path=f"{lp}.{conv_name}.{attr}",
                            )
                        )
            stage += 1

    return sites


__all__ = [
    "AudioConfig",
    "SwooshConfig",
    "StackConfig",
    "NetworkConfig",
    "StreamConfig",
    "PenaltyConfig",
    "SearchConfig",
    "DecodingConfig",
    "ChibiASRv2Config",
    "make_tiny_chibi_asr_v2_config",
    "Frontend",
    "Left",
    "LayerState",
    "State",
    "Encoded",
    "Swoosh",
    "BiasNorm",
    "Bypass",
    "positions",
    "AttentionWeights",
    "SelfAttention",
    "NonlinAttention",
    "FeedForward",
    "ChunkCausalConv",
    "ConvModule",
    "Layer",
    "Layers",
    "Downsample",
    "DownsampledLayers",
    "Zipformer",
    "ConvNeXt",
    "Embed",
    "Predictor",
    "Joiner",
    "ChibiASRv2",
    "Dictionary",
    "Greedy",
    "Beam",
    "RecognitionResult",
    "decode_tokens",
    "without_fillers",
    "recognize",
    "recognize_streaming",
    "load_chibi_asr_v2",
    "extract_chibi_asr_v2_sites",
    "CHIBI_ASR_V2_AUX_MODULES",
    "compute_cer",
    "edit_distance",
    "eval_form",
]
