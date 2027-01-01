"""Standalone pure-PyTorch adapter for simulacra-inc/chibi-tts (~4.54M params).

Matches official `simulacra-inc/chibi-tts` (Apache-2.0) `config.json` and
`model.safetensors` state dict 1:1 (`strict=True`), with:
  - Exact Layer-1 phoneme table & `devoice-v2` rule
  - Exact Transformer `Stack`s (encoder 4, prosody 2, acoustic 5), `Predictor`,
    and float32 `SourceFilter` vocoder (24 kHz pulse-train + noise cepstrum filter)
  - Full official `synthesize()` / `utterance()` deterministic pipeline
  - Typed KIRI `CircuitSite` extractor (protecting sensitive vocoder/duration heads)
  - `ModelProfile` (`"chibi_tts"`) and acoustic/prosody evaluation metrics
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kiri.sites import CircuitSite, NeuronSite, SubspaceSite


# ---------------------------------------------------------------------------
# Symbol table & devoice-v2 (matching simulacra-inc/chibi-tts text.py)
# ---------------------------------------------------------------------------

LAYOUT = "ja-l1-1"
DEVOICE = "devoice-v2"
PITCH_VALUES = 4

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
PUNCTUATION = ("_", "?", "!")
VOWELS = ("a", "i", "u", "e", "o")
DEVOICED = ("A", "I", "U", "E", "O")
CONSONANTS = (
    "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j", "v",
    "N", "cl", "sh", "ch", "ts", "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy",
    "kw", "gw",
)
PHONES = VOWELS + DEVOICED + CONSONANTS
SYMBOLS = (PAD, BOS, EOS, SP, UNK) + PUNCTUATION + PHONES
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
MORA_END = frozenset(VOWELS) | frozenset(DEVOICED) | {"N", "cl"}
VOICELESS_ONSETS = frozenset(("k", "s", "t", "h", "p", "f", "sh", "ch", "ts", "ky", "hy", "py", "fy", "ty", "kw"))
FRICATIVES = frozenset(("s", "sh", "h", "f", "hy", "fy"))
FINAL = ("_", "?", "!", EOS)
LAYER1_SYMBOLS = frozenset(SYMBOLS) - frozenset(DEVOICED) - {PAD, UNK}
FALL = 3


def _moras(symbols: Sequence[str], stress: Sequence[int]) -> list:
    moras, onset = [], []
    for i, s in enumerate(symbols):
        if s in (SP,) + PUNCTUATION + (EOS,):
            if moras and moras[-1][3] in ("", SP):
                moras[-1][3] = s
            continue
        if s in MORA_END:
            moras.append([onset, i, stress[i], ""])
            onset = []
        elif s in PHONE_SET:
            onset.append(s)
    return moras


def devoice(symbols: Sequence[str], stress: Sequence[int]) -> Tuple[str, ...]:
    moras = _moras(symbols, stress)
    out = list(symbols)
    done = [False] * len(moras)

    def candidate(m):
        return out[m[1]] in ("i", "u") and bool(m[0]) and m[0][-1] in VOICELESS_ONSETS

    def can_go(k):
        onset, end, pitch, after = moras[k]
        if after in FINAL or k + 1 == len(moras):
            return onset[-1] == "s" and out[end] == "u"
        nxt = moras[k + 1]
        return pitch != FALL and symbols[nxt[1]] != "cl" and bool(nxt[0]) and nxt[0][0] in VOICELESS_ONSETS

    k = 0
    while k < len(moras):
        if not candidate(moras[k]) or (k and done[k - 1]) or not can_go(k):
            k += 1
            continue
        nxt = moras[k + 1] if k + 1 < len(moras) else None
        if (
            nxt is not None
            and moras[k][3] not in FINAL
            and nxt[0][0] in FRICATIVES
            and candidate(nxt)
            and can_go(k + 1)
        ):
            done[k + 1] = True
            k += 2
            continue
        done[k] = True
        k += 1
    for (_, end, _, _), d in zip(moras, done):
        if d:
            out[end] = out[end].upper()
    return tuple(out)


def model_input(symbols: Sequence[str], pitch: Sequence[int]) -> Tuple[Tuple[str, ...], Tuple[int, ...], Tuple[int, ...]]:
    syms, p_vals = tuple(symbols), tuple(int(p) for p in pitch)
    if len(syms) != len(p_vals):
        raise ValueError(f"{len(syms)} symbols and {len(p_vals)} pitch values")
    strange = sorted(set(syms) - LAYER1_SYMBOLS)
    if strange:
        raise ValueError(f"not symbols of layer 1 of {LAYOUT}: {strange}")
    if syms[0] != BOS or syms[-1] != EOS or not any(s in PHONE_SET for s in syms):
        raise ValueError("layer 1 must start with <bos>, end with <eos>, and contain phonemes")
    if any(not 0 <= p < PITCH_VALUES or (p > 0) != (s in PHONE_SET) for s, p in zip(syms, p_vals)):
        raise ValueError("invalid pitch values for layer 1 symbols")
    dev = devoice(syms, p_vals)
    return dev, tuple(SYMBOL_TO_ID[s] for s in dev), p_vals


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FORMAT = 1
MODEL_NAME = "chibi-tts"


@dataclass(frozen=True)
class ChibiTTSConfig:
    voices: Tuple[str, ...]
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 1100.0
    edge_lead: float = 0.15
    edge_trail: float = 0.25
    edge_threshold_db: float = 40.0
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    phase_noise: Tuple[float, ...] = ()
    phase_noise_start: float = 500.0
    phase_noise_full: float = 2000.0
    phase_noise_smooth: int = 2
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    def __post_init__(self):
        object.__setattr__(self, "voices", tuple(self.voices))
        object.__setattr__(
            self,
            "phase_noise",
            tuple(float(v) for v in self.phase_noise) or (0.0,) * len(self.voices),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["voices"] = list(self.voices)
        d["phase_noise"] = list(self.phase_noise)
        return d

    @classmethod
    def from_dict(cls, card: Dict[str, Any]) -> "ChibiTTSConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in card.items() if k in names})


def make_tiny_chibi_tts_config(
    channels: int = 64,
    heads: int = 4,
    feedforward: int = 128,
    encoder_layers: int = 2,
    prosody_layers: int = 1,
    acoustic_layers: int = 2,
    predictor_channels: int = 32,
) -> ChibiTTSConfig:
    return ChibiTTSConfig(
        voices=("yamato", "mio"),
        channels=channels,
        heads=heads,
        feedforward=feedforward,
        encoder_layers=encoder_layers,
        prosody_layers=prosody_layers,
        acoustic_layers=acoustic_layers,
        predictor_channels=predictor_channels,
        phase_noise=(0.0, 0.0),
    )


# ---------------------------------------------------------------------------
# Model architecture (1:1 keys with simulacra-inc/chibi-tts)
# ---------------------------------------------------------------------------

class UtteranceTooLong(ValueError):
    pass


def length_mask(lengths: torch.Tensor, size: Optional[int] = None) -> torch.Tensor:
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size: int, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x: torch.Tensor, table: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def _norm_cast(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = getattr(norm, "weight", None)
    if w is not None and w.is_floating_point() and x.dtype != w.dtype:
        return norm(x.to(w.dtype))
    return norm(x)


def _linear_cast(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = getattr(mod, "weight", None)
    if isinstance(mod, nn.Linear) and w is not None and w.is_floating_point() and x.dtype != w.dtype:
        return mod(x.to(w.dtype))
    return mod(x)


class Attention(nn.Module):
    def __init__(self, channels: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, table: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, t, c = x.shape
        qkv = _linear_cast(self.qkv, x)
        q, k, v = qkv.view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rotate(q, table),
            rotate(k, table),
            v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return _linear_cast(self.out, y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c: ChibiTTSConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, table: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        keep = mask[..., None]
        attn_out = self.attention(_norm_cast(self.norm1, x), mask, table)
        x = (x + self.dropout(attn_out).to(x.dtype)) * keep
        dw_in = (_norm_cast(self.norm2, x) * keep).transpose(1, 2)
        dw_w = getattr(self.depthwise, "weight", None)
        if dw_w is not None and dw_w.is_floating_point() and dw_in.dtype != dw_w.dtype:
            dw_in = dw_in.to(dw_w.dtype)
        y = self.depthwise(dw_in).transpose(1, 2)
        y = _linear_cast(self.expand, y)
        y = self.dropout(F.gelu(y))
        y = _linear_cast(self.project, y)
        return (x + self.dropout(y).to(x.dtype)) * keep


class Stack(nn.Module):
    def __init__(self, c: ChibiTTSConfig, layers: int):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        return _norm_cast(self.norm, x) * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c: ChibiTTSConfig, outputs: int):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1 = nn.LayerNorm(p)
        self.norm2 = nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_in = (x * mask[..., None]).transpose(1, 2)
        c1_w = getattr(self.conv1, "weight", None)
        if c1_w is not None and c1_w.is_floating_point() and x_in.dtype != c1_w.dtype:
            x_in = x_in.to(c1_w.dtype)
        x = self.conv1(x_in).transpose(1, 2)
        x = self.drop(_norm_cast(self.norm1, F.gelu(x))) * mask[..., None]
        x2 = x.transpose(1, 2)
        c2_w = getattr(self.conv2, "weight", None)
        if c2_w is not None and c2_w.is_floating_point() and x2.dtype != c2_w.dtype:
            x2 = x2.to(c2_w.dtype)
        x = self.conv2(x2).transpose(1, 2)
        x = self.drop(_norm_cast(self.norm2, F.gelu(x)))
        return _linear_cast(self.out, x) * mask[..., None]


PHASE_STEPS = 1 << 24


def pulse_train(f0: torch.Tensor, sample_rate: int, hop: int, limit: float = 0.47, phase: Optional[torch.Tensor] = None) -> torch.Tensor:
    knots = torch.log(f0.float().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    ramp = torch.arange(hop, device=f0.device, dtype=torch.float32) / hop
    frequency = torch.exp(knots[:, :-1, None] * (1 - ramp) + knots[:, 1:, None] * ramp)
    within = torch.cumsum(frequency / sample_rate, dim=2)
    frame_cycles = within[:, :, -1]
    steps = torch.round((frame_cycles - torch.floor(frame_cycles)) * PHASE_STEPS).long()
    start = torch.remainder(torch.cumsum(steps, dim=1) - steps, PHASE_STEPS).to(within.dtype) / PHASE_STEPS
    cycles = (within + start[:, :, None]).flatten(1)
    if phase is not None:
        cycles = cycles + phase.float()[:, None] / (2 * math.pi)
    theta = 2 * math.pi * (cycles - torch.floor(cycles))
    frequency = frequency.flatten(1)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2 * torch.sin(theta / 2)
    tiny = denominator.abs() < 1e-6
    core = torch.where(
        tiny,
        whole,
        torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5,
    )
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return wave * torch.sqrt(2.0 / harmonics)


def filtered(source: torch.Tensor, response: torch.Tensor, fft: int, hop: int, window: torch.Tensor) -> torch.Tensor:
    spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    return torch.istft(spectrum * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[-1])


def cepstrum_response(causal: torch.Tensor, anticausal: Optional[torch.Tensor], fft: int) -> torch.Tensor:
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., : causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1] :] = anticausal.flip(-1)
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


class SourceFilter(nn.Module):
    def __init__(self, c: ChibiTTSConfig):
        super().__init__()
        self.config = c
        self.harmonic_steps = c.hop // c.synth_hop
        self.noise_steps = c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0
            return scale

        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames: int, lengths: torch.Tensor, steps: int) -> torch.Tensor:
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    @staticmethod
    def _shape(source: torch.Tensor, response: torch.Tensor, fft: int, hop: int, window: torch.Tensor) -> torch.Tensor:
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, : source.shape[-1]]

    def forward(
        self,
        hidden: torch.Tensor,
        f0: torch.Tensor,
        lengths: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        phase: Optional[torch.Tensor] = None,
        harmonic_phase: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            h = _linear_cast(self.harmonic, hidden.float()).float()
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here = sub // self.harmonic_steps
            following = torch.minimum((sub + 1) // self.harmonic_steps, last)
            causal = (
                0.5 * (self._take(h[..., : c.cep_causal], here) + self._take(h[..., : c.cep_causal], following))
                * self.causal_lifter.float()
            )
            anti = (
                0.5 * (self._take(h[..., c.cep_causal : split], here) + self._take(h[..., c.cep_causal : split], following))
                * self.anti_lifter.float()
            )
            causal = torch.cat(
                (causal[..., :1] + h[..., split:].flatten(1).gather(1, sub)[..., None], causal[..., 1:]),
                dim=-1,
            )
            harmonic_response = cepstrum_response(causal, anti, c.synth_fft)
            if harmonic_phase is not None:
                harmonic_response = harmonic_response * torch.polar(
                    torch.ones_like(harmonic_phase), harmonic_phase.float()
                )
            n = _linear_cast(self.noise, hidden.float()).float()
            sub = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., : c.noise_cep], sub // self.noise_steps) * self.noise_lifter.float()
            shape = torch.cat(
                (shape[..., :1] + n[..., c.noise_cep :].flatten(1).gather(1, sub)[..., None], shape[..., 1:]),
                dim=-1,
            )
            noise_response = cepstrum_response(shape, None, c.noise_fft)
            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase) * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            wave = (
                self._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window.float())
                + self._shape(noise * audible, noise_response, c.noise_fft, c.noise_hop, self.noise_window.float())
            )
            return wave * audible


class ChibiTTS(nn.Module):
    def __init__(self, config: ChibiTTSConfig):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(len(SYMBOLS), c.channels, padding_idx=0)
        self.stress = nn.Embedding(PITCH_VALUES, c.channels)
        self.voices = nn.Embedding(len(c.voices), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(len(c.voices), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)
        phones = torch.zeros(len(SYMBOLS), dtype=torch.bool)
        phones[sorted(PHONE_IDS)] = True
        self.register_buffer("phone_tokens", phones, persistent=False)
        vowels = torch.zeros(len(SYMBOLS), dtype=torch.bool)
        vowels[[SYMBOL_TO_ID[v] for v in VOWELS]] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)
        edges = torch.zeros(len(SYMBOLS), dtype=torch.bool)
        edges[[SYMBOL_TO_ID[BOS], SYMBOL_TO_ID[EOS]]] = True
        self.register_buffer("edge_tokens", edges, persistent=False)

    def encode(self, tokens: torch.Tensor, stress: torch.Tensor, lengths: torch.Tensor, voices: torch.Tensor):
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.stress(stress) + self.voices(voices)[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

    def predict_durations(self, hidden: torch.Tensor, mask: torch.Tensor, tokens: torch.Tensor, speed: float = 1.0):
        output = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        present = self.phone_tokens[tokens] | self.edge_tokens[tokens] | (output[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    def expand(self, hidden: torch.Tensor, durations: torch.Tensor, token_mask: torch.Tensor, voices: torch.Tensor):
        lengths = durations.sum(1)
        if bool((lengths > self.config.max_frames).any()):
            raise UtteranceTooLong("utterance exceeds max_frames")
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + _linear_cast(self.frame_position, features).to(hidden.dtype) + self.frame_voices(voices)[:, None].to(hidden.dtype)
        return expanded * mask[..., None], mask, lengths

    def predict_prosody(self, frames: torch.Tensor, frame_mask: torch.Tensor):
        hidden = self.prosody_stack(frames, frame_mask)
        return hidden, _linear_cast(self.prosody_head, hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (
                prediction[..., 0].clamp(-2.0, 1.8),
                (prediction[..., 1] > 0).to(prediction.dtype),
                prediction[..., 2].clamp(-4.5, 3.0),
            ),
            dim=-1,
        )

    def decode(self, prosody_hidden: torch.Tensor, condition: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        cond = _linear_cast(self.prosody_projection, condition).to(prosody_hidden.dtype)
        return self.acoustic_stack((prosody_hidden + cond) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0: torch.Tensor) -> torch.Tensor:
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)


# ---------------------------------------------------------------------------
# Loading & FP16 residual casting
# ---------------------------------------------------------------------------

def load_chibi_tts(
    repo_or_dir: str | Path = "simulacra-inc/chibi-tts",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ChibiTTS:
    """Load `simulacra-inc/chibi-tts` with exact `strict=True` state dict match."""
    from safetensors.torch import load_file

    p = Path(repo_or_dir)
    if p.is_dir():
        cfg_p, w_p = p / "config.json", p / "model.safetensors"
    else:
        from huggingface_hub import hf_hub_download

        cfg_p = Path(hf_hub_download(str(repo_or_dir), "config.json"))
        w_p = Path(hf_hub_download(str(repo_or_dir), "model.safetensors"))
    card = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg = ChibiTTSConfig.from_dict(card)
    state = load_file(str(w_p))
    model = ChibiTTS(cfg)
    model.load_state_dict(state, strict=True)
    model = model.to(device=device, dtype=dtype).eval()
    model.vocoder.causal_lifter = model.vocoder.causal_lifter.float()
    model.vocoder.anti_lifter = model.vocoder.anti_lifter.float()
    model.vocoder.noise_lifter = model.vocoder.noise_lifter.float()
    model.vocoder.synth_window = model.vocoder.synth_window.float()
    model.vocoder.noise_window = model.vocoder.noise_window.float()
    return model


def load_chibi_tts_replay_manifest(repo_or_dir: str | Path = "simulacra-inc/chibi-tts") -> List[Dict[str, Any]]:
    """Download/read `base/replay/manifest.jsonl` rows."""
    p = Path(repo_or_dir)
    if p.is_dir() and (p / "base" / "replay" / "manifest.jsonl").exists():
        mf_p = p / "base" / "replay" / "manifest.jsonl"
    else:
        from huggingface_hub import hf_hub_download

        mf_p = Path(hf_hub_download(str(repo_or_dir), "base/replay/manifest.jsonl"))
    rows = []
    for line in mf_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def cast_unquantized_params_fp16(model: nn.Module) -> nn.Module:
    """Cast remaining FP32 parameters to FP16 while preserving float32 vocoder buffers."""
    for mod in model.modules():
        for pname, p in list(mod.named_parameters(recurse=False)):
            if p is not None and p.is_floating_point() and p.dtype == torch.float32:
                p.data = p.data.to(torch.float16)
    return model


# ---------------------------------------------------------------------------
# Inference (matching simulacra-inc/chibi-tts infer.py)
# ---------------------------------------------------------------------------

def widen_pitch(prosody: torch.Tensor, frame_mask: torch.Tensor, pitch_range: float) -> torch.Tensor:
    if pitch_range == 1.0:
        return prosody
    voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
    mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
    pitch = mean + (prosody[..., 0] - mean) * pitch_range
    return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]


def predict_prosody_stage(
    model: ChibiTTS,
    frames: torch.Tensor,
    frame_mask: torch.Tensor,
    ids: torch.Tensor,
    durations: torch.Tensor,
    pitch_range: float = 1.0,
):
    hidden, predicted = model.predict_prosody(frames, frame_mask)
    ends = durations.cumsum(1)
    frame = torch.arange(frames.shape[1], device=ids.device)[None].expand(ids.shape[0], -1).contiguous()
    owner = torch.searchsorted(ends, frame, right=True).clamp(max=ids.shape[1] - 1)
    vowel = model.vowel_tokens[ids].gather(1, owner) & frame_mask
    predicted = torch.cat(
        (
            predicted[..., :1],
            torch.where(vowel, predicted[..., 1].clamp_min(2.0), predicted[..., 1])[..., None],
            predicted[..., 2:],
        ),
        dim=-1,
    )
    return hidden, widen_pitch(predicted, frame_mask, pitch_range)


def _noise(frame_lengths: torch.Tensor, hop: int, seed: int) -> torch.Tensor:
    return nn.utils.rnn.pad_sequence(
        [
            torch.randn(int(n) * hop, generator=torch.Generator().manual_seed(seed + row))
            for row, n in enumerate(frame_lengths)
        ],
        batch_first=True,
    )


def _phase_noise_white(frame_lengths: torch.Tensor, frames: int, config: ChibiTTSConfig, seed: int) -> torch.Tensor:
    steps = config.hop // config.synth_hop
    smooth = config.phase_noise_smooth
    bins = config.synth_fft // 2 + 1
    rows = [
        torch.randn(
            steps * int(n) + 3 + 2 * smooth,
            bins,
            generator=torch.Generator().manual_seed(seed + 104729 + row),
        )
        for row, n in enumerate(frame_lengths)
    ]
    white = nn.utils.rnn.pad_sequence(rows, batch_first=True)
    return F.pad(white, (0, 0, 0, steps * frames + 3 + 2 * smooth - white.shape[1]))


def _phase_field(white: torch.Tensor, depth: torch.Tensor, config: ChibiTTSConfig) -> torch.Tensor:
    width = 2 * config.phase_noise_smooth + 1
    kernel = torch.hann_window(width + 2, dtype=torch.float64)[1:-1]
    kernel = (kernel / kernel.norm()).tolist()
    steps = white.shape[1] - (width - 1)
    smoothed = sum(w * white[:, j : j + steps] for j, w in enumerate(kernel))
    hz = torch.arange(white.shape[-1], device=white.device, dtype=white.dtype) * (config.sample_rate / config.synth_fft)
    ramp = ((hz - config.phase_noise_start) / (config.phase_noise_full - config.phase_noise_start)).clamp(0, 1)
    return smoothed * depth.to(white.dtype)[:, None, None] * ramp


def _harmonic_phase(config: ChibiTTSConfig, voices: torch.Tensor, frame_lengths: torch.Tensor, frames: int, seed: int, phase_noise: Sequence[float]):
    depth = torch.tensor(phase_noise, device=voices.device)[voices]
    if not bool((depth > 0).any()):
        return None
    white = _phase_noise_white(frame_lengths, frames, config, seed).to(voices.device)
    return _phase_field(white, depth, config)


def edge_gain(lead: torch.Tensor, trail: torch.Tensor, total: torch.Tensor, samples: int, hop: int) -> torch.Tensor:
    pos = torch.arange(samples, device=lead.device, dtype=torch.float32)[None]
    q_lead = (lead.float() * hop / 4)[:, None]
    q_trail = (trail.float() * hop / 4)[:, None]
    end = (total.float() * hop)[:, None]
    up = torch.where(q_lead > 0, (pos - q_lead) / q_lead.clamp_min(1.0), torch.ones_like(pos))
    down = torch.where(q_trail > 0, (end - q_trail - pos) / q_trail.clamp_min(1.0), end - pos)
    return (0.5 - 0.5 * torch.cos(math.pi * up.clamp(0, 1))) * (0.5 - 0.5 * torch.cos(math.pi * down.clamp(0, 1)))


def fade_edges(model: ChibiTTS, wave: torch.Tensor, ids: torch.Tensor, lengths: torch.Tensor, durations: torch.Tensor, frame_lengths: torch.Tensor) -> torch.Tensor:
    last = (lengths - 1).clamp_min(0)[:, None]
    lead = torch.where(model.edge_tokens[ids[:, 0]], durations[:, 0], torch.zeros_like(durations[:, 0]))
    trail = torch.where(model.edge_tokens[ids.gather(1, last)[:, 0]], durations.gather(1, last)[:, 0], torch.zeros_like(lead))
    return wave * edge_gain(lead, trail, frame_lengths, wave.shape[1], model.config.hop).to(wave.dtype)


@torch.inference_mode()
def synthesize(
    model: ChibiTTS,
    ids: torch.Tensor,
    stress: torch.Tensor,
    voices: torch.Tensor,
    lengths: torch.Tensor,
    speed: float = 1.0,
    pitch_shift: float = 0.0,
    seed: int = 0,
    pitch_range: float = 1.0,
    fixed_durations: Optional[torch.Tensor] = None,
    phase_noise: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    c = model.config
    out: Dict[str, Any] = {}
    out["hidden"], mask = model.encode(ids, stress, lengths, voices)
    if fixed_durations is None:
        out["durations"] = model.predict_durations(out["hidden"], mask, ids, speed)
    else:
        out["durations"] = fixed_durations.to(ids.device) * mask
    out["frames"], frame_mask, out["frame_lengths"] = model.expand(out["hidden"], out["durations"], mask, voices)
    out["prosody_hidden"], out["prosody"] = predict_prosody_stage(
        model, out["frames"], frame_mask, ids, out["durations"], pitch_range
    )
    out["acoustic"] = model.decode(out["prosody_hidden"], model.hard_prosody(out["prosody"]), frame_mask)
    out["noise"] = _noise(out["frame_lengths"], c.hop, seed)
    out["phase"] = _harmonic_phase(
        c, voices, out["frame_lengths"], out["acoustic"].shape[1], seed,
        c.phase_noise if phase_noise is None else tuple(phase_noise),
    )
    out["source_filter"] = model.vocoder(
        out["acoustic"],
        model.frequency(out["prosody"][..., 0] + pitch_shift),
        out["frame_lengths"],
        noise=out["noise"].to(out["acoustic"].device),
        harmonic_phase=out["phase"],
    )
    out["wave"] = fade_edges(model, out["source_filter"], ids, lengths, out["durations"], out["frame_lengths"])
    out["samples"] = out["frame_lengths"] * c.hop
    out["frame_mask"] = frame_mask
    return out


# ---------------------------------------------------------------------------
# Acoustic & prosody evaluation metrics
# ---------------------------------------------------------------------------

def _mel_filterbank_np(sr: int, n_fft: int, n_mels: int = 80, f_min: float = 0.0, f_max: Optional[float] = None) -> np.ndarray:
    f_max = sr / 2.0 if f_max is None else f_max
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    pts = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = pts[m : m + 3]
        fb[m] = np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo + 1e-8), (hi - freqs) / (hi - mid + 1e-8)))
    return fb


def compute_mel_mcd_stft(
    wave_pred: torch.Tensor | np.ndarray,
    wave_ref: torch.Tensor | np.ndarray,
    sr: int = 24000,
) -> Dict[str, float]:
    """Compute frame-aligned 80-bin log-mel L1, approximate MCD (dB), and multi-res STFT log-mag L1."""
    wp = torch.as_tensor(wave_pred, dtype=torch.float32).flatten()
    wr = torch.as_tensor(wave_ref, dtype=torch.float32).flatten()
    L = min(int(wp.numel()), int(wr.numel()))
    wp, wr = wp[:L], wr[:L]
    if L < 1024:
        return {"mel_l1": 0.0, "mcd_db": 0.0, "stft_log_l1": 0.0}

    stft_losses = []
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        if L < n_fft:
            continue
        win = torch.hann_window(n_fft)
        sp = torch.stft(wp, n_fft, hop, window=win, center=True, return_complex=True).abs().clamp_min(1e-5)
        sr_m = torch.stft(wr, n_fft, hop, window=win, center=True, return_complex=True).abs().clamp_min(1e-5)
        stft_losses.append(float((sp.log() - sr_m.log()).abs().mean().item()))

    n_fft, hop = 1024, 256
    win = torch.hann_window(n_fft)
    sp = torch.stft(wp, n_fft, hop, window=win, center=True, return_complex=True).abs() ** 2
    sr_p = torch.stft(wr, n_fft, hop, window=win, center=True, return_complex=True).abs() ** 2
    fb = torch.from_numpy(_mel_filterbank_np(sr, n_fft, 80))
    log_mp = 0.5 * torch.log((fb @ sp).clamp_min(1e-10))
    log_mr = 0.5 * torch.log((fb @ sr_p).clamp_min(1e-10))
    mel_l1 = float((log_mp - log_mr).abs().mean().item())
    # DCT-II first 13 cepstra (excluding C0) for standard MCD (dB)
    k = torch.arange(1, 14, dtype=torch.float32)[:, None]
    m = torch.arange(80, dtype=torch.float32)[None, :]
    dct = (2.0 / 80.0) * torch.cos(math.pi * k * (m + 0.5) / 80.0)
    cep_diff = dct @ (log_mp - log_mr)
    mcd_db = float((10.0 * math.sqrt(2.0) / math.log(10.0)) * torch.norm(cep_diff, dim=0).mean().item())
    return {
        "mel_l1": mel_l1,
        "mcd_db": mcd_db,
        "stft_log_l1": float(np.mean(stft_losses)) if stft_losses else 0.0,
    }


def compute_prosody_metrics(out_pred: Dict[str, torch.Tensor], out_ref: Dict[str, torch.Tensor], hop: int = 256, sr: int = 24000) -> Dict[str, float]:
    """Compare free-running durations (ms) and voiced F0 (cents) + energy MAE."""
    dur_p = out_pred["durations"].detach().float().cpu()
    dur_r = out_ref["durations"].detach().float().cpu()
    L_tok = min(dur_p.shape[1], dur_r.shape[1])
    dur_mae_frames = float((dur_p[:, :L_tok] - dur_r[:, :L_tok]).abs().mean().item())
    dur_mae_ms = dur_mae_frames * (hop / sr) * 1000.0

    pr_p = out_pred["prosody"].detach().float().cpu()
    pr_r = out_ref["prosody"].detach().float().cpu()
    L_f = min(pr_p.shape[1], pr_r.shape[1])
    voiced = (pr_r[:, :L_f, 1] > 0) & (pr_p[:, :L_f, 1] > 0)
    if bool(voiced.any()):
        # log(F0/ref) difference -> cents = 1200 * delta_log_f0 / ln(2)
        diff_cents = 1200.0 * (pr_p[:, :L_f, 0][voiced] - pr_r[:, :L_f, 0][voiced]) / math.log(2.0)
        f0_rmse_cents = float(diff_cents.pow(2).mean().sqrt().item())
    else:
        f0_rmse_cents = 0.0
    energy_mae = float((pr_p[:, :L_f, 2] - pr_r[:, :L_f, 2]).abs().mean().item())
    return {
        "dur_mae_frames": dur_mae_frames,
        "dur_mae_ms": dur_mae_ms,
        "f0_rmse_cents": f0_rmse_cents,
        "energy_mae": energy_mae,
    }


# ---------------------------------------------------------------------------
# KIRI site extraction & ModelProfile
# ---------------------------------------------------------------------------

def extract_chibi_tts_sites(
    model: ChibiTTS,
    include_subspaces: bool = True,
    min_neuron_ratio: float = 0.15,
    min_subspace_ratio: float = 0.30,
) -> List[CircuitSite]:
    """Extract typed `CircuitSite`s from all 3 Transformer stacks.

    Deliberately excludes sensitive tiny heads (`vocoder.harmonic`, `vocoder.noise`,
    `duration.out`, `prosody_head`, `prosody_projection`, `frame_position`,
    embeddings, depthwise Conv1ds, LayerNorms) to preserve 24 kHz audio fidelity.
    """
    sites: List[CircuitSite] = []
    stage = 0
    for stack_name in ("encoder", "prosody_stack", "acoustic_stack"):
        stack = getattr(model, stack_name)
        for i, blk in enumerate(stack.blocks):
            if include_subspaces:
                for attr in ("qkv", "out"):
                    sites.append(
                        SubspaceSite(
                            name=f"{stack_name}.blocks.{i}.attention.{attr}",
                            stage=stage,
                            group=f"{stack_name}_attn",
                            min_keep_ratio=min_subspace_ratio,
                            module=getattr(blk.attention, attr),
                            path=f"{stack_name}.blocks.{i}.attention.{attr}",
                        )
                    )
            sites.append(
                NeuronSite(
                    name=f"{stack_name}.blocks.{i}.ffn",
                    stage=stage,
                    group=f"{stack_name}_ffn",
                    min_keep_ratio=min_neuron_ratio,
                    up_module=blk.expand,
                    down_module=blk.project,
                    up_path=f"{stack_name}.blocks.{i}.expand",
                    down_path=f"{stack_name}.blocks.{i}.project",
                    output_scale=1.0,
                    metadata={"activation": "gelu"},
                )
            )
            stage += 1
    return sites


CHIBI_TTS_DEFAULT_GROUP_WEIGHTS: Dict[str, float] = {
    "encoder_ffn": 1.0,
    "encoder_attn": 1.5,
    "prosody_stack_ffn": 1.2,
    "prosody_stack_attn": 1.5,
    "acoustic_stack_ffn": 2.0,
    "acoustic_stack_attn": 2.5,
}


def make_chibi_tts_profile(
    model: ChibiTTS,
    *,
    include_subspaces: bool = True,
    min_neuron_ratio: float = 0.15,
    min_subspace_ratio: float = 0.30,
    run_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
    task_loss_fn: Optional[Callable[..., torch.Tensor]] = None,
) -> Any:
    """Deprecated legacy helper (use `kiri.optimizer.compile_torch_model` / `kiri-opt`)."""

    def _discover(m: nn.Module, _sample_batches: Sequence[Any]) -> Tuple[List[CircuitSite], List[Any]]:
        return (
            extract_chibi_tts_sites(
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
        ids = batch["ids"].to(dev)
        stress = batch["stress"].to(dev)
        lengths = batch["lengths"].to(dev)
        voices = batch["voices"].to(dev)
        hidden, mask = m.encode(ids, stress, lengths, voices)
        dur_raw = m.duration(hidden, mask).float()
        durations = batch["teacher_durations"].to(dev) if "teacher_durations" in batch else m.predict_durations(hidden, mask, ids)
        frames, frame_mask, _ = m.expand(hidden, durations, mask, voices)
        prosody_h, prosody = m.predict_prosody(frames, frame_mask)
        cond = batch["teacher_prosody_cond"].to(dev) if "teacher_prosody_cond" in batch else m.hard_prosody(prosody)
        acoustic = m.decode(prosody_h, cond, frame_mask)
        harm = _linear_cast(m.vocoder.harmonic, acoustic.float()).float()
        noise = _linear_cast(m.vocoder.noise, acoustic.float()).float()
        return {
            "hidden": hidden,
            "mask": mask,
            "dur_raw": dur_raw,
            "prosody": prosody,
            "frame_mask": frame_mask,
            "acoustic": acoustic,
            "harmonic": harm,
            "noise": noise,
        }

    def _default_loss(m: nn.Module, batch: Any, out: Any) -> torch.Tensor:
        dev = out["hidden"].device
        t_mask = out["mask"][..., None].float()
        f_mask = out["frame_mask"][..., None].float()
        loss = torch.zeros((), device=dev, dtype=torch.float32)
        if "ref_dur_raw" in batch:
            loss = loss + ((out["dur_raw"] - batch["ref_dur_raw"].to(dev)) * t_mask).pow(2).sum() / t_mask.sum().clamp_min(1.0)
        if "ref_prosody" in batch:
            loss = loss + 2.0 * ((out["prosody"].float() - batch["ref_prosody"].to(dev)) * f_mask).pow(2).sum() / f_mask.sum().clamp_min(1.0)
        if "ref_harmonic" in batch:
            loss = loss + 4.0 * ((out["harmonic"] - batch["ref_harmonic"].to(dev)) * f_mask).pow(2).sum() / f_mask.sum().clamp_min(1.0)
        if "ref_noise" in batch:
            loss = loss + 2.0 * ((out["noise"] - batch["ref_noise"].to(dev)) * f_mask).pow(2).sum() / f_mask.sum().clamp_min(1.0)
        if "ref_acoustic" in batch:
            loss = loss + 1.0 * ((out["acoustic"].float() - batch["ref_acoustic"].to(dev)) * f_mask).pow(2).sum() / f_mask.sum().clamp_min(1.0)
        if loss.item() == 0.0 and not loss.requires_grad:
            loss = (out["harmonic"].pow(2).mean() + out["noise"].pow(2).mean())
        return loss

    def _batch_utts(batch: Any) -> int:
        if isinstance(batch, dict) and "ids" in batch:
            return int(batch["ids"].shape[0])
        return 1

    return None
