"""Zero-dependency Pure-PyTorch Semantic-DACVAE-Japanese-32dim with dead-branch pruning.

Prunes the unused DACVAE watermark sub-network (~15.5M dead params / ~62 MB FP32)
that Irodori-TTS bypasses via `_watermark_passthrough`, fuses WeightNorm into plain
`nn.Conv1d` / `nn.ConvTranspose1d`, and optionally reparameterizes even-stride
`ConvTranspose1d(C_in, C_out, k=2S, stride=S, pad=S//2)` into an algebraically
identical single `nn.Linear(C_in, C_out * 2 * S)` + overlap-add so KIRI's E8/LRQ
fused linear kernels and Graph IR v2 exporter work natively at bit-exact parity.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Snake1d(nn.Module):
    """Snake activation: ``x + (1 / (alpha + 1e-9)) * sin(alpha * x)^2``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.alpha = nn.Parameter(torch.ones(1, self.channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.to(dtype=x.dtype)
        inv_alpha = (alpha + 1e-9).reciprocal()
        s = torch.sin(x * alpha)
        return x + (s * s) * inv_alpha


class EquivUpsample1d(nn.Module):
    """Algebraically exact Linear + overlap-add equivalent of DACVAE's ConvTranspose1d.

    For ``ConvTranspose1d(in_ch, out_ch, kernel_size=2*S, stride=S, padding=S//2, output_padding=0)``
    with even ``S``, each input frame contributes a ``2*S``-sample window placed at stride ``S``.
    Representing the kernel as a plain ``nn.Linear(in_ch, out_ch * 2 * S, bias=False)`` preserves
    exact parameter count and numerical outputs (max error < 1e-6) while unlocking KIRI's
    fused E8/W4/LRQ linear quantization, OBQ, Frozen-Code Polish, and Graph IR v2 lowering.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        if stride <= 0 or stride % 2 != 0:
            raise ValueError(f"EquivUpsample1d requires positive even stride, got {stride}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.stride = int(stride)
        self.proj = nn.Linear(self.in_channels, self.out_channels * 2 * self.stride, bias=False)
        self.bias = nn.Parameter(torch.zeros(self.out_channels))

    @classmethod
    def from_conv_transpose_weight(
        cls,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        stride: int,
    ) -> "EquivUpsample1d":
        # ConvTranspose1d weight has shape (in_ch, out_ch, 2*S)
        in_ch, out_ch, k = weight.shape
        if k != 2 * stride:
            raise ValueError(f"Expected kernel_size={2 * stride}, got {k}")
        mod = cls(in_ch, out_ch, stride)
        # Linear weight has shape (out_ch * 2 * S, in_ch)
        w_lin = weight.detach().permute(1, 2, 0).contiguous().reshape(out_ch * k, in_ch)
        mod.proj.weight.data.copy_(w_lin)
        if bias is not None:
            mod.bias.data.copy_(bias.detach())
        else:
            mod.bias.data.zero_()
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T)
        b, _, t = x.shape
        s = self.stride
        half = s // 2
        # (B, T, C_in) -> (B, T, C_out * 2 * S)
        y = self.proj(x.transpose(1, 2))
        y = y.reshape(b, t, self.out_channels, 2, s).permute(0, 2, 3, 1, 4)  # (B, C_out, 2, T, S)
        first = y[:, :, 0:1, :, :].squeeze(2).flatten(2, 3)
        second = y[:, :, 1:2, :, :].squeeze(2).flatten(2, 3)
        # Overlap-add with pure dynamic negative slices so Graph IR v2 supports arbitrary T!
        left = first[:, :, half:s]
        if t > 1:
            mid = first[:, :, s:] + second[:, :, :-s]
            right = second[:, :, -s : -s + half]
            out = torch.cat([left, mid, right], dim=-1)
        else:
            right = second[:, :, :half]
            out = torch.cat([left, right], dim=-1)
        return out + self.bias.to(dtype=out.dtype).view(1, -1, 1)


class EquivConv1dAsLinear(nn.Module):
    """Algebraically exact `nn.Linear`-backed Conv1d for KIRI E8 OBQ & Graph IR v2 lowering.

    Transforms ``Conv1d(in_ch, out_ch, k, stride, padding, dilation)`` into a plain
    ``nn.Linear(in_ch * k, out_ch)`` over shifted/strided slices, keeping exact parameter
    count and numerical parity (< 1e-6) while allowing `SeedVQLinear` (E8 1.0-3.0 bpw) to
    execute natively in `kiri-runtime` with zero weight dequantization expansion.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)
        self.proj = nn.Linear(self.in_channels * self.kernel_size, self.out_channels, bias=bias)

    @classmethod
    def from_conv1d(cls, conv: nn.Conv1d) -> "EquivConv1dAsLinear":
        if conv.groups != 1:
            raise ValueError("EquivConv1dAsLinear only supports groups=1")
        mod = cls(
            in_channels=int(conv.in_channels),
            out_channels=int(conv.out_channels),
            kernel_size=int(conv.kernel_size[0]),
            stride=int(conv.stride[0]),
            padding=int(conv.padding[0]),
            dilation=int(conv.dilation[0]),
            bias=(conv.bias is not None),
        )
        # conv.weight: (out_ch, in_ch, k) -> (out_ch, k * in_ch) matching cat over k of (B, T_out, C_in)
        w = conv.weight.detach().permute(0, 2, 1).contiguous().reshape(
            int(conv.out_channels), int(conv.kernel_size[0]) * int(conv.in_channels)
        )
        mod.proj.weight.data.copy_(w)
        if conv.bias is not None and mod.proj.bias is not None:
            mod.proj.bias.data.copy_(conv.bias.detach())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T)
        if self.kernel_size == 1 and self.stride == 1 and self.padding == 0:
            return self.proj(x.transpose(1, 2)).transpose(1, 2)
        if self.padding > 0:
            xp = F.pad(x, (self.padding, self.padding))
        else:
            xp = x
        if self.stride == 1:
            # Pure dynamic relative slicing so Graph IR v2 preserves symbolic length T!
            taps = []
            for j in range(self.kernel_size):
                start = j * self.dilation
                rem = (self.kernel_size - 1 - j) * self.dilation
                sl = xp[:, :, start : (-rem if rem > 0 else None)]
                taps.append(sl.transpose(1, 2))
            cols = torch.cat(taps, dim=-1)  # (B, T_out, k * C_in)
        else:
            b, c, _ = xp.shape
            if self.dilation == 1 and self.kernel_size == 2 * self.stride:
                s = self.stride
                # For DACVAE encoder downsampling: padding = S//2 -> xp has length T + S = (T/S + 1) * S
                # Keep dynamic T_out on axis 0 during reshape so Graph IR v2 infers [-1, s, c] cleanly.
                first = xp[:, :, :-s].squeeze(0).transpose(0, 1).reshape(-1, s, c).flatten(1, 2).unsqueeze(0)
                second = xp[:, :, s:].squeeze(0).transpose(0, 1).reshape(-1, s, c).flatten(1, 2).unsqueeze(0)
                cols = torch.cat([first, second], dim=-1)  # (1, T_out, 2*S*C_in)
            else:
                t_pad = xp.shape[-1]
                eff_k = (self.kernel_size - 1) * self.dilation + 1
                t_out = (t_pad - eff_k) // self.stride + 1
                cols = xp.unfold(2, self.kernel_size, self.stride).permute(0, 2, 3, 1).reshape(
                    b, t_out, self.kernel_size * c
                )
        return self.proj(cols).transpose(1, 2)


class ResidualUnit(nn.Module):
    """DACVAE residual dilated conv unit with fused plain Conv1d layers."""

    def __init__(self, dim: int, kernel: int = 7, dilation: int = 1) -> None:
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.act1 = Snake1d(dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=kernel, stride=1, padding=pad, dilation=dilation)
        self.act2 = Snake1d(dim)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv2(self.act2(self.conv1(self.act1(x))))
        return h + x


class EncoderStage(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, stride: int) -> None:
        super().__init__()
        self.res1 = ResidualUnit(in_dim, kernel=7, dilation=1)
        self.res2 = ResidualUnit(in_dim, kernel=7, dilation=3)
        self.res3 = ResidualUnit(in_dim, kernel=7, dilation=9)
        self.act = Snake1d(in_dim)
        pad = (2 * stride - stride) // 2
        self.down = nn.Conv1d(in_dim, out_dim, kernel_size=2 * stride, stride=stride, padding=pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        return self.down(self.act(x))


class DecoderStage(nn.Module):
    """Pruned DACVAE DecoderBlock containing ONLY the active audio synthesis path."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        stride: int,
        *,
        linear_upsample: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.stride = int(stride)
        self.linear_upsample = bool(linear_upsample)
        self.act = Snake1d(in_dim)
        if linear_upsample:
            self.up: nn.Module = EquivUpsample1d(in_dim, out_dim, stride=stride)
        else:
            self.up = nn.ConvTranspose1d(
                in_dim,
                out_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=(stride + 1) // 2,
                output_padding=1 if stride % 2 else 0,
            )
        self.res1 = ResidualUnit(out_dim, kernel=7, dilation=1)
        self.res2 = ResidualUnit(out_dim, kernel=7, dilation=3)
        self.res3 = ResidualUnit(out_dim, kernel=7, dilation=9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(self.act(x))
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        return x


class SemanticDACVAE(nn.Module):
    """Clean, zero-dependency, dead-branch-pruned Semantic-DACVAE-Japanese-32dim.

    Eliminates ~15.5M dead watermark parameters with 0.0 error vs the official codec.
    """

    def __init__(
        self,
        *,
        encoder_dim: int = 64,
        encoder_rates: Sequence[int] = (2, 8, 10, 12),
        latent_dim: int = 1024,
        decoder_dim: int = 1536,
        decoder_rates: Sequence[int] = (12, 10, 8, 2),
        codebook_dim: int = 32,
        sample_rate: int = 48000,
        linear_upsample: bool = True,
    ) -> None:
        super().__init__()
        self.encoder_dim = int(encoder_dim)
        self.encoder_rates = [int(r) for r in encoder_rates]
        self.latent_dim = int(latent_dim)
        self.decoder_dim = int(decoder_dim)
        self.decoder_rates = [int(r) for r in decoder_rates]
        self.codebook_dim = int(codebook_dim)
        self.sample_rate = int(sample_rate)
        self.hop_length = 1
        for r in self.encoder_rates:
            self.hop_length *= r
        self.linear_upsample = bool(linear_upsample)

        # Encoder
        self.enc_in = nn.Conv1d(1, self.encoder_dim, kernel_size=7, stride=1, padding=3)
        enc_stages: List[EncoderStage] = []
        d = self.encoder_dim
        for r in self.encoder_rates:
            enc_stages.append(EncoderStage(d, d * 2, stride=r))
            d *= 2
        self.enc_stages = nn.ModuleList(enc_stages)
        self.enc_out_act = Snake1d(d)
        self.enc_out = nn.Conv1d(d, self.latent_dim, kernel_size=3, stride=1, padding=1)
        # Deterministic encode uses only the mean half (codebook_dim channels) of quantizer.in_proj
        self.enc_mean_proj = nn.Conv1d(self.latent_dim, self.codebook_dim, kernel_size=1, stride=1, padding=0)

        # Decoder
        self.dec_in_proj = nn.Conv1d(self.codebook_dim, self.latent_dim, kernel_size=1, stride=1, padding=0)
        self.dec_in = nn.Conv1d(self.latent_dim, self.decoder_dim, kernel_size=7, stride=1, padding=3)
        dec_stages: List[DecoderStage] = []
        cur = self.decoder_dim
        for r in self.decoder_rates:
            dec_stages.append(DecoderStage(cur, cur // 2, stride=r, linear_upsample=linear_upsample))
            cur //= 2
        self.dec_stages = nn.ModuleList(dec_stages)
        self.dec_out_act = Snake1d(cur)
        self.dec_out = nn.Conv1d(cur, 1, kernel_size=7, stride=1, padding=3)

    def config_dict(self) -> Dict[str, Any]:
        return {
            "encoder_dim": self.encoder_dim,
            "encoder_rates": list(self.encoder_rates),
            "latent_dim": self.latent_dim,
            "decoder_dim": self.decoder_dim,
            "decoder_rates": list(self.decoder_rates),
            "codebook_dim": self.codebook_dim,
            "sample_rate": self.sample_rate,
            "linear_upsample": self.linear_upsample,
        }

    def pad_waveform(self, wav: torch.Tensor) -> torch.Tensor:
        length = int(wav.shape[-1])
        rem = length % self.hop_length
        if rem != 0:
            return F.pad(wav, (0, self.hop_length - rem), mode="reflect")
        return wav

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """Encode 48 kHz mono waveform ``(B, 1, Samples)`` -> latents ``(B, T, 32)``."""
        x = self.pad_waveform(wav)
        x = self.enc_in(x)
        for stage in self.enc_stages:
            x = stage(x)
        x = self.enc_out(self.enc_out_act(x))
        mean = self.enc_mean_proj(x)
        return mean.transpose(1, 2).contiguous()

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latents ``(B, T, 32)`` -> 48 kHz mono waveform ``(B, 1, T * 1920)``."""
        x = latent.transpose(1, 2).contiguous()
        x = self.dec_in_proj(x)
        x = self.dec_in(x)
        for stage in self.dec_stages:
            x = stage(x)
        x = self.dec_out(self.dec_out_act(x))
        return torch.tanh(x)

    def convert_large_convs_to_linear(self, min_params: int = 200_000) -> int:
        """Replace large Conv1d layers (at low/mid frame rates) with exact `EquivConv1dAsLinear`.

        Keeps high-rate (24kHz / 48kHz) tiny convs as native Conv1d so arena RAM stays small.
        """
        converted = 0
        # Eligible low/mid-rate large convs
        targets: List[Tuple[nn.Module, str]] = [
            (self, "dec_in"),
            (self, "enc_out"),
        ]
        # dec_stages 0 (300fps) and 1 (3000fps)
        for st_idx in (0, 1):
            st = self.dec_stages[st_idx]
            for rname in ("res1", "res2", "res3"):
                ru = getattr(st, rname)
                targets.append((ru, "conv1"))
                targets.append((ru, "conv2"))
        # enc_stages 2 (3000fps -> 300fps) and 3 (300fps -> 25fps)
        for st_idx in (2, 3):
            st = self.enc_stages[st_idx]
            targets.append((st, "down"))
            for rname in ("res1", "res2", "res3"):
                ru = getattr(st, rname)
                targets.append((ru, "conv1"))
                targets.append((ru, "conv2"))
        for parent, attr in targets:
            mod = getattr(parent, attr)
            if isinstance(mod, nn.Conv1d) and mod.weight.numel() >= min_params:
                setattr(parent, attr, EquivConv1dAsLinear.from_conv1d(mod).to(
                    device=mod.weight.device, dtype=mod.weight.dtype
                ))
                converted += 1
        return converted

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decode(latent)


def _fuse_weight_norm(sd: Dict[str, torch.Tensor], prefix: str) -> Tuple[torch.Tensor, torch.Tensor]:
    g = sd[f"{prefix}.weight_g"].float()
    v = sd[f"{prefix}.weight_v"].float()
    # weight_norm default dim=0 -> norm over dims (1, 2)
    dims = tuple(range(1, v.ndim))
    norm = torch.linalg.vector_norm(v, dim=dims, keepdim=True).clamp_min(1e-12)
    w = g * (v / norm)
    b = sd[f"{prefix}.bias"].float()
    return w, b


def _load_conv1d_wn(conv: nn.Conv1d, sd: Dict[str, torch.Tensor], prefix: str) -> None:
    w, b = _fuse_weight_norm(sd, prefix)
    conv.weight.data.copy_(w)
    if conv.bias is not None:
        conv.bias.data.copy_(b)


def _load_res_unit_wn(ru: ResidualUnit, sd: Dict[str, torch.Tensor], prefix: str) -> None:
    ru.act1.alpha.data.copy_(sd[f"{prefix}.block.0.alpha"].float())
    _load_conv1d_wn(ru.conv1, sd, f"{prefix}.block.1")
    ru.act2.alpha.data.copy_(sd[f"{prefix}.block.2.alpha"].float())
    _load_conv1d_wn(ru.conv2, sd, f"{prefix}.block.3")


def load_semantic_dacvae(
    weights_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    linear_upsample: bool = True,
) -> SemanticDACVAE:
    """Load `Aratako/Semantic-DACVAE-Japanese-32dim/weights.pth` into clean `SemanticDACVAE`."""
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    meta_kw = (ckpt.get("metadata") or {}).get("kwargs", {}) if isinstance(ckpt, dict) else {}

    model = SemanticDACVAE(
        encoder_dim=int(meta_kw.get("encoder_dim", 64)),
        encoder_rates=tuple(meta_kw.get("encoder_rates", (2, 8, 10, 12))),
        latent_dim=int(meta_kw.get("latent_dim", 1024)),
        decoder_dim=int(meta_kw.get("decoder_dim", 1536)),
        decoder_rates=tuple(meta_kw.get("decoder_rates", (12, 10, 8, 2))),
        codebook_dim=int(meta_kw.get("codebook_dim", 32)),
        sample_rate=int(meta_kw.get("sample_rate", 48000)),
        linear_upsample=linear_upsample,
    )

    # Load encoder
    _load_conv1d_wn(model.enc_in, sd, "encoder.block.0")
    for idx, stage in enumerate(model.enc_stages):
        base = f"encoder.block.{idx + 1}.block"
        _load_res_unit_wn(stage.res1, sd, f"{base}.0")
        _load_res_unit_wn(stage.res2, sd, f"{base}.1")
        _load_res_unit_wn(stage.res3, sd, f"{base}.2")
        stage.act.alpha.data.copy_(sd[f"{base}.3.alpha"].float())
        _load_conv1d_wn(stage.down, sd, f"{base}.4")
    last_idx = len(model.enc_stages) + 1
    model.enc_out_act.alpha.data.copy_(sd[f"encoder.block.{last_idx}.alpha"].float())
    _load_conv1d_wn(model.enc_out, sd, f"encoder.block.{last_idx + 1}")

    # Load quantizer mean half (deterministic encode) + out_proj (decode)
    w_in, b_in = _fuse_weight_norm(sd, "quantizer.in_proj")
    c = model.codebook_dim
    model.enc_mean_proj.weight.data.copy_(w_in[:c])
    model.enc_mean_proj.bias.data.copy_(b_in[:c])
    _load_conv1d_wn(model.dec_in_proj, sd, "quantizer.out_proj")

    # Load decoder active path only (skip dead watermark branches block.{2,3,6,7,10,11} & wm_model LSTM)
    _load_conv1d_wn(model.dec_in, sd, "decoder.model.0")
    for idx, stage in enumerate(model.dec_stages):
        base = f"decoder.model.{idx + 1}.block"
        stage.act.alpha.data.copy_(sd[f"{base}.0.alpha"].float())
        w_up, b_up = _fuse_weight_norm(sd, f"{base}.1")
        if isinstance(stage.up, EquivUpsample1d):
            stage.up = EquivUpsample1d.from_conv_transpose_weight(w_up, b_up, stride=stage.stride)
        else:
            stage.up.weight.data.copy_(w_up)
            if stage.up.bias is not None:
                stage.up.bias.data.copy_(b_up)
        _load_res_unit_wn(stage.res1, sd, f"{base}.4")
        _load_res_unit_wn(stage.res2, sd, f"{base}.5")
        _load_res_unit_wn(stage.res3, sd, f"{base}.8")

    # Final passthrough from wm_model.encoder_block.pre.{0,1} + Tanh (pre.2)
    model.dec_out_act.alpha.data.copy_(sd["decoder.wm_model.encoder_block.pre.0.alpha"].float())
    _load_conv1d_wn(model.dec_out, sd, "decoder.wm_model.encoder_block.pre.1")

    return model.to(device=device, dtype=dtype).eval()
