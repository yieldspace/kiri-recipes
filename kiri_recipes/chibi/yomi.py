"""Standalone pure-PyTorch frontend reader for simulacra-inc/chibi-yomi (Apache-2.0).

Frontend-only helper used to convert Japanese sentences from `chibi-tts`'s
`base/replay/manifest.jsonl` into Layer-1 `(symbols, pitch)` sequences with zero
extra package installs (only `torch`, `numpy`, `safetensors`, `huggingface_hub`).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import itertools
import json
from pathlib import Path
import re
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple
import unicodedata

import torch
from torch import nn


LAYOUT = "ja-l1-1"
NETWORK_KEYS = (
    "d",
    "emb",
    "layers",
    "slot_layers",
    "heads",
    "ff",
    "k",
    "max_chars",
    "accent_layers",
    "accent_ff",
    "accent_max_moras",
    "activation",
    "layer_norm_eps",
    "dropout",
)
SMALL = set("ァィゥェォャュョヮ")
ONE: Dict[str, str] = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "k a", "キ": "k i", "ク": "k u", "ケ": "k e", "コ": "k o",
    "ガ": "g a", "ギ": "g i", "グ": "g u", "ゲ": "g e", "ゴ": "g o",
    "サ": "s a", "シ": "sh i", "ス": "s u", "セ": "s e", "ソ": "s o",
    "ザ": "z a", "ジ": "j i", "ズ": "z u", "ゼ": "z e", "ゾ": "z o",
    "タ": "t a", "チ": "ch i", "ツ": "ts u", "テ": "t e", "ト": "t o",
    "ダ": "d a", "ヂ": "j i", "ヅ": "z u", "デ": "d e", "ド": "d o",
    "ナ": "n a", "ニ": "n i", "ヌ": "n u", "ネ": "n e", "ノ": "n o",
    "ハ": "h a", "ヒ": "h i", "フ": "f u", "ヘ": "h e", "ホ": "h o",
    "バ": "b a", "ビ": "b i", "ブ": "b u", "ベ": "b e", "ボ": "b o",
    "パ": "p a", "ピ": "p i", "プ": "p u", "ペ": "p e", "ポ": "p o",
    "マ": "m a", "ミ": "m i", "ム": "m u", "メ": "m e", "モ": "m o",
    "ヤ": "y a", "ユ": "y u", "ヨ": "y o",
    "ラ": "r a", "リ": "r i", "ル": "r u", "レ": "r e", "ロ": "r o",
    "ワ": "w a", "ヰ": "i", "ヱ": "e", "ヲ": "o", "ン": "N", "ッ": "cl", "ヴ": "v u",
    "ヷ": "v a", "ヸ": "v i", "ヹ": "v e", "ヺ": "v o",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
    "ャ": "y a", "ュ": "y u", "ョ": "y o", "ヮ": "w a",
}
TWO: Dict[str, str] = {}
for _h, _c in [
    ("キ", "ky"), ("ギ", "gy"), ("シ", "sh"), ("ジ", "j"), ("チ", "ch"), ("ニ", "ny"),
    ("ヒ", "hy"), ("ビ", "by"), ("ピ", "py"), ("ミ", "my"), ("リ", "ry"), ("ヂ", "j"),
]:
    for _s, _v in [("ャ", "a"), ("ュ", "u"), ("ョ", "o"), ("ェ", "e")]:
        TWO[_h + _s] = f"{_c} {_v}"
TWO.update({
    "ファ": "f a", "フィ": "f i", "フェ": "f e", "フォ": "f o", "フュ": "fy u", "フャ": "fy a", "フョ": "fy o",
    "ティ": "t i", "ディ": "d i", "トゥ": "t u", "ドゥ": "d u", "テュ": "ty u", "デュ": "dy u",
    "テャ": "ty a", "テョ": "ty o", "デャ": "dy a", "デョ": "dy o",
    "ウィ": "w i", "ウェ": "w e", "ウォ": "w o",
    "ヴァ": "v a", "ヴィ": "v i", "ヴェ": "v e", "ヴォ": "v o",
    "ツァ": "ts a", "ツィ": "ts i", "ツェ": "ts e", "ツォ": "ts o",
    "スィ": "s i", "ズィ": "z i", "イェ": "y e",
    "クァ": "kw a", "クィ": "kw i", "クェ": "kw e", "クォ": "kw o", "クヮ": "kw a",
    "グァ": "gw a", "グィ": "gw i", "グェ": "gw e", "グォ": "gw o", "グヮ": "gw a",
})
_VOWELS = set("aiueo")

ENGLISH_HDR = "chibi-yomi-words 2"
DICT_HDR = "chibi-yomi-words 3"
_WORD_RE = re.compile(r"[A-Za-z]{4,}")
_PHRASE_RE = re.compile(r"[A-Za-z]+(?: [A-Za-z]+)+")
_OTHER_LATIN = "À-ÖØ-öø-ɏḀ-ỿ"
_LETTERS_RE = re.compile(rf"[A-Za-z{_OTHER_LATIN}\u0300-\u036f]+")
_INSIDE_RUN_RE = re.compile(rf"[0-9A-Za-z{_OTHER_LATIN}\u0300-\u036f]{{2}}")
_DIGITS = set("0123456789")
_KANA_ONLY_RE = re.compile(r"[ァ-ヺー]+")

UNITS = {
    "ft": "フィート", "yd": "ヤード", "oz": "オンス", "lb": "ポンド", "lbs": "ポンド", "kL": "キロリットル",
    "ms": "ミリ秒", "sec": "秒", "min": "分", "mph": "マイル毎時",
    "kV": "キロボルト", "mA": "ミリアンペア", "Wh": "ワットアワー", "mAh": "ミリアンペアアワー", "mH": "ミリヘンリー",
    "kPa": "キロパスカル", "MPa": "メガパスカル", "GPa": "ギガパスカル", "atm": "気圧", "bar": "バール",
    "kB": "キロバイト", "bps": "ビーピーエス", "kbps": "キロビーピーエス", "Mbps": "メガビーピーエス",
    "Gbps": "ギガビーピーエス", "kJ": "キロジュール", "MJ": "メガジュール", "cal": "カロリー",
    "eV": "エレクトロンボルト", "keV": "キロエレクトロンボルト", "MeV": "メガエレクトロンボルト",
    "GeV": "ギガエレクトロンボルト", "TeV": "テラエレクトロンボルト", "Da": "ダルトン", "kDa": "キロダルトン",
    "lx": "ルクス", "lm": "ルーメン", "px": "ピクセル", "pt": "ポイント", "Gy": "グレイ",
    "mGy": "ミリグレイ", "Sv": "シーベルト", "mSv": "ミリシーベルト", "Bq": "ベクレル", "kBq": "キロベクレル",
    "kN": "キロニュートン",
}


class NothingToRead(ValueError):
    """Sentence had no readable kana."""


class Span(NamedTuple):
    start: int
    end: int
    kana: str
    accent: Optional[int]


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _split_moras(kana: str) -> List[str]:
    out, i = [], 0
    while i < len(kana):
        pair = kana[i : i + 2]
        if len(pair) == 2 and pair[1] in SMALL and pair in TWO:
            out.append(pair)
            i += 2
        else:
            out.append(kana[i])
            i += 1
    return out


def _moras_of(kana: str) -> List[Tuple[str, ...]]:
    out, i = [], 0
    while i < len(kana):
        pair = kana[i : i + 2]
        if len(pair) == 2 and pair[1] in SMALL and pair in TWO:
            out.append(tuple(TWO[pair].split()))
            i += 2
            continue
        ch = kana[i]
        if ch == "ー":
            if out and out[-1] == ("N",):
                out.append(("N",))
                i += 1
                continue
            last = next((p for m in reversed(out) for p in reversed(m) if p in _VOWELS), None)
            if last is None:
                raise ValueError("ー with no vowel before it")
            out.append((last,))
        elif ch in ONE:
            out.append(tuple(ONE[ch].split()))
        else:
            raise ValueError(f"not a kana: {ch}")
        i += 1
    return out


def _vowel(mora: Tuple[str, ...]) -> Optional[str]:
    return next((p for p in reversed(mora) if p in _VOWELS), None)


def _is_english(word: str) -> bool:
    return bool(_WORD_RE.fullmatch(word) or _PHRASE_RE.fullmatch(word))


def _kana_and_accent(reading: str) -> Tuple[str, Optional[int]]:
    before, mark, after = reading.partition("'")
    kana = before + after
    if not _KANA_ONLY_RE.fullmatch(kana):
        raise ValueError(f"invalid reading: {reading!r}")
    _moras_of(kana)
    return kana, len(_split_moras(before)) if mark else None


def _load_dictionary(path: Path) -> Dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] not in (ENGLISH_HDR, DICT_HDR):
        raise ValueError(f"invalid chibi-yomi dictionary: {path}")
    words: Dict[str, str] = {}
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        w, r = _normalize(parts[0]), _normalize(parts[1])
        key = w.lower() if _is_english(w) else w
        words[key] = r
    return words


class _Words:
    def __init__(self, readings: Dict[str, str]):
        self.readings = readings
        self.english = {k for k in readings if _is_english(k)}
        self.others = readings.keys() - self.english
        self.longest_phrase = max((k.count(" ") + 1 for k in self.english), default=1)
        self.longest = max(map(len, self.others), default=0)

    def _inside_run(self, text: str, at: int) -> bool:
        return at > 0 and _INSIDE_RUN_RE.fullmatch(text, at - 1, at + 1) is not None

    def _unit_at(self, text: str, start: int, end: int) -> Optional[Tuple[int, str]]:
        reading = UNITS.get(text[start:end])
        if reading is None or text[end : end + 1] in _DIGITS:
            return None
        if text[start - 1 : start] in _DIGITS:
            return start, reading
        if text[start - 1 : start] == " " and text[start - 2 : start - 1] in _DIGITS:
            return start - 1, reading
        return None

    def _english_at(self, text: str, runs: List[Tuple[int, int]]) -> Optional[Tuple[int, str]]:
        for n in range(min(self.longest_phrase, len(runs)), 0, -1):
            if any(text[runs[j][1] : runs[j + 1][0]].strip(" ") for j in range(n - 1)):
                continue
            key = " ".join(text[s:e] for s, e in runs[:n]).lower()
            if key in self.english:
                return runs[n - 1][1], self.readings[key]
        return None

    def _other_at(self, text: str, start: int) -> Optional[Tuple[int, str]]:
        if self._inside_run(text, start):
            return None
        for end in range(min(start + self.longest, len(text)), start, -1):
            if text[start:end] in self.others and not self._inside_run(text, end):
                return end, self.readings[text[start:end]]
        return None

    def find(self, text: str) -> Tuple[str, List[Span]]:
        runs = [m.span() for m in _LETTERS_RE.finditer(text) if m.group().isascii()]
        first = {s: i for i, (s, _) in enumerate(runs)}
        out, spans, done, at = "", [], 0, 0
        while at < len(text):
            unit = english = None
            if at in first:
                unit = self._unit_at(text, *runs[first[at]])
                english = (runs[first[at]][1], unit[1]) if unit else self._english_at(text, runs[first[at] :])
            other = self._other_at(text, at)
            if other and english and other[0] < english[0]:
                other = None
            if not other and not english:
                at += 1
                continue
            end, reading = other or english
            start = unit[0] if unit and not other else at
            kana, accent = (reading, None) if unit and not other else _kana_and_accent(reading)
            out += text[done:start]
            written = text[start:end] if other else kana
            if other or accent is not None:
                spans.append(Span(len(out), len(out) + len(written), kana, accent))
            out += written
            done = at = end
        return out + text[done:], spans


class AccentHead(nn.Module):
    def __init__(self, n_moras, n_boundaries, d, layers, heads, ff, max_moras, activation, layer_norm_eps, dropout):
        super().__init__()
        self.embed = nn.Embedding(n_moras, d)
        self.pos = nn.Embedding(max_moras, d)
        layer = nn.TransformerDecoderLayer(
            d, heads, ff, dropout, activation, layer_norm_eps, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d, eps=layer_norm_eps)
        self.fall = nn.Linear(d, 2)
        self.boundary = nn.Linear(d, n_boundaries)
        self.long = nn.Linear(d, 2)

    def forward(self, moras, mora_mask, memory, memory_mask):
        positions = torch.arange(moras.shape[1], device=moras.device)
        y = self.embed(moras) + self.pos(positions)[None]
        y = self.decoder(y, memory, tgt_key_padding_mask=~mora_mask, memory_key_padding_mask=~memory_mask)
        y = self.norm(y)
        return self.fall(y), self.boundary(y), self.long(y)


class ChibiYomi(nn.Module):
    def __init__(
        self, n_chars, n_tokens, n_moras, n_boundaries, d, emb, layers, slot_layers, heads, ff, k,
        max_chars, accent_layers, accent_ff, accent_max_moras, activation, layer_norm_eps, dropout
    ):
        super().__init__()
        self.k = k
        self.embed = nn.Sequential(nn.Embedding(n_chars, emb), nn.Linear(emb, d, bias=False))
        self.pos = nn.Embedding(max_chars, d)

        def layer():
            return nn.TransformerEncoderLayer(
                d, heads, ff, dropout, activation, layer_norm_eps, batch_first=True, norm_first=True
            )

        self.encoder = nn.TransformerEncoder(layer(), layers, enable_nested_tensor=False)
        self.expand = nn.Linear(d, k * d)
        self.slot = nn.Embedding(k, d)
        self.slot_encoder = nn.TransformerEncoder(layer(), slot_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d, eps=layer_norm_eps)
        self.out = nn.Linear(d, n_tokens)
        self.accent = AccentHead(
            n_moras, n_boundaries, d, accent_layers, heads, accent_ff,
            accent_max_moras, activation, layer_norm_eps, dropout,
        )

    @classmethod
    def from_config(cls, config: dict) -> "ChibiYomi":
        return cls(
            len(config["chars"]),
            len(config["tokens"]),
            len(config["moras"]),
            len(config["boundaries"]),
            **{key: config[key] for key in NETWORK_KEYS},
        )

    def encode(self, chars, mask):
        positions = torch.arange(chars.shape[1], device=chars.device)
        x = self.embed(chars) + self.pos(positions)[None]
        return self.encoder(x, src_key_padding_mask=~mask)

    def read(self, x, mask):
        b, t, _ = x.shape
        y = self.expand(x).view(b, t * self.k, -1)
        y = y + self.slot(torch.arange(self.k, device=x.device)).repeat(t, 1)[None]
        slots = mask.repeat_interleave(self.k, dim=1)
        y = self.slot_encoder(y, src_key_padding_mask=~slots)
        return self.out(self.norm(y)).log_softmax(-1), slots


def _ctc_slots(log_probs, slots, tokens):
    best = log_probs.argmax(-1).cpu()
    out = []
    for row, mask in zip(best, slots.cpu()):
        prev, items = 0, []
        for slot, idx in enumerate(row[mask].tolist()):
            if idx != prev and idx != 0:
                items.append((tokens[idx], slot))
            prev = idx
        out.append(items)
    return out


def _take_kana(kana, spans):
    out, places, i = "", [], 0
    for span in spans:
        while i < len(kana) and kana[i][1] < span.start:
            out += kana[i][0]
            i += 1
        while i < len(kana) and kana[i][1] < span.end:
            i += 1
        places.append((len(out), len(out) + len(span.kana)))
        out += span.kana
    return out + "".join(k for k, _ in kana[i:]), places


def _take_accents(moras, spans, places, falls, bounds, long, boundaries):
    ends = list(itertools.accumulate(map(len, moras)))
    words = [(bisect_right(ends, s), bisect_left(ends, e), sp.accent) for sp, (s, e) in zip(spans, places)]
    for first, last, accent in words:
        long[first : last + 1] = [False] * (last + 1 - first)
        if accent is not None:
            bounds[first:last] = [0] * (last - first)
            if first and not bounds[first - 1]:
                bounds[first - 1] = boundaries.index("/")
    for first, last, accent in words:
        if accent is not None:
            end = next((j for j in range(last, len(moras)) if bounds[j]), len(moras) - 1)
            falls[first : end + 1] = [j + 1 == accent for j in range(end + 1 - first)]


def _assemble(moras, falls, bounds, boundaries) -> str:
    out = []
    for j, mora in enumerate(moras):
        out.append(mora)
        if falls[j]:
            out.append("'")
        if j + 1 < len(moras) and bounds[j]:
            out.append(boundaries[bounds[j]])
    return "".join(out)


def _layer1(text: str, tokens: str, long: List[bool]) -> Tuple[List[str], List[int]]:
    phrases, current = [], ""
    for c in tokens:
        if c in "/_":
            phrases.append((current, c))
            current = ""
        elif c != "？":
            current += c
    phrases.append((current, ""))
    moras, high, breaks, falls_at_end = [], [], [], []
    for phrase, sep in phrases:
        plain = phrase.replace("'", "")
        if not plain:
            continue
        these = _moras_of(plain)
        n = len(these)
        at = phrase.find("'")
        nucleus = len(_moras_of(phrase[:at])) if at > 0 else n
        if nucleus >= n:
            nucleus = 0
        for j in range(n):
            high.append(j == 0 if nucleus == 1 else j > 0 and (nucleus == 0 or j < nucleus))
            breaks.append(None)
            falls_at_end.append(False)
        moras += these
        if phrase.endswith("'"):
            falls_at_end[-1] = True
        if sep:
            breaks[-1] = sep
    if not moras:
        raise NothingToRead("nothing to read")
    breaks[-1] = None
    spoken = []
    for j, mora in enumerate(moras):
        if spoken:
            before = _vowel(spoken[-1])
            if len(mora) == 1 and (before, mora[0]) in (("o", "u"), ("e", "i")) and long[j]:
                mora = (before,)
        spoken.append(mora)
    symbols, pitch = ["<bos>"], [0]
    for j, mora in enumerate(spoken):
        last_of_phrase = breaks[j] is not None or j + 1 == len(spoken)
        value = 1 if not high[j] else (3 if not last_of_phrase and not high[j + 1] else 2)
        if falls_at_end[j]:
            value = 3
        for p in mora:
            symbols.append(p)
            pitch.append(value)
        if breaks[j]:
            symbols.append("<sp>" if breaks[j] == "/" else "_")
            pitch.append(0)
    trailing = ""
    for c in reversed(text.strip()):
        if c.isalnum() or c == "_":
            break
        trailing = c + trailing
    final = "?" if "?" in trailing else "!" if "!" in trailing else "_" if trailing.strip() else ""
    if final:
        symbols.append(final)
        pitch.append(0)
    symbols.append("<eos>")
    pitch.append(0)
    return symbols, pitch


class ChibiYomiReader:
    """Minimal frontend-only G2P/accent reader outputting `(symbols, pitch)` Layer-1 tuples."""

    def __init__(self, config: dict, state: dict, words_path: Optional[Path] = None, device: str | torch.device = "cpu"):
        if config.get("layout") != LAYOUT:
            raise ValueError(f"Unsupported chibi-yomi layout: {config.get('layout')}")
        self.config = config
        self.device = torch.device(device)
        self.model = ChibiYomi.from_config(config)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.chars = {c: i for i, c in enumerate(config["chars"])}
        self.moras = {m: i for i, m in enumerate(config["moras"])}
        self.words = _Words(_load_dictionary(words_path)) if words_path is not None else _Words({})

    @torch.no_grad()
    def read(self, text: str) -> Tuple[List[str], List[int]]:
        """Convert Japanese sentence text to Layer-1 `(symbols, pitch)`."""
        prepared, spans = self.words.find(_normalize(text))
        if not prepared or len(prepared) > self.config["max_chars"]:
            raise NothingToRead(f"text length out of range: {len(prepared)}")
        unk = self.chars["<unk>"]
        ids = torch.tensor([[self.chars.get(c, unk) for c in prepared]], dtype=torch.long, device=self.device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        memory = self.model.encode(ids, mask)
        lp, slots = self.model.read(memory, mask)
        rows = _ctc_slots(lp, slots, self.config["tokens"])
        kana, places = _take_kana([(k, s // self.model.k) for k, s in rows[0]], spans)
        moras = _split_moras(kana)
        if not moras:
            raise NothingToRead("empty kana output")
        m_unk = self.moras["<unk>"]
        m_ids = torch.tensor([[self.moras.get(x, m_unk) for x in moras]], dtype=torch.long, device=self.device)
        m_mask = torch.ones_like(m_ids, dtype=torch.bool)
        fall, bound, long_logits = [h.cpu() for h in self.model.accent(m_ids, m_mask, memory, mask)]
        n = len(moras)
        falls = fall[0, :n].argmax(-1).tolist()
        bounds = bound[0, :n].argmax(-1).tolist()
        longs = long_logits[0, :n].argmax(-1).tolist()
        _take_accents(moras, spans, places, falls, bounds, longs, self.config["boundaries"])
        tokens = _assemble(moras, falls, bounds, self.config["boundaries"])
        return _layer1(prepared, tokens, [bool(v) for v in longs])


def load_chibi_yomi(
    repo_or_dir: str | Path = "simulacra-inc/chibi-yomi",
    device: str | torch.device = "cpu",
) -> ChibiYomiReader:
    """Load `simulacra-inc/chibi-yomi` with its bundled `words.tsv` dictionary."""
    from safetensors.torch import load_file

    p = Path(repo_or_dir)
    if p.is_dir():
        cfg_p, w_p, dict_p = p / "config.json", p / "model.safetensors", p / "words.tsv"
    else:
        from huggingface_hub import hf_hub_download

        cfg_p = Path(hf_hub_download(str(repo_or_dir), "config.json"))
        w_p = Path(hf_hub_download(str(repo_or_dir), "model.safetensors"))
        dict_p = Path(hf_hub_download(str(repo_or_dir), "words.tsv"))
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    state = load_file(str(w_p))
    return ChibiYomiReader(cfg, state, words_path=dict_p if dict_p.exists() else None, device=device)
